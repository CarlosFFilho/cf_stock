import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, cross_val_score

from config import TABELA, LOJAS
from banco import supabase, paginar, hoje, estacao


# 5. ESTIMATIVAS 

    # 5.1 Hiperparâmetros

PARAMS_REPOSICAO = dict(
    n_estimators=150,
    min_samples_leaf=3,
    max_features=0.5,
    random_state=42,
)

ESPACO_RF = {
    "n_estimators":      [100, 200, 300, 500],
    "max_depth":         [None, 8, 12, 16, 24],
    "min_samples_leaf":  [1, 2, 3, 5, 8, 12],
    "min_samples_split": [2, 5, 10],
    "max_features":      [0.3, 0.5, 0.7, 1.0, "sqrt"],
    "max_samples":       [None, 0.7, 0.9],
}


@st.cache_data(ttl=1200, show_spinner=False)
def buscar_vendas_recentes(dias: int, incluir_hoje: bool, hoje_str: str) -> pd.DataFrame:
    inicio = (pd.Timestamp(hoje_str)
              - pd.Timedelta(days=dias - 1 if incluir_hoje else dias)).date().isoformat()
    colunas = ("data, id_loja, id_produto, categoria, regiao, nivel_estoque, "
               "unidades_vendidas, preco, desconto, promocao, condicao_climatica, "
               "preco_concorrente, sazonalidade")

    def query():
        q = supabase.table(TABELA).select(colunas).gte("data", inicio)
        q = q.lte("data", hoje_str) if incluir_hoje else q.lt("data", hoje_str)
        return q.order("id")

    return pd.DataFrame(paginar(query))


    # 5.2 Reposição

CHAVE_REP = ["id_loja", "id_produto"]
CAT_REP = ["id_loja", "id_produto", "categoria", "regiao",
           "condicao_climatica", "sazonalidade"]
NUM_REP = ["lag_1", "lag_2", "lag_3", "lag_7", "media_7",
           "dia_sin", "dia_cos", "preco", "desconto", "promocao",
           "rel_preco_concorrente"]


def _preparar_base_reposicao(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["data"] = pd.to_datetime(d["data"], errors="coerce")
    for c in ["unidades_vendidas", "nivel_estoque", "preco",
              "desconto", "promocao", "preco_concorrente"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in CAT_REP:
        d[c] = d[c].fillna("Não informado").astype(str)
    d = d.dropna(subset=["data", "unidades_vendidas", "preco"])
    d = d[d["unidades_vendidas"] >= 0].copy()
    d[["desconto", "promocao"]] = d[["desconto", "promocao"]].fillna(0)
    return d.sort_values(CHAVE_REP + ["data"]).reset_index(drop=True)


def _adicionar_lags(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby(CHAVE_REP)["unidades_vendidas"]
    for l in (1, 2, 3, 7):
        d[f"lag_{l}"] = g.shift(l)
    d["media_7"] = g.transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    return d


def _features_calendario(d: pd.DataFrame) -> pd.DataFrame:
    dow = d["data"].dt.dayofweek
    d["dia_sin"] = np.sin(2 * np.pi * dow / 7)
    d["dia_cos"] = np.cos(2 * np.pi * dow / 7)
    conc = d["preco_concorrente"].where(d["preco_concorrente"] > 0, d["preco"])
    d["rel_preco_concorrente"] = d["preco"] / conc
    return d


def _novo_modelo_rf() -> Pipeline:
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM_REP),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_REP),
    ])
    rf = RandomForestRegressor(n_jobs=-1, **PARAMS_REPOSICAO)
    return Pipeline([("prep", pre), ("rf", rf)])


def estimar_reposicao(lead_time=1, dias_cobertura=3, z=1.65, janela=90,
                      dias_validacao=21, incluir_hoje=False) -> pd.DataFrame:
    colunas_saida = ["id_loja", "id_produto", "nivel_estoque",
                     "venda_prevista_dia", "estoque_alvo", "qtd_sugerida"]

    if lead_time < 0 or dias_cobertura < 0:
        raise ValueError("Lead time e cobertura não podem ser negativos.")
    if lead_time + dias_cobertura <= 0:
        raise ValueError("O horizonte total deve ser maior que zero.")
    if janela < 30 or dias_validacao < 1:
        raise ValueError("Use janela >= 30 dias e dias_validacao >= 1.")

    horizonte = lead_time + dias_cobertura

    bruto = buscar_vendas_recentes(janela, incluir_hoje, hoje().isoformat())
    if bruto.empty:
        print("Sem histórico disponível.")
        return pd.DataFrame(columns=colunas_saida)

    dados = _preparar_base_reposicao(bruto)

    dados = dados.groupby(CHAVE_REP).filter(lambda g: len(g) >= 8).reset_index(drop=True)
    if dados.empty:
        print("Histórico insuficiente para treinar o modelo.")
        return pd.DataFrame(columns=colunas_saida)

    treino = _features_calendario(_adicionar_lags(dados.copy()))
    treino = treino.dropna(subset=["lag_1", "lag_2", "lag_3", "lag_7", "media_7"])
    if len(treino) < 50:
        print("Poucos registros para treinar o modelo.")
        return pd.DataFrame(columns=colunas_saida)

    cols = NUM_REP + CAT_REP
    alvo = "unidades_vendidas"

    corte = treino["data"].max() - pd.Timedelta(days=dias_validacao)
    tr, va = treino[treino["data"] <= corte], treino[treino["data"] > corte]

    sigma_global = float(treino[alvo].std(ddof=0) or 0.0)
    sigma = pd.Series(dtype=float)
    if len(tr) >= 50 and not va.empty:
        m_val = _novo_modelo_rf().fit(tr[cols], tr[alvo])
        res = va[alvo] - m_val.predict(va[cols])
        sigma_global = float(np.sqrt((res ** 2).mean()))
        sigma = res.groupby([va["id_loja"], va["id_produto"]]).std(ddof=0)

    modelo = _novo_modelo_rf().fit(treino[cols], treino[alvo])

    ult = dados.groupby(CHAVE_REP).tail(1).set_index(CHAVE_REP)
    hist = {k: list(g[alvo].values[-7:]) for k, g in dados.groupby(CHAVE_REP)}
    data_base = dados["data"].max()
    total = np.zeros(len(ult))

    for h in range(1, horizonte + 1):
        dia = data_base + pd.Timedelta(days=h)
        cen = ult.reset_index()
        cen["data"] = dia
        cen["sazonalidade"] = estacao(dia.date())
        cen["desconto"], cen["promocao"] = 0, 0

        series = [hist[(l, p)] for l, p in zip(cen["id_loja"], cen["id_produto"])]
        cen["lag_1"] = [s[-1] for s in series]
        cen["lag_2"] = [s[-2] for s in series]
        cen["lag_3"] = [s[-3] for s in series]
        cen["lag_7"] = [s[-7] for s in series]
        cen["media_7"] = [np.mean(s[-7:]) for s in series]

        cen = _features_calendario(cen)
        pred = np.maximum(modelo.predict(cen[cols]), 0)
        for s, p in zip(series, pred):
            s.append(float(p))
        total += pred

    sig = sigma.reindex(ult.index).fillna(sigma_global).to_numpy()
    estoque = ult["nivel_estoque"].fillna(0).clip(lower=0).to_numpy()

    estoque_alvo = np.ceil(total + z * sig * np.sqrt(horizonte)).clip(min=0)
    qtd = np.ceil(estoque_alvo - estoque).clip(min=0)

    resultado = pd.DataFrame({
        "id_loja": ult.index.get_level_values(0),
        "id_produto": ult.index.get_level_values(1),
        "nivel_estoque": estoque,
        "venda_prevista_dia": np.round(total / horizonte, 2),
        "estoque_alvo": estoque_alvo.astype(int),
        "qtd_sugerida": qtd.astype(int),
    })
    return resultado.sort_values("qtd_sugerida", ascending=False).reset_index(drop=True)


    # 5.3 Ajuste de hiperparâmetros

def _py(v):
    return v.item() if isinstance(v, np.generic) else v


def _linha_params(nome: str, params: dict) -> str:
    itens = ", ".join(f"{k}={v!r}" for k, v in params.items())
    return f"{nome} = dict({itens})"


def splits_por_data(datas, n_splits=3, dias_val=7):
    datas = pd.to_datetime(
        pd.Series(datas), errors="coerce"
    ).reset_index(drop=True)

    datas = datas.dt.normalize()

    if datas.isna().any():
        datas = datas.dropna()

    if datas.empty:
        return

    contagem = datas.value_counts().sort_index()
    datas_unicas = contagem.index

    if len(datas_unicas) < 2:
        return

    fim = datas_unicas.max()

    candidatos = []

    for k in range(n_splits, 0, -1):
        limite = fim - pd.Timedelta(days=(k - 1) * dias_val)
        corte = limite - pd.Timedelta(days=dias_val)

        tr = np.flatnonzero(
            (datas <= corte).to_numpy()
        )
        va = np.flatnonzero(
            ((datas > corte) & (datas <= limite)).to_numpy()
        )

        if len(tr) >= 50 and len(va) > 0:
            candidatos.append((tr, va))

    if candidatos:
        for tr, va in candidatos:
            yield tr, va
        return

    n_datas = len(datas_unicas)

    max_splits = min(n_splits, n_datas - 1)

    for quantidade in range(max_splits, 0, -1):
        blocos = np.array_split(
            np.asarray(datas_unicas),
            quantidade + 1,
        )

        divisões = []
        valido = True

        for i in range(1, len(blocos)):
            datas_treino = np.concatenate(blocos[:i])
            datas_validacao = blocos[i]

            if len(datas_validacao) == 0:
                valido = False
                break

            tr = np.flatnonzero(
                datas.isin(datas_treino).to_numpy()
            )
            va = np.flatnonzero(
                datas.isin(datas_validacao).to_numpy()
            )

            if len(tr) < 50 or len(va) == 0:
                valido = False
                break

            divisões.append((tr, va))

        if valido and divisões:
            for tr, va in divisões:
                yield tr, va
            return


def tunar_rf(modelo, X, y, datas, etapa="rf", n_iter=40, n_splits=3, dias_val=7, scoring="neg_mean_absolute_error"):
    cv = list(
        splits_por_data(
            datas,
            n_splits=n_splits,
            dias_val=dias_val,
        )
    )

    if not cv:
        raise ValueError(
            "Não foi possível criar divisões temporais válidas. "
            "Verifique o volume de dados, a distribuição das datas "
            "e a quantidade mínima de registros para treinamento."
        )

    atual = clone(modelo).set_params(
        **{f"{etapa}__n_jobs": 1}
    )

    candidato = clone(modelo).set_params(
        **{f"{etapa}__n_jobs": 1}
    )

    busca = RandomizedSearchCV(
        candidato,
        {
            f"{etapa}__{k}": v
            for k, v in ESPACO_RF.items()
        },
        n_iter=n_iter,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        random_state=42,
        refit=False,
        error_score="raise",
    )

    busca.fit(X, y)

    res = pd.DataFrame(
        busca.cv_results_
    ).sort_values("rank_test_score")

    melhor = res.iloc[0]

    params = {
        k.split("__", 1)[1]: _py(v)
        for k, v in melhor["params"].items()
    }

    base = cross_val_score(
        atual,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )

    print(f"Config atual: {-base.mean():.4f} (±{base.std():.4f})")
    print(
        f"Melhor encontrada: "
        f"{-melhor['mean_test_score']:.4f} "
        f"(±{melhor['std_test_score']:.4f})"
    )
    print(f"Parâmetros: {params}")

    print("\nTop 5:")
    print(
        res[
            ["mean_test_score", "std_test_score", "params"]
        ].head(5).to_string(index=False)
    )

    return params


def tunar_reposicao(janela=90, n_iter=40):
    bruto = buscar_vendas_recentes(janela, False, hoje().isoformat())
    if bruto.empty:
        raise ValueError("Sem histórico disponível para o tuning.")

    dados = _preparar_base_reposicao(bruto)
    dados = dados.groupby(CHAVE_REP).filter(lambda g: len(g) >= 8)
    treino = _features_calendario(_adicionar_lags(dados.reset_index(drop=True)))
    treino = (treino.dropna(subset=["lag_1", "lag_2", "lag_3", "lag_7", "media_7"])
                    .reset_index(drop=True))

    melhor = tunar_rf(
        _novo_modelo_rf(),
        treino[NUM_REP + CAT_REP],
        treino["unidades_vendidas"],
        treino["data"],
        etapa="rf",
        n_iter=n_iter,
    )
    melhor["random_state"] = 42
    print("\nCole no código:\n" + _linha_params("PARAMS_REPOSICAO", melhor))
    return melhor


# 5.4 Sugestões e painel de reposição

@st.cache_data(ttl=600, show_spinner="Calculando reposição sugerida...")
def sugestao_reposicao(hoje_str: str) -> pd.DataFrame:
    return estimar_reposicao()


@st.dialog("Sugestões de reposição", width="large")
def painel_sugestoes():
    hoje_str = hoje().isoformat()

    opcoes = ["Todas"] + list(LOJAS)
    ativa = st.session_state.get("loja_ativa", LOJAS[0])

    loja = st.selectbox(
        "Loja",
        opcoes,
        index=opcoes.index(ativa) if ativa in opcoes else 0,
    )

    aba_rep = st.container()


    with aba_rep:
        st.markdown(
            """
            As quantidades sugeridas consideram a previsão de vendas
            durante o prazo de abastecimento e o período de cobertura
            do estoque, acrescida de uma margem de segurança.

            **Parâmetros:** histórico de até 90 dias, prazo de
            abastecimento de 1 dia e cobertura de 3 dias.

            A previsão de vendas começa no dia seguinte à última data registrada no sistema. A quantidade sugerida corresponde
            à diferença entre o estoque-alvo estimado e o estoque atual.
            """
        )

        rep = sugestao_reposicao(hoje_str)

        if loja != "Todas":
            rep = rep[rep["id_loja"] == loja]

        if rep.empty:
            st.info(
                "Não foi possível gerar sugestões de reposição "
                "para a seleção. Verifique se há histórico suficiente."
            )
        else:
            total_produtos = len(rep)
            produtos_repor = int((rep["qtd_sugerida"] > 0).sum())
            total_repor = int(rep["qtd_sugerida"].sum())

            c1, c2, c3 = st.columns(3)

            c1.metric("Produtos analisados", total_produtos)
            c2.metric("Produtos a repor", produtos_repor)
            c3.metric("Total a repor (un.)", f"{total_repor:,}".replace(",", "."))

            so_repor = st.checkbox(
                "Só produtos que precisam de reposição",
                value=True,
                key="so_repor",
            )

            if so_repor:
                rep = rep[rep["qtd_sugerida"] > 0]

            if rep.empty:
                st.info(
                    "Nenhum produto precisa de reposição "
                    "segundo os parâmetros atuais."
                )
            else:
                rep = rep.sort_values(
                    ["id_loja", "qtd_sugerida"],
                    ascending=[True, False],
                )

                st.dataframe(
                    rep.rename(
                        columns={
                            "id_loja": "Loja",
                            "id_produto": "Produto",
                            "nivel_estoque": "Estoque atual",
                            "venda_prevista_dia": "Venda prevista/dia",
                            "estoque_alvo": "Estoque-alvo",
                            "qtd_sugerida": "Quantidade sugerida",
                        }
                    ),
                    hide_index=True,
                    use_container_width=True,
                )
