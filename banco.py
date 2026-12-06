import json
from datetime import date, datetime
from pathlib import Path
import pandas as pd
import streamlit as st
from supabase import create_client

from config import FUSO, PAGINA, TABELA, LOTE_INSERCAO, CLIMA_EN


# 2. ACESSO AO BANCO DE DADOS

@st.cache_resource
def conectar_supabase():
    
    SUPABASE_URL = st.secrets["SUPABASE_URL"]
    SUPABASE_KEY = st.secrets["SUPABASE_KEY"]

    return create_client(SUPABASE_URL, SUPABASE_KEY)

supabase = conectar_supabase()


def hoje() -> date:
    return datetime.now(FUSO).date()


def paginar(montar_query) -> list[dict]:

    linhas, pos = [], 0
    while True:
        pagina = montar_query().range(pos, pos + PAGINA - 1).execute().data or []
        linhas.extend(pagina)
        if len(pagina) < PAGINA:
            return linhas
        pos += PAGINA


# 3. ROTINA DIÁRIA

def estacao(d: date) -> str:
    md = (d.month, d.day)
    if md >= (12, 21) or md < (3, 20):
        return "Summer"
    if md < (6, 21):
        return "Autumn"
    if md < (9, 22):
        return "Winter"
    return "Spring"


def buscar_ultimas_3_datas(hoje_str: str) -> list[dict]:

    registros, datas, inicio = [], [], 0
    while True:
        resp = (
            supabase.table(TABELA)
            .select("*")
            .lt("data", hoje_str)
            .order("data", desc=True)
            .order("id_loja")
            .order("id_produto")
            .range(inicio, inicio + PAGINA - 1)
            .execute()
        )
        if not resp.data:
            break
        for r in resp.data:
            if r["data"] not in datas:
                if len(datas) == 3:
                    return registros
                datas.append(r["data"])
            registros.append(r)
        inicio += PAGINA
    return registros


def atualizar_estoque_vendas():

    colunas_copiadas = [
        "id_loja", "id_produto", "categoria", "regiao", "nivel_estoque",
        "preco", "condicao_climatica", "preco_concorrente",
    ]
    ordem_colunas = [
        "data", "id_loja", "id_produto", "categoria", "regiao", "nivel_estoque",
        "unidades_vendidas", "preco", "desconto", "condicao_climatica",
        "promocao", "preco_concorrente", "sazonalidade", "demanda",
    ]

    hoje_dt = hoje()
    hoje_str = hoje_dt.isoformat()

    ja_existe = supabase.table(TABELA).select("data").eq("data", hoje_str).limit(1).execute()
    if ja_existe.data:
        print(f"{hoje_str} já foi atualizado.")
        return

    registros = buscar_ultimas_3_datas(hoje_str)
    if not registros:
        print("Tabela sem dados anteriores.")
        return

    df = pd.DataFrame(registros)
    ultima_data = df["data"].max()

    demanda = (
        df.sort_values("data", ascending=False)
        .groupby(["id_loja", "id_produto"])["demanda"]
        .apply(lambda s: s.head(3).mean())
        .round()
        .rename("demanda")
        .reset_index()
    )

    novo = df.loc[df["data"] == ultima_data, colunas_copiadas].merge(
        demanda, on=["id_loja", "id_produto"], how="left"
    )
    novo["data"] = hoje_str
    novo["unidades_vendidas"] = 0
    novo["desconto"] = 0
    novo["promocao"] = 0
    novo["sazonalidade"] = estacao(hoje_dt)
    novo = novo[ordem_colunas]

    linhas = json.loads(novo.to_json(orient="records"))
    for i in range(0, len(linhas), LOTE_INSERCAO):
        supabase.table(TABELA).insert(linhas[i:i + LOTE_INSERCAO]).execute()

    print(f"{len(linhas)} linhas inseridas para {hoje_str} ({estacao(hoje_dt)}).")


@st.cache_data(ttl=3600, show_spinner=False)
def garantir_atualizacao_diaria(hoje_str: str):
    #atualizar_estoque_vendas()
    pass


# 4. OPERAÇÕES: ESTOCAR E VENDER

def _linha_de_hoje(colunas: str, id_loja, id_produto):
    return (
        supabase.table(TABELA)
        .select(colunas)
        .eq("data", hoje().isoformat())
        .eq("id_loja", str(id_loja))
        .eq("id_produto", str(id_produto))
        .execute()
        .data
    )


def _atualizar_linha_de_hoje(valores: dict, id_loja, id_produto):
    (
        supabase.table(TABELA)
        .update(valores)
        .eq("data", hoje().isoformat())
        .eq("id_loja", str(id_loja))
        .eq("id_produto", str(id_produto))
        .execute()
    )


def produto_estocado(id_loja, id_produto, qtd_produto) -> tuple[bool, str]:
    linha = _linha_de_hoje("nivel_estoque", id_loja, id_produto)
    if not linha:
        return False, (f"Sem linha de hoje para {id_loja} / {id_produto}. "
                       "Rode a atualização diária antes.")

    antes = linha[0]["nivel_estoque"] or 0
    depois = antes + int(qtd_produto)
    _atualizar_linha_de_hoje({"nivel_estoque": depois}, id_loja, id_produto)
    return True, f"Estoque atualizado: {id_loja} / {id_produto}: {antes} → {depois}"


def produtos_vendidos(id_produto, id_loja, quantidade, clima,
                      preco_unitario, desconto, preco_concorrencia) -> tuple[bool, str]:
    linha = _linha_de_hoje("unidades_vendidas, preco, nivel_estoque", id_loja, id_produto)
    if not linha:
        return False, "Produto não encontrado no estoque dessa loja (rode a atualização diária)."

    atual = linha[0]
    estoque = atual["nivel_estoque"] or 0
    if estoque < quantidade:
        return False, "Estoque insuficiente."

    vendidas_antes = atual["unidades_vendidas"] or 0

    if vendidas_antes > 0:
        preco = max(float(atual["preco"] or 0), float(preco_unitario))
    else:
        preco = float(preco_unitario)

    chave_clima = str(clima).strip().lower()
    novos_valores = {
        "nivel_estoque": estoque - int(quantidade),
        "unidades_vendidas": vendidas_antes + int(quantidade),
        "condicao_climatica": CLIMA_EN.get(chave_clima, chave_clima).capitalize(),
        "preco": preco,
        "desconto": desconto,
        "preco_concorrente": preco_concorrencia,
    }
    _atualizar_linha_de_hoje(novos_valores, id_loja, id_produto)
    return True, (f"Venda registrada: {id_loja} / {id_produto} — "
                  f"{novos_valores['unidades_vendidas']} un. hoje, preço {preco:.2f}.")
