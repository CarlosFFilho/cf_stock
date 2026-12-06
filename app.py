import base64
from datetime import date
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Estoque e Vendas", layout="wide")  # primeiro comando Streamlit

from config import LOJAS, PRODUTOS, CLIMAS_UI
from banco import hoje, garantir_atualizacao_diaria, produto_estocado, produtos_vendidos
from modelo import sugestao_reposicao, painel_sugestoes
from historico import carregar_historico_loja, filtrar_historico
from graficos import (
    grafico_kpis_vendas, grafico_estoque, grafico_faturamento_tempo,
    secao_ranking, secao_calor, secao_sazonalidade,
)
from estilo import aplicar_estilo


def _resultado_operacao(ok: bool, mensagem: str):
    if ok:
        _historico_hoje.clear()
        #buscar_vendas_recentes.clear()
        #sugestao_reposicao.clear()
        sugestao_precos.clear()
        st.success(mensagem)
    else:
        st.error(mensagem)


def _logo():
    logo = Path(__file__).parent / "logo.png"
    if logo.exists():
        b64 = base64.b64encode(logo.read_bytes()).decode()
        st.markdown(
            '<div style="display:flex; justify-content:center; margin-bottom:15px;">'
            f'<img src="data:image/png;base64,{b64}" width="98"></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown("LOGO")


def barra_lateral():
    with st.sidebar:
        _logo()
        st.divider()

        # Adicionar produtos ao estoque

        st.markdown("### ADICIONAR PRODUTOS AO ESTOQUE")
        with st.form("form_estoque", clear_on_submit=True):
            id_loja = st.selectbox("ID LOJA", LOJAS)
            id_produto = st.selectbox("ID PRODUTO", PRODUTOS)
            qtd_produto = st.number_input("QUANTIDADE", min_value=1, step=1)
            adicionar = st.form_submit_button("ADICIONAR AO ESTOQUE", type="primary")

        #if adicionar:
            #_resultado_operacao(*produto_estocado(id_loja, id_produto, int(qtd_produto)))

        st.divider()


        # Vender produtos

        st.markdown("### VENDER PRODUTOS")
        with st.form("form_venda", clear_on_submit=True):
            v_id_produto = st.selectbox("ID PRODUTO", PRODUTOS)
            v_id_loja = st.selectbox("ID LOJA", LOJAS)
            quantidade = st.number_input("QUANTIDADE", min_value=1, step=1)
            clima = st.selectbox("CLIMA", CLIMAS_UI)
            preco_unitario = st.number_input("PREÇO UNITÁRIO (R$)", min_value=0.0,
                                             step=0.01, format="%.2f")
            desconto = st.number_input("DESCONTO (%)", min_value=0.0, max_value=100.0, step=0.5)
            preco_concorrencia = st.number_input("PREÇO CONCORRÊNCIA (R$)", min_value=0.0,
                                                 step=0.01, format="%.2f")
            vender = st.form_submit_button("REGISTRAR VENDA", type="primary")

        #if vender:
            #_resultado_operacao(*produtos_vendidos(v_id_produto, v_id_loja, int(quantidade), clima,preco_unitario, desconto, preco_concorrencia))

def botao_sugestoes():
    if st.button("SUGESTÕES DE REPOSIÇÃO", key="btn_sugestoes", use_container_width=True):
        painel_sugestoes()

def filtro_periodo(historico: pd.DataFrame) -> tuple[date, date]:
    dmin = historico["data"].min().date()
    dmax = historico["data"].max().date()
    col_de, col_ate, _, col_btn = st.columns([1, 1, 3, 1], vertical_alignment="bottom")
    with col_de:
        inicio = st.date_input("DE", value=dmin, min_value=dmin, max_value=dmax,
                               format="DD/MM/YYYY")
    with col_ate:
        fim = st.date_input("ATÉ", value=dmax, min_value=dmin, max_value=dmax,
                            format="DD/MM/YYYY")
    with col_btn:
        botao_sugestoes()
    if inicio > fim:
        st.warning("Datas invertidas")
        inicio, fim = fim, inicio
    return inicio, fim


def main():
    garantir_atualizacao_diaria(hoje().isoformat())
    aplicar_estilo()
    barra_lateral()
    barra = st.container(key="barra_topo")

    with barra:
        loja_sel = (
            st.segmented_control("LOJA", LOJAS, selection_mode="single",
                                 default=LOJAS[0], key="filtro_loja")
            or st.session_state.get("loja_ativa", LOJAS[0])
        )
        st.session_state.loja_ativa = loja_sel

        produtos_sel = st.segmented_control(
            "PRODUTOS", PRODUTOS, selection_mode="multi",
            format_func=lambda p: f"P{int(p[1:])}", key="filtro_produtos",
        ) or []

    historico = carregar_historico_loja(loja_sel)

    with barra:
        if not historico.empty:
            inicio, fim = filtro_periodo(historico)

    with st.container(key="conteudo"):
        if historico.empty:
            st.info("Nenhum registro para esta loja.")
            return

        df = filtrar_historico(historico, produtos_sel, inicio, fim)

        st.caption(f"Período: {inicio:%d/%m/%Y} a {fim:%d/%m/%Y}")
        
        grafico_kpis_vendas(df)

        st.subheader("Monitoramento de estoque")
        grafico_estoque(df, loja_sel, fim)

        st.divider()
        st.subheader("Desempenho de vendas")
        grafico_faturamento_tempo(df)

        st.divider()
        secao_ranking(df)

        st.divider()
        secao_calor(df)

        st.divider()
        secao_sazonalidade(df)


main()
