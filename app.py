"""Tela do classificador. Para abrir: streamlit run app.py"""
import streamlit as st

from classificador import classificar

CONFIANCA_MINIMA = 0.5
NOMES = {"assunto": "Assunto", "urgencia": "Urgência", "sentimento": "Sentimento"}

st.set_page_config(page_title="Classificador de atendimento")
st.title("Classificador de atendimento")
st.write("Escreva a mensagem de um cliente e veja o assunto, a urgência e o sentimento.")

mensagem = st.text_area("Mensagem do cliente", "Meu pedido não chegou e preciso dele hoje!")

if st.button("Classificar", type="primary"):
    if not mensagem.strip():
        st.warning("Escreva uma mensagem para classificar.")
    else:
        resultado = classificar(mensagem)
        for coluna, (tarefa, (resposta, confianca)) in zip(st.columns(3), resultado.items()):
            coluna.metric(NOMES[tarefa], resposta.capitalize())
            coluna.caption(f"Confiança: {confianca:.0%}")
        if min(confianca for _, confianca in resultado.values()) < CONFIANCA_MINIMA:
            st.info("O modelo está em dúvida. Vale uma pessoa conferir esta mensagem.")
