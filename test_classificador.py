import pandas as pd
import pytest

from avaliar import avaliar
from classificador import DADOS, TAREFAS, classificar


def test_mensagem_clara():
    resultado = classificar("como faço para cancelar minha assinatura?")
    assert resultado["assunto"][0] == "cancelamento"
    assert resultado["urgencia"][0] == "normal"
    assert set(resultado) == set(TAREFAS)


def test_mensagem_vazia():
    with pytest.raises(ValueError):
        classificar("   ")


def test_treino_e_teste_nao_se_repetem():
    treino, teste = (pd.read_csv(DADOS / nome) for nome in ("treino.csv", "teste.csv"))
    assert not set(treino["texto"]) & set(teste["texto"])


def test_supera_a_resposta_mais_comum():
    resultado, _ = avaliar()
    assert (resultado["acerto"] > resultado["chute"]).all()
