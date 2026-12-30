"""Classifica mensagens de atendimento por assunto, urgência e sentimento.

Uso:
    python classificador.py "meu pedido não chegou e preciso dele hoje"
"""
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

DADOS = Path(__file__).parent / "dados"
TAREFAS = ["assunto", "urgencia", "sentimento"]


def criar_modelo():
    """Junta palavras inteiras e pedaços de palavras, para tolerar erros de digitação."""
    textos = make_union(
        TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2), sublinear_tf=True),
        TfidfVectorizer(strip_accents="unicode", analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
    )
    return make_pipeline(textos, LogisticRegression(alpha=0.1, class_weight="balanced", max_iter=1000))


@lru_cache(maxsize=1)
def treinar():
    """Treina um modelo para cada tarefa usando dados/treino.csv."""
    treino = pd.read_csv(DADOS / "treino.csv")
    return {tarefa: criar_modelo().fit(treino["texto"], treino[tarefa]) for tarefa in TAREFAS}


def classificar(texto):
    """Devolve, para cada tarefa, a resposta e a confiança do modelo (0 a 1)."""
    if not texto.strip():
        raise ValueError("Escreva uma mensagem para classificar.")
    resultado = {}
    for tarefa, modelo in treinar().items():
        chances = modelo.predict_proba([texto])[0]
        melhor = chances.argmax()
        resultado[tarefa] = (modelo.classes_[melhor], float(chances[melhor]))
    return resultado


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    try:
        for tarefa, (resposta, confianca) in classificar(" ".join(sys.argv[1:])).items():
            print(f"{tarefa:<11} {resposta:<16} {confianca:.0%}")
    except ValueError as erro:
        sys.exit(str(erro))
