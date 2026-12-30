"""Mede os acertos em mensagens que o modelo nunca viu e salva o gráfico."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from classificador import DADOS, TAREFAS, treinar

NOMES = {"assunto": "Assunto", "urgencia": "Urgência", "sentimento": "Sentimento"}


def avaliar():
    treino = pd.read_csv(DADOS / "treino.csv")
    teste = pd.read_csv(DADOS / "teste.csv")
    linhas, erros = [], []
    for tarefa in TAREFAS:
        previsto = treinar()[tarefa].predict(teste["texto"])
        chute = treino[tarefa].mode()[0]  # responder sempre a classe mais comum
        linhas.append({
            "tarefa": NOMES[tarefa],
            "acerto": accuracy_score(teste[tarefa], previsto),
            "f1_macro": f1_score(teste[tarefa], previsto, average="macro"),
            "chute": (teste[tarefa] == chute).mean(),
        })
        for texto, certo, dado in zip(teste["texto"], teste[tarefa], previsto):
            if certo != dado:
                erros.append({"tarefa": tarefa, "texto": texto, "certo": certo, "previsto": dado})
    return pd.DataFrame(linhas), pd.DataFrame(erros)


def salvar_grafico(resultado, caminho):
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    for i, linha in resultado[::-1].reset_index(drop=True).iterrows():
        ax.barh(i + 0.19, linha["acerto"], 0.34, color="#12806a", label="Modelo" if i == 0 else None)
        ax.barh(i - 0.19, linha["chute"], 0.34, color="#b9c4c2", label="Resposta mais comum" if i == 0 else None)
        ax.text(linha["acerto"] + 0.01, i + 0.19, f"{linha['acerto']:.0%}", va="center")
        ax.text(linha["chute"] + 0.01, i - 0.19, f"{linha['chute']:.0%}", va="center")
    ax.set_yticks(range(len(resultado)), resultado["tarefa"][::-1])
    ax.set_xlim(0, 1.08)
    ax.set_xticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Acertos em mensagens nunca vistas pelo modelo", loc="left")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0), ncols=2)
    fig.savefig(caminho, dpi=150)


if __name__ == "__main__":
    resultado, erros = avaliar()
    print(resultado.round(2).to_string(index=False))
    print(f"\n{len(erros)} erros:")
    print(erros.to_string(index=False))
    salvar_grafico(resultado, "resultado.png")
