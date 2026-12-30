# Classificador de mensagens de atendimento

Lê a mensagem de um cliente e responde três perguntas: **qual é o assunto, se é urgente e qual é o sentimento**. A ideia é ajudar uma equipe de atendimento a saber o que responder primeiro.

> "Meu pedido não chegou e preciso dele hoje!" → **entrega**, urgência **alta**, sentimento **negativo**

## Resultado

Testei em 40 mensagens que o modelo nunca viu:

![Acertos do modelo em assunto, urgência e sentimento](resultado.png)

A barra cinza mostra quanto acertaria quem respondesse sempre a opção mais comum. Ela serve para saber se o modelo aprendeu de verdade.

**Onde ele erra:** principalmente no assunto, quando a mensagem usa palavras que não estavam no treino, como "motoboy" ou "pacote". Por isso, a tela avisa quando a confiança é baixa e sugere que uma pessoa confira.

## Como usar

Precisa do Python 3.12 ou mais novo.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Pelo terminal, sem abrir a tela:

```bash
python classificador.py "meu pedido não chegou e preciso dele hoje"
```

## Como funciona

1. Cada mensagem vira números com TF-IDF, usando palavras inteiras e pedaços de palavras.
2. Três modelos de regressão logística, um para cada pergunta, aprendem com 120 exemplos.
3. `avaliar.py` mede os acertos em mensagens separadas do treino, mostra cada erro e gera o gráfico.
4. `pytest` confere, entre outras coisas, que nenhuma mensagem de teste aparece no treino.

## Limites

- Todas as mensagens são fictícias, escritas com ajuda de IA. Com clientes reais, o resultado pode ser diferente.
- O teste tem só 40 mensagens, então as porcentagens são uma estimativa.
