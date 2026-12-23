"""
LINHA DE BASE (baseline): Árvore de Decisão do scikit-learn.

Foi o modelo da versão 1 do projeto. Uma árvore de decisão também é uma
sequência de perguntas, escolhidas pelo mesmo critério de ganho de informação
(criterion="entropy"). A diferença está em COMO ela usa as respostas:

  - Árvore: cada resposta manda para um galho, sem volta. Uma única resposta
    errada leva ao campeão errado.
  - Motor bayesiano: cada resposta apenas aumenta ou diminui probabilidades.
    Uma resposta errada atrasa, mas raramente impede o acerto.

Comparar os dois mostra por que o motor bayesiano é a escolha certa para um
jogo em que pessoas reais erram.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from akinator import config
from akinator.perguntas import BaseDeConhecimento
from akinator.simulador import JogadorSimulado


def treinar_arvore(base: BaseDeConhecimento) -> DecisionTreeClassifier:
    """X = matriz de respostas; y = índice de cada campeão (uma classe por campeão)."""
    arvore = DecisionTreeClassifier(criterion="entropy", random_state=config.SEMENTE)
    # O scikit-learn avisa quando há quase uma classe por amostra, porque isso
    # costuma ser um engano. Aqui é proposital: cada campeão é uma classe.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The number of unique classes")
        return arvore.fit(base.matriz, np.arange(base.n_campeoes))


def profundidade_por_campeao(arvore: DecisionTreeClassifier, base: BaseDeConhecimento) -> np.ndarray:
    """Quantas perguntas a árvore faz até chegar em cada campeão (respostas perfeitas)."""
    caminhos = arvore.decision_path(base.matriz)       # nós visitados por campeão
    return np.asarray(caminhos.sum(axis=1)).ravel() - 1  # nós - 1 = perguntas


def jogar_arvore(arvore: DecisionTreeClassifier, jogador: JogadorSimulado) -> tuple[int, int]:
    """Percorre a árvore respondendo com o jogador simulado.

    Returns:
        (campeão previsto, número de perguntas feitas)
    """
    no = arvore.tree_
    atual, perguntas = 0, 0
    while no.children_left[atual] != -1:  # -1 significa "folha" (fim do galho)
        resposta = jogador.responder(int(no.feature[atual]))
        perguntas += 1
        # scikit-learn: valor <= limiar vai para a esquerda; senão, direita.
        atual = no.children_left[atual] if resposta <= no.threshold[atual] else no.children_right[atual]
    classe = int(np.argmax(no.value[atual]))
    return int(arvore.classes_[classe]), perguntas


def avaliar_arvore(
    arvore: DecisionTreeClassifier,
    base: BaseDeConhecimento,
    rng: np.random.Generator,
    repeticoes: int = 3,
    taxa_erro: float | None = None,
    chance_nao_sei: float = 0.0,
) -> dict:
    acertos, perguntas = [], []
    for _ in range(repeticoes):
        for campeao in range(base.n_campeoes):
            jogador = JogadorSimulado(base, campeao, rng, taxa_erro, chance_nao_sei)
            previsto, n = jogar_arvore(arvore, jogador)
            acertos.append(previsto == campeao)
            perguntas.append(n)
    perguntas = np.array(perguntas)
    return {
        "partidas": len(acertos),
        "acuracia": float(np.mean(acertos)),
        "media_perguntas": float(perguntas.mean()),
        "mediana_perguntas": float(np.median(perguntas)),
        "max_perguntas": int(perguntas.max()),
        "perguntas_por_partida": perguntas.tolist(),
    }
