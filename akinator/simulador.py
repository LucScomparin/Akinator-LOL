"""
Etapa 4: SIMULAÇÃO de jogadores.

Problema: para treinar e avaliar modelos precisamos de MUITAS partidas, e não
temos milhares de pessoas jogando. Solução: um jogador simulado que "pensa"
em um campeão e responde às perguntas consultando a base de conhecimento,
cometendo erros de vez em quando, como uma pessoa real.

Isso se chama gerar DADOS SINTÉTICOS. É uma técnica comum quando dados
reais são caros ou ainda não existem.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from akinator.motor import MotorAkinator
from akinator.perguntas import DESCONHECIDO, BaseDeConhecimento


class JogadorSimulado:
    """Finge ser uma pessoa pensando no campeão `indice_campeao`.

    Args:
        taxa_erro: chance de responder errado. Se for None, usa a taxa de
            cada tipo de pergunta (jogador "realista": erra mais nas subjetivas).
        chance_nao_sei: chance de responder "Não sei" mesmo sabendo.
    """

    def __init__(
        self,
        base: BaseDeConhecimento,
        indice_campeao: int,
        rng: np.random.Generator,
        taxa_erro: float | None = None,
        chance_nao_sei: float = 0.0,
    ):
        self.base = base
        self.campeao = indice_campeao
        self.rng = rng
        self.taxa_erro = taxa_erro
        self.chance_nao_sei = chance_nao_sei

    def responder(self, indice_pergunta: int) -> float:
        valor = self.base.matriz[self.campeao, indice_pergunta]
        if valor == DESCONHECIDO:
            # A base não sabe a resposta; a pessoa responde qualquer coisa.
            return float(self.rng.choice([0.0, 0.5, 1.0]))
        if self.rng.random() < self.chance_nao_sei:
            return 0.5
        erro = self.base.taxas_erro[indice_pergunta] if self.taxa_erro is None else self.taxa_erro
        if self.rng.random() < erro:
            return 1.0 - valor  # resposta invertida (o jogador se enganou)
        return float(valor)


@dataclass
class ResultadoPartida:
    campeao: int
    acertou: bool
    n_perguntas: int
    n_chutes: int
    estados: list[np.ndarray] = field(default_factory=list)


def simular_partida(
    motor: MotorAkinator,
    jogador: JogadorSimulado,
    max_chutes: int = 1,
    perguntas_aleatorias: np.random.Generator | None = None,
    registrar_estados: bool = False,
) -> ResultadoPartida:
    """Joga uma partida completa entre o motor e o jogador simulado.

    Args:
        max_chutes: quantos palpites o motor pode dar antes de perder.
        perguntas_aleatorias: se informado, o motor escolhe perguntas ao acaso
            (usado para mostrar a importância do ganho de informação).
        registrar_estados: guarda o estado antes de cada decisão; são esses
            estados que viram dados de treino da regressão linear.
    """
    partida = motor.nova_partida()
    estados: list[np.ndarray] = []
    chutes = 0
    while True:
        if registrar_estados:
            estados.append(partida.estado())
        pergunta = None if partida.deve_chutar() else partida.proxima_pergunta(perguntas_aleatorias)

        if pergunta is None:  # hora de chutar
            chute = partida.palpite()
            chutes += 1
            if chute == jogador.campeao or chutes >= max_chutes:
                return ResultadoPartida(
                    campeao=jogador.campeao,
                    acertou=chute == jogador.campeao,
                    n_perguntas=partida.n_perguntas,
                    n_chutes=chutes,
                    estados=estados,
                )
            partida.rejeitar_palpite(chute)
            continue

        partida.responder(pergunta, jogador.responder(pergunta))


def trajetoria_sem_chute(
    motor: MotorAkinator, jogador: JogadorSimulado, max_perguntas: int
) -> list[tuple[np.ndarray, bool]]:
    """Faz perguntas SEM nunca chutar e registra, a cada passo:
    (estado da partida, "se chutasse agora, acertaria?").

    Esses pares são os dados de treino da regressão logística: ela aprende a
    olhar para o estado e prever se o palpite estaria certo.
    """
    partida = motor.nova_partida()
    exemplos = []
    for _ in range(max_perguntas):
        pergunta = partida.proxima_pergunta()
        if pergunta is None:
            break
        partida.responder(pergunta, jogador.responder(pergunta))
        exemplos.append((partida.estado(), partida.palpite() == jogador.campeao))
        if partida.probabilidades.max() > 0.999:
            break  # a partir daqui os estados seriam todos iguais
    return exemplos


def avaliar(
    motor: MotorAkinator,
    rng: np.random.Generator,
    repeticoes: int = 3,
    taxa_erro: float | None = None,
    chance_nao_sei: float = 0.0,
    max_chutes: int = 1,
    perguntas_aleatorias: bool = False,
) -> dict:
    """Joga `repeticoes` partidas para CADA campeão e resume os resultados."""
    resultados = []
    for _ in range(repeticoes):
        for campeao in range(motor.base.n_campeoes):
            jogador = JogadorSimulado(motor.base, campeao, rng, taxa_erro, chance_nao_sei)
            resultados.append(simular_partida(
                motor, jogador, max_chutes=max_chutes,
                perguntas_aleatorias=rng if perguntas_aleatorias else None,
            ))
    return resumir(resultados)


def resumir(resultados: list[ResultadoPartida]) -> dict:
    perguntas = np.array([r.n_perguntas for r in resultados])
    return {
        "partidas": len(resultados),
        "acuracia": float(np.mean([r.acertou for r in resultados])),
        "media_perguntas": float(perguntas.mean()),
        "mediana_perguntas": float(np.median(perguntas)),
        "max_perguntas": int(perguntas.max()),
        "perguntas_por_partida": perguntas.tolist(),
    }
