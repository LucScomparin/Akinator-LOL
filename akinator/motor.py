"""
Etapa 3: o MOTOR do Akinator (classificação probabilística).

Ideia central
-------------
O motor mantém uma PROBABILIDADE para cada campeão: "qual a chance de ser ele?".
No começo, todos têm a mesma chance (1/173). A cada resposta, usamos o
Teorema de Bayes para atualizar essas chances:

    P(campeão | resposta)  ∝  P(resposta | campeão) × P(campeão)
         (depois)               (verossimilhança)       (antes)

Isso é um classificador NAIVE BAYES: ele trata cada resposta como uma
evidência independente e multiplica todas elas.

Qual pergunta fazer?
--------------------
Para usar o MÍNIMO de perguntas, escolhemos sempre a que tem o maior
GANHO DE INFORMAÇÃO: a pergunta que, em média, mais reduz a nossa incerteza
(medida pela ENTROPIA, em bits). É o mesmo critério que uma Árvore de Decisão
usa para escolher onde dividir os dados.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from akinator import config
from akinator.perguntas import BaseDeConhecimento, Pergunta

if TYPE_CHECKING:  # só para o editor de código entender os tipos
    from akinator.modelos import DecisorChute, EstimadorProgresso

# Cada resposta vira um número: "qual a chance de a resposta verdadeira ser Sim?"
RESPOSTAS: dict[str, float] = {
    "Sim": 1.0,
    "Provavelmente sim": 0.75,
    "Não sei": 0.5,
    "Provavelmente não": 0.25,
    "Não": 0.0,
}

# Ordem fixa dos atributos que descrevem o "estado" de uma partida.
# Os modelos de regressão (modelos.py) aprendem a partir deles.
COLUNAS_ESTADO = ["prob_max", "margem", "entropia", "n_perguntas"]


# --------------------------------------------------------------------------
# Funções matemáticas
# --------------------------------------------------------------------------
def entropia(probabilidades: np.ndarray, axis: int = 0) -> np.ndarray | float:
    """Entropia de Shannon, em bits: H = -Σ p · log2(p).

    Mede a INCERTEZA de uma distribuição de probabilidades:
      - 173 campeões igualmente prováveis -> log2(173) ≈ 7,43 bits
      - um único campeão com 100%          -> 0 bits (certeza total)

    Interpretação útil: são necessárias, no mínimo, cerca de H perguntas de
    sim/não perfeitas para eliminar essa incerteza.
    """
    p = np.clip(probabilidades, 1e-15, 1.0)  # evita log(0)
    return -(probabilidades * np.log2(p)).sum(axis=axis)


def ganho_de_informacao(probabilidades: np.ndarray, p_sim: np.ndarray) -> np.ndarray:
    """Calcula o ganho de informação de TODAS as perguntas de uma vez.

    Args:
        probabilidades: chance atual de cada campeão, formato (n_campeoes,).
        p_sim: P(jogador responde "Sim" | campeão), formato (n_campeoes, n_perguntas).

    Returns:
        Vetor (n_perguntas,) com quantos bits de incerteza cada pergunta
        elimina, em média. Ganho = H(antes) - H_média(depois).
    """
    # Chance de o jogador responder "Sim" a cada pergunta (média ponderada).
    chance_sim = probabilidades @ p_sim                       # (n_perguntas,)
    chance_nao = 1.0 - chance_sim

    # Como ficariam as probabilidades em cada cenário (Bayes, ainda sem normalizar).
    depois_sim = probabilidades[:, None] * p_sim              # (n_campeoes, n_perguntas)
    depois_nao = probabilidades[:, None] * (1.0 - p_sim)

    # Normaliza (divide pela soma) e mede a entropia de cada cenário.
    h_sim = entropia(depois_sim / np.maximum(chance_sim, 1e-15), axis=0)
    h_nao = entropia(depois_nao / np.maximum(chance_nao, 1e-15), axis=0)

    h_esperada = chance_sim * h_sim + chance_nao * h_nao
    return entropia(probabilidades) - h_esperada


# --------------------------------------------------------------------------
# Motor (conhecimento fixo, compartilhado entre partidas)
# --------------------------------------------------------------------------
class MotorAkinator:
    """Guarda a base de conhecimento e cria partidas.

    Um único motor pode atender várias partidas ao mesmo tempo, o que será
    útil quando o projeto tiver um front-end web com vários usuários.
    """

    def __init__(
        self,
        base: BaseDeConhecimento,
        decisor: DecisorChute | None = None,
        estimador_progresso: EstimadorProgresso | None = None,
        limiar_chute: float = config.LIMIAR_CHUTE,
        max_perguntas: int = config.MAX_PERGUNTAS,
    ):
        self.base = base
        self.decisor = decisor
        self.estimador_progresso = estimador_progresso
        self.limiar_chute = limiar_chute
        self.max_perguntas = max_perguntas

        # Modelo de erro do jogador: se o certo é "Sim", ele responde "Sim"
        # com chance (1 - erro); se o certo é "Não", responde "Sim" com chance erro.
        # Para dados desconhecidos (0.5), a chance fica em 50%.
        erro = base.taxas_erro                                    # (n_perguntas,)
        self.p_sim = erro + (1.0 - 2.0 * erro) * base.matriz      # (n_campeoes, n_perguntas)

    @property
    def perguntas(self) -> list[Pergunta]:
        return self.base.perguntas

    def nova_partida(self) -> Partida:
        return Partida(self)

    def verossimilhanca(self, indice_pergunta: int, resposta: float) -> np.ndarray:
        """P(esta resposta | campeão) para cada campeão.

        "Provavelmente sim" (0.75) é tratado como 75% "Sim" + 25% "Não".
        "Não sei" (0.5) dá o mesmo valor para todos, ou seja, não muda nada.
        """
        p = self.p_sim[:, indice_pergunta]
        return resposta * p + (1.0 - resposta) * (1.0 - p)


# --------------------------------------------------------------------------
# Partida (estado que muda a cada resposta)
# --------------------------------------------------------------------------
class Partida:
    """Uma partida em andamento.

    O estado inteiro é definido pelo HISTÓRICO de respostas e pelos palpites
    rejeitados. Por isso é fácil desfazer uma resposta e salvar/carregar a
    partida como JSON (útil para um front-end web).
    """

    def __init__(self, motor: MotorAkinator):
        self.motor = motor
        self.historico: list[tuple[int, float]] = []   # (índice da pergunta, resposta)
        self.rejeitados: list[int] = []                # campeões que já erramos
        n = motor.base.n_campeoes
        self.probabilidades = np.full(n, 1.0 / n)      # começa uniforme

    # ---------------------------------------------------------------- respostas
    def responder(self, indice_pergunta: int, resposta: float) -> None:
        """Atualiza as probabilidades com uma nova resposta (Teorema de Bayes)."""
        if not 0.0 <= resposta <= 1.0:
            raise ValueError("A resposta deve estar entre 0 (Não) e 1 (Sim).")
        if indice_pergunta in self.perguntas_feitas:
            raise ValueError("Essa pergunta já foi respondida.")
        self.historico.append((indice_pergunta, resposta))
        self.probabilidades = self._normalizar(
            self.probabilidades * self.motor.verossimilhanca(indice_pergunta, resposta)
        )

    def desfazer(self) -> None:
        """Remove a última resposta e recalcula tudo a partir do histórico."""
        if self.historico:
            self.historico.pop()
            self._recalcular()

    def rejeitar_palpite(self, indice_campeao: int) -> None:
        """O jogador disse que o palpite está errado: zera a chance desse campeão."""
        self.rejeitados.append(indice_campeao)
        self.probabilidades[indice_campeao] = 0.0
        self.probabilidades = self._normalizar(self.probabilidades)

    def _recalcular(self) -> None:
        n = self.motor.base.n_campeoes
        probs = np.full(n, 1.0 / n)
        for indice, resposta in self.historico:
            probs = self._normalizar(probs * self.motor.verossimilhanca(indice, resposta))
        probs[self.rejeitados] = 0.0
        self.probabilidades = self._normalizar(probs)

    @staticmethod
    def _normalizar(probs: np.ndarray) -> np.ndarray:
        """Divide pela soma para que todas as probabilidades somem 1 (100%)."""
        total = probs.sum()
        if total <= 0:  # aconteceria só se todos fossem rejeitados
            return np.full_like(probs, 1.0 / probs.size)
        return probs / total

    # ---------------------------------------------------------------- perguntas
    @property
    def perguntas_feitas(self) -> set[int]:
        return {indice for indice, _ in self.historico}

    @property
    def n_perguntas(self) -> int:
        return len(self.historico)

    def ganhos(self) -> np.ndarray:
        """Ganho de informação de cada pergunta; as já feitas recebem -1."""
        ganhos = ganho_de_informacao(self.probabilidades, self.motor.p_sim)
        ganhos[list(self.perguntas_feitas)] = -1.0
        return ganhos

    def proxima_pergunta(self, rng: np.random.Generator | None = None) -> int | None:
        """Índice da melhor pergunta, ou None se nenhuma ajuda mais.

        Se um gerador aleatório (rng) for passado, escolhe uma pergunta
        AO ACASO. Isso existe só para comparação nos experimentos.
        """
        disponiveis = [i for i in range(self.motor.base.n_perguntas)
                       if i not in self.perguntas_feitas]
        if not disponiveis:
            return None
        if rng is not None:
            return int(rng.choice(disponiveis))
        ganhos = self.ganhos()
        melhor = int(np.argmax(ganhos))
        return melhor if ganhos[melhor] > 1e-6 else None

    # ---------------------------------------------------------------- palpites
    def ranking(self, k: int = 5) -> list[tuple[int, float]]:
        """Os k campeões mais prováveis, do maior para o menor."""
        ordem = np.argsort(self.probabilidades)[::-1][:k]
        return [(int(i), float(self.probabilidades[i])) for i in ordem]

    def palpite(self) -> int:
        return int(np.argmax(self.probabilidades))

    def estado(self) -> np.ndarray:
        """Resumo numérico da partida, na ordem de COLUNAS_ESTADO.

        É a "entrada" (X) dos modelos de regressão linear e logística.
        """
        top2 = np.sort(self.probabilidades)[-2:]
        return np.array([
            top2[1],                         # prob_max: chance do favorito
            top2[1] - top2[0],               # margem: distância para o 2º colocado
            entropia(self.probabilidades),   # entropia: incerteza total (bits)
            self.n_perguntas,                # n_perguntas: quantas já foram feitas
        ])

    def confianca(self) -> float:
        """Chance estimada de o palpite atual estar CERTO (0 a 1).

        Com o modelo de regressão logística treinado, a confiança é calibrada
        com dados simulados. Sem ele, usamos a própria probabilidade do favorito.
        """
        if self.motor.decisor is not None:
            return self.motor.decisor.probabilidade_acerto(self.estado())
        return float(self.probabilidades.max())

    def deve_chutar(self) -> bool:
        if self.n_perguntas < config.MIN_PERGUNTAS_ANTES_DE_CHUTAR:
            return False
        if self.n_perguntas >= self.motor.max_perguntas:
            return True
        return self.confianca() >= self.motor.limiar_chute

    def perguntas_restantes(self) -> float | None:
        """Estimativa (regressão linear) de quantas perguntas ainda faltam."""
        if self.motor.estimador_progresso is None:
            return None
        return self.motor.estimador_progresso.prever(self.estado())

    # ---------------------------------------------------------------- salvar/carregar
    def para_dict(self) -> dict:
        """Estado da partida em formato JSON (ids em vez de índices)."""
        base = self.motor.base
        return {
            "historico": [[base.perguntas[i].id, r] for i, r in self.historico],
            "rejeitados": [base.nomes[i] for i in self.rejeitados],
        }

    @classmethod
    def de_dict(cls, motor: MotorAkinator, dados: dict) -> Partida:
        partida = cls(motor)
        ids = {p.id: i for i, p in enumerate(motor.base.perguntas)}
        partida.historico = [(ids[id_], float(r)) for id_, r in dados["historico"]]
        partida.rejeitados = [motor.base.indice_do_campeao(n) for n in dados["rejeitados"]]
        partida._recalcular()
        return partida
