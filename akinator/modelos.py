"""
Etapa 5: os modelos de REGRESSÃO do projeto.

O motor bayesiano responde "quem é o campeão?". Dois modelos menores, treinados
com partidas simuladas, ajudam o motor em duas outras decisões:

┌──────────────────────┬──────────────────────────┬──────────────────────────┐
│ Modelo               │ Pergunta que responde    │ Tipo de problema         │
├──────────────────────┼──────────────────────────┼──────────────────────────┤
│ Regressão LOGÍSTICA  │ "Se eu chutar agora,     │ Classificação binária    │
│ (DecisorChute)       │  vou acertar?"           │ (sim/não -> probabilidade)│
├──────────────────────┼──────────────────────────┼──────────────────────────┤
│ Regressão LINEAR     │ "Quantas perguntas       │ Regressão                │
│ (EstimadorProgresso) │  ainda faltam?"          │ (prevê um número)        │
└──────────────────────┴──────────────────────────┴──────────────────────────┘

Ambos recebem o mesmo X: o estado da partida (veja motor.COLUNAS_ESTADO).
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from akinator import config
from akinator.motor import COLUNAS_ESTADO, MotorAkinator
from akinator.simulador import JogadorSimulado, simular_partida, trajetoria_sem_chute

CHANCE_NAO_SEI_TREINO = 0.05  # o jogador simulado diz "Não sei" em 5% das perguntas


# --------------------------------------------------------------------------
# Modelos "empacotados"
# --------------------------------------------------------------------------
class DecisorChute:
    """Regressão logística: estado da partida -> P(o palpite atual está certo).

    A fórmula aprendida é:
        z = w1·x1 + w2·x2 + w3·x3 + w4·x4 + b      (x já padronizado)
        P(acerto) = 1 / (1 + e^(-z))               (função sigmoide)

    Guardamos o Pipeline do scikit-learn, mas fazemos a conta "na mão" com
    NumPy: é muito mais rápido durante as simulações e mostra que um modelo
    treinado é, no fim das contas, só uma fórmula com pesos.
    """

    def __init__(self, pipeline: Pipeline):
        self.pipeline = pipeline
        escalador: StandardScaler = pipeline.named_steps["standardscaler"]
        regressao: LogisticRegression = pipeline.named_steps["logisticregression"]
        self.media = escalador.mean_
        self.escala = escalador.scale_
        self.pesos = regressao.coef_[0]
        self.intercepto = float(regressao.intercept_[0])

    def probabilidade_acerto(self, estado: np.ndarray) -> float:
        z = ((estado - self.media) / self.escala) @ self.pesos + self.intercepto
        return float(1.0 / (1.0 + np.exp(-z)))


class EstimadorProgresso:
    """Regressão linear: estado da partida -> perguntas que ainda faltam.

    Fórmula aprendida:  faltam = w1·x1 + w2·x2 + w3·x3 + w4·x4 + b
    """

    def __init__(self, modelo: LinearRegression):
        self.modelo = modelo
        self.pesos = modelo.coef_
        self.intercepto = float(modelo.intercept_)

    def prever(self, estado: np.ndarray) -> float:
        # Uma regressão linear pode prever valores negativos; "faltam -1
        # perguntas" não faz sentido, então limitamos em zero.
        return max(0.0, float(estado @ self.pesos + self.intercepto))


# --------------------------------------------------------------------------
# Geração dos dados de treino (partidas simuladas)
# --------------------------------------------------------------------------
def gerar_dados_decisor(motor: MotorAkinator, repeticoes: int, rng: np.random.Generator) -> pd.DataFrame:
    """Uma linha por pergunta respondida: estado + "acertaria se chutasse?"."""
    linhas = []
    id_partida = 0
    for _ in range(repeticoes):
        for campeao in range(motor.base.n_campeoes):
            jogador = JogadorSimulado(motor.base, campeao, rng, chance_nao_sei=CHANCE_NAO_SEI_TREINO)
            for estado, acertaria in trajetoria_sem_chute(motor, jogador, motor.max_perguntas):
                linhas.append([*estado, int(acertaria), id_partida])
            id_partida += 1
    return pd.DataFrame(linhas, columns=[*COLUNAS_ESTADO, "acertaria", "partida"])


def gerar_dados_progresso(motor: MotorAkinator, repeticoes: int, rng: np.random.Generator) -> pd.DataFrame:
    """Uma linha por momento da partida: estado + quantas perguntas ainda vieram.

    O motor já usa o decisor para saber quando chutar, então o "fim" de cada
    partida é exatamente o que o jogador verá na prática.
    """
    linhas = []
    id_partida = 0
    for _ in range(repeticoes):
        for campeao in range(motor.base.n_campeoes):
            jogador = JogadorSimulado(motor.base, campeao, rng, chance_nao_sei=CHANCE_NAO_SEI_TREINO)
            resultado = simular_partida(motor, jogador, max_chutes=1, registrar_estados=True)
            for estado in resultado.estados:
                faltam = resultado.n_perguntas - estado[COLUNAS_ESTADO.index("n_perguntas")]
                linhas.append([*estado, faltam, id_partida])
            id_partida += 1
    return pd.DataFrame(linhas, columns=[*COLUNAS_ESTADO, "perguntas_restantes", "partida"])


def _dividir_treino_teste(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa treino e teste POR PARTIDA.

    Os estados de uma mesma partida são muito parecidos entre si. Se alguns
    fossem para o treino e outros para o teste, o modelo seria testado em algo
    que ele praticamente já viu (VAZAMENTO DE DADOS), e as métricas ficariam
    otimistas demais. Com GroupShuffleSplit, cada partida inteira fica de um
    lado só.
    """
    divisor = GroupShuffleSplit(n_splits=1, test_size=config.PROPORCAO_TESTE,
                                random_state=config.SEMENTE)
    idx_treino, idx_teste = next(divisor.split(df, groups=df["partida"]))
    return df.iloc[idx_treino], df.iloc[idx_teste]


# --------------------------------------------------------------------------
# Treino + avaliação
# --------------------------------------------------------------------------
def treinar_decisor(df: pd.DataFrame) -> tuple[DecisorChute, dict]:
    treino, teste = _dividir_treino_teste(df)
    X_treino, y_treino = treino[COLUNAS_ESTADO], treino["acertaria"]
    X_teste, y_teste = teste[COLUNAS_ESTADO], teste["acertaria"]

    # StandardScaler deixa cada coluna com média 0 e desvio 1. Sem isso,
    # "n_perguntas" (0 a 25) pesaria mais do que "prob_max" (0 a 1) só por
    # estar em outra escala.
    pipeline = make_pipeline(StandardScaler(), LogisticRegression())

    # Validação cruzada: treina e testa 5 vezes em fatias diferentes do treino,
    # para ver se o desempenho é estável e não fruto de sorte.
    validacao = cross_val_score(pipeline, X_treino, y_treino, groups=treino["partida"],
                                cv=GroupKFold(n_splits=5), scoring="roc_auc")

    pipeline.fit(X_treino, y_treino)
    prob_teste = pipeline.predict_proba(X_teste)[:, 1]
    # Avaliamos no limiar que o jogo usa de verdade (não no padrão de 0,5).
    previsto = (prob_teste >= config.LIMIAR_CHUTE).astype(int)

    metricas = {
        "amostras_treino": len(treino),
        "amostras_teste": len(teste),
        "taxa_positivos": float(df["acertaria"].mean()),
        "limiar": config.LIMIAR_CHUTE,
        "acuracia": accuracy_score(y_teste, previsto),
        "precisao": precision_score(y_teste, previsto),
        "revocacao": recall_score(y_teste, previsto),
        "f1": f1_score(y_teste, previsto),
        "roc_auc": roc_auc_score(y_teste, prob_teste),
        "roc_auc_validacao_cruzada": [float(v) for v in validacao],
        "matriz_confusao": confusion_matrix(y_teste, previsto).tolist(),
        "coeficientes": dict(zip(COLUNAS_ESTADO, pipeline[-1].coef_[0].tolist())),
        "intercepto": float(pipeline[-1].intercept_[0]),
    }
    return DecisorChute(pipeline), metricas


def treinar_estimador_progresso(df: pd.DataFrame) -> tuple[EstimadorProgresso, dict]:
    treino, teste = _dividir_treino_teste(df)
    y_treino, y_teste = treino["perguntas_restantes"], teste["perguntas_restantes"]

    # 1) Regressão linear SIMPLES (uma variável): só a entropia.
    simples = LinearRegression().fit(treino[["entropia"]], y_treino)
    prev_simples = simples.predict(teste[["entropia"]])

    # 2) Regressão linear MÚLTIPLA (todas as variáveis do estado).
    multipla = LinearRegression().fit(treino[COLUNAS_ESTADO], y_treino)
    prev_multipla = np.clip(multipla.predict(teste[COLUNAS_ESTADO]), 0, None)

    # 3) Linha de base ingênua: sempre prever a média. Um modelo útil precisa
    #    ser melhor do que isso.
    prev_media = np.full(len(y_teste), y_treino.mean())

    # 4) Comparação com um modelo NÃO linear, bem mais complexo. Se ele não
    #    for muito melhor, a regressão linear é suficiente (e mais fácil de
    #    explicar). Não é usado no jogo, só serve como referência.
    nao_linear = HistGradientBoostingRegressor(random_state=config.SEMENTE)
    nao_linear.fit(treino[COLUNAS_ESTADO], y_treino)
    prev_nao_linear = nao_linear.predict(teste[COLUNAS_ESTADO])

    def avaliar(previsto):
        return {
            "mae": mean_absolute_error(y_teste, previsto),
            "rmse": root_mean_squared_error(y_teste, previsto),
            "r2": r2_score(y_teste, previsto),
        }

    metricas = {
        "amostras_treino": len(treino),
        "amostras_teste": len(teste),
        "linha_de_base_media": avaliar(prev_media),
        "simples_entropia": {
            **avaliar(prev_simples),
            "inclinacao": float(simples.coef_[0]),
            "intercepto": float(simples.intercept_),
        },
        "multipla": {
            **avaliar(prev_multipla),
            "coeficientes": dict(zip(COLUNAS_ESTADO, multipla.coef_.tolist())),
            "intercepto": float(multipla.intercept_),
        },
        "referencia_nao_linear": avaliar(prev_nao_linear),
    }
    return EstimadorProgresso(multipla), metricas


def treinar_tudo(motor: MotorAkinator, repeticoes: int = config.REPETICOES_TREINO) -> dict:
    """Pipeline completo de treino. Salva os modelos em modelos/ e as métricas em relatorios/."""
    rng = np.random.default_rng(config.SEMENTE)

    # Passo 1: a regressão logística aprende quando é seguro chutar.
    dados_decisor = gerar_dados_decisor(motor, repeticoes, rng)
    decisor, metricas_decisor = treinar_decisor(dados_decisor)
    motor.decisor = decisor

    # Passo 2: com o decisor ativo, simulamos partidas reais e a regressão
    # linear aprende quantas perguntas costumam faltar.
    dados_progresso = gerar_dados_progresso(motor, repeticoes, rng)
    estimador, metricas_progresso = treinar_estimador_progresso(dados_progresso)
    motor.estimador_progresso = estimador

    config.PASTA_MODELOS.mkdir(exist_ok=True)
    joblib.dump(decisor, config.ARQUIVO_DECISOR)
    joblib.dump(estimador, config.ARQUIVO_PROGRESSO)

    metricas = {"decisor_chute": metricas_decisor, "estimador_progresso": metricas_progresso}
    config.PASTA_RELATORIOS.mkdir(exist_ok=True)
    config.ARQUIVO_METRICAS.write_text(
        json.dumps(metricas, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )
    return metricas


def carregar_modelos() -> tuple[DecisorChute | None, EstimadorProgresso | None]:
    """Carrega os modelos salvos; devolve None para os que ainda não existem."""
    decisor = joblib.load(config.ARQUIVO_DECISOR) if config.ARQUIVO_DECISOR.exists() else None
    progresso = joblib.load(config.ARQUIVO_PROGRESSO) if config.ARQUIVO_PROGRESSO.exists() else None
    return decisor, progresso
