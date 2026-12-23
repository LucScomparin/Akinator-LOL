"""
Etapa 6: EXPERIMENTOS de avaliação.

Responde, com números, às perguntas que qualquer recrutador faria:

1. O motor é melhor do que a árvore de decisão?      -> comparar_ruido()
2. Escolher a pergunta pelo ganho de informação importa? -> comparar_ruido()
3. Qual limiar de confiança usar para chutar?         -> curva_limiar()
4. As probabilidades do modelo são confiáveis?        -> calibracao()

Todos os experimentos usam sementes fixas: rodar de novo dá o mesmo resultado.
"""

from __future__ import annotations

import json

import numpy as np

from akinator import config
from akinator.arvore import avaliar_arvore, profundidade_por_campeao, treinar_arvore
from akinator.modelos import CHANCE_NAO_SEI_TREINO, gerar_dados_decisor
from akinator.motor import COLUNAS_ESTADO, MotorAkinator
from akinator.simulador import avaliar

NIVEIS_RUIDO = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]
LIMIARES = [0.60, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95]


def _sem_lista(resultado: dict) -> dict:
    """Remove a lista de perguntas por partida (grande demais para o resumo)."""
    return {k: v for k, v in resultado.items() if k != "perguntas_por_partida"}


def comparar_ruido(motor: MotorAkinator, repeticoes: int) -> dict:
    """Acurácia e nº de perguntas de cada estratégia para vários níveis de erro."""
    arvore = treinar_arvore(motor.base)
    tabela = {"niveis": NIVEIS_RUIDO, "motor": [], "aleatorio": [], "arvore": []}
    for ruido in NIVEIS_RUIDO:
        rng = np.random.default_rng(config.SEMENTE)
        tabela["motor"].append(_sem_lista(avaliar(motor, rng, repeticoes, taxa_erro=ruido)))
        tabela["aleatorio"].append(_sem_lista(
            avaliar(motor, rng, repeticoes, taxa_erro=ruido, perguntas_aleatorias=True)))
        tabela["arvore"].append(_sem_lista(
            avaliar_arvore(arvore, motor.base, rng, repeticoes, taxa_erro=ruido)))
    return tabela


def jogador_realista(motor: MotorAkinator, repeticoes: int) -> dict:
    """Cenário principal: erros por tipo de pergunta + 5% de "Não sei"."""
    arvore = treinar_arvore(motor.base)
    rng = np.random.default_rng(config.SEMENTE)
    kwargs = {"repeticoes": repeticoes, "chance_nao_sei": CHANCE_NAO_SEI_TREINO}
    return {
        "motor_1_chute": avaliar(motor, rng, max_chutes=1, **kwargs),
        "motor_3_chutes": avaliar(motor, rng, max_chutes=config.MAX_CHUTES, **kwargs),
        "aleatorio_1_chute": avaliar(motor, rng, max_chutes=1, perguntas_aleatorias=True, **kwargs),
        "arvore": avaliar_arvore(arvore, motor.base, rng, **kwargs),
        "arvore_sem_erros": {
            "media_perguntas": float(profundidade_por_campeao(arvore, motor.base).mean()),
            "max_perguntas": int(profundidade_por_campeao(arvore, motor.base).max()),
        },
    }


def curva_limiar(motor: MotorAkinator, repeticoes: int) -> dict:
    """Troca entre certeza e rapidez: para cada limiar, quantas perguntas e quanto acerto?

    Compara duas regras de chute:
      - "logistica": confiança vinda da regressão logística (DecisorChute);
      - "prob_max":  confiança = probabilidade do favorito (sem modelo extra).
    """
    resultado = {"limiares": LIMIARES}
    for nome, decisor in [("logistica", motor.decisor), ("prob_max", None)]:
        pontos = []
        for limiar in LIMIARES:
            teste = MotorAkinator(motor.base, decisor=decisor, limiar_chute=limiar)
            r = avaliar(teste, np.random.default_rng(config.SEMENTE), repeticoes,
                        chance_nao_sei=CHANCE_NAO_SEI_TREINO)
            pontos.append({"acuracia": r["acuracia"], "media_perguntas": r["media_perguntas"]})
        resultado[nome] = pontos
    return resultado


def calibracao(motor: MotorAkinator, repeticoes: int, n_faixas: int = 10) -> dict:
    """Quando o modelo diz "80% de chance", ele acerta 80% das vezes?

    Usa partidas NOVAS (outra semente), que nenhum modelo viu no treino.
    Agrupa as previsões em faixas (0-10%, 10-20%, ...) e compara a confiança
    média de cada faixa com a taxa de acerto real.
    """
    dados = gerar_dados_decisor(motor, repeticoes, np.random.default_rng(config.SEMENTE + 1))
    estados = dados[COLUNAS_ESTADO].to_numpy()
    real = dados["acertaria"].to_numpy()
    previsoes = {
        "prob_max": dados["prob_max"].to_numpy(),
        "logistica": np.array([motor.decisor.probabilidade_acerto(e) for e in estados]),
    }
    faixas = np.linspace(0, 1, n_faixas + 1)
    saida = {}
    for nome, prev in previsoes.items():
        grupo = np.clip(np.digitize(prev, faixas) - 1, 0, n_faixas - 1)
        linhas = []
        for g in range(n_faixas):
            mascara = grupo == g
            if mascara.sum() >= 20:  # ignora faixas com poucas amostras
                linhas.append({"confianca_media": float(prev[mascara].mean()),
                               "acerto_real": float(real[mascara].mean()),
                               "amostras": int(mascara.sum())})
        # Erro de calibração esperado (ECE): distância média entre confiança e acerto.
        ece = sum(l["amostras"] * abs(l["confianca_media"] - l["acerto_real"]) for l in linhas) / len(real)
        saida[nome] = {"faixas": linhas, "ece": float(ece)}
    return saida


def rodar_avaliacao(motor: MotorAkinator, repeticoes: int = 3) -> dict:
    resultados = {
        "n_campeoes": motor.base.n_campeoes,
        "n_perguntas_catalogo": motor.base.n_perguntas,
        "minimo_teorico_bits": float(np.log2(motor.base.n_campeoes)),
        "ruido": comparar_ruido(motor, repeticoes),
        "realista": jogador_realista(motor, repeticoes),
        "limiar": curva_limiar(motor, repeticoes),
        "calibracao": calibracao(motor, repeticoes),
    }
    config.PASTA_RELATORIOS.mkdir(exist_ok=True)
    config.ARQUIVO_AVALIACAO.write_text(
        json.dumps(resultados, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return resultados
