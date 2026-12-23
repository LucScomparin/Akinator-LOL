"""
Etapa 7: GRÁFICOS.

Cada função gera uma figura PNG em relatorios/graficos/ e responde a UMA
pergunta. Regras de estilo usadas em todas (para ficarem consistentes):

- no máximo 3 cores de série por gráfico, sempre na mesma ordem;
- grade clara e discreta, sem bordas superior/direita;
- rótulos diretos só onde ajudam (fim da linha, valor de destaque);
- nada de dois eixos Y no mesmo gráfico: duas medidas = dois painéis.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # gera imagens sem abrir janelas (funciona em qualquer máquina)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from akinator import config  # noqa: E402
from akinator.arvore import treinar_arvore  # noqa: E402
from akinator.modelos import gerar_dados_decisor, gerar_dados_progresso  # noqa: E402
from akinator.motor import COLUNAS_ESTADO, MotorAkinator, entropia  # noqa: E402
from akinator.simulador import JogadorSimulado  # noqa: E402

# Paleta (validada para daltonismo nas 3 primeiras posições) e tintas neutras.
AZUL, LARANJA, VERDE_AGUA = "#257de0", "#f47230", "#00b894"
VERMELHO = "#ec4647"
TINTA, TINTA_2, GRADE, EIXO = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
AZUIS = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # rampa sequencial

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10,
    "axes.edgecolor": EIXO,
    "axes.linewidth": 0.8,
    "axes.labelcolor": TINTA_2,
    "axes.titlecolor": TINTA,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 10,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRADE,
    "grid.linewidth": 0.8,
    "xtick.color": TINTA_2,
    "ytick.color": TINTA_2,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 2,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def _salvar(fig: plt.Figure, nome: str) -> Path:
    config.PASTA_GRAFICOS.mkdir(parents=True, exist_ok=True)
    caminho = config.PASTA_GRAFICOS / nome
    fig.savefig(caminho)
    plt.close(fig)
    return caminho


def _subtitulo(fig: plt.Figure, titulo: str, subtitulo: str) -> None:
    fig.text(0.0, 1.06, titulo, fontsize=14, fontweight="bold", color=TINTA,
             transform=fig.transFigure, ha="left")
    fig.text(0.0, 1.015, subtitulo, fontsize=10, color=TINTA_2,
             transform=fig.transFigure, ha="left")


def rotulo_curto(texto: str) -> str:
    """'Seu campeão ataca à distância (não é corpo a corpo)?' -> 'Ataca à distância?'"""
    # Remove explicações longas entre parênteses, mas mantém as curtas, como "(AP)".
    curto = re.sub(r"\s*\([^)]{19,}\)", "", texto)
    for inicio, troca in [("O dano principal do seu campeão", "Dano principal"),
                          ("O dano do seu campeão", "Dano"),
                          ("O nome do seu campeão", "Nome"),
                          ("Seu campeão", "")]:
        if curto.startswith(inicio):
            curto = (troca + curto[len(inicio):]).strip()
            break
    return curto[0].upper() + curto[1:]


# --------------------------------------------------------------------------
# 1. Exploração dos dados (EDA)
# --------------------------------------------------------------------------
def visao_geral_dados(df: pd.DataFrame) -> Path:
    fig, eixos = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1, 1.2, 1.5]})

    classes = df["classe_primaria"].value_counts().sort_values()
    eixos[0].barh(classes.index, classes.values, color=AZUL, height=0.6)
    eixos[0].set_title("Campeões por classe principal")
    eixos[0].grid(axis="y", visible=False)

    regioes = df["regiao"].value_counts().sort_values()
    eixos[1].barh(regioes.index, regioes.values, color=AZUL, height=0.6)
    eixos[1].set_title("Campeões por região")
    eixos[1].grid(axis="y", visible=False)

    anos = df["ano_lancamento"].value_counts().sort_index()
    eixos[2].bar(anos.index, anos.values, color=AZUL, width=0.7)
    eixos[2].set_title("Lançamentos por ano")
    eixos[2].grid(axis="x", visible=False)
    eixos[2].set_xticks(anos.index[::2])
    eixos[2].annotate(f"{anos.iloc[0]} campeões\nno lançamento do jogo",
                      (anos.index[0], anos.iloc[0]), xytext=(12, -6),
                      textcoords="offset points", fontsize=9, color=TINTA_2, va="top")

    for eixo in eixos:
        eixo.set_xlabel("")
    _subtitulo(fig, f"Os dados: {len(df)} campeões de League of Legends",
               "Distribuições usadas para entender a base antes de modelar (análise exploratória)")
    fig.tight_layout()
    return _salvar(fig, "01_visao_geral_dados.png")


# --------------------------------------------------------------------------
# 2. Ganho de informação da primeira pergunta
# --------------------------------------------------------------------------
def ganho_primeira_pergunta(motor: MotorAkinator, top: int = 15) -> Path:
    partida = motor.nova_partida()
    ganhos = partida.ganhos()
    ordem = np.argsort(ganhos)[::-1][:top][::-1]
    rotulos = [rotulo_curto(motor.perguntas[i].texto) for i in ordem]

    fig, eixo = plt.subplots(figsize=(10, 6))
    eixo.barh(rotulos, ganhos[ordem], color=AZUL, height=0.6)
    eixo.axvline(1.0, color=TINTA_2, linewidth=1)
    eixo.text(0.99, -0.9, "máximo possível\npara sim/não (1 bit)", ha="right", va="bottom",
              fontsize=8.5, color=TINTA_2)
    eixo.annotate(f"{ganhos[ordem[-1]]:.2f} bits", (ganhos[ordem[-1]], top - 1),
                  xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=TINTA)
    eixo.set_xlim(0, 1.05)
    eixo.set_xlabel("Ganho de informação esperado (bits)")
    eixo.grid(axis="y", visible=False)
    _subtitulo(fig, "Qual deve ser a primeira pergunta?",
               f"As {top} perguntas que mais reduzem a incerteza no início do jogo "
               f"(entropia inicial = {entropia(partida.probabilidades):.2f} bits)")
    fig.tight_layout()
    return _salvar(fig, "02_ganho_primeira_pergunta.png")


# --------------------------------------------------------------------------
# 3. Uma partida passo a passo
# --------------------------------------------------------------------------
def partida_exemplo(motor: MotorAkinator, nome: str = "Jinx", semente: int = 3) -> tuple[Path, dict]:
    base = motor.base
    alvo = base.indice_do_campeao(nome)
    jogador = JogadorSimulado(base, alvo, np.random.default_rng(semente))
    partida = motor.nova_partida()
    historico_probs = [partida.probabilidades.copy()]
    passos = []
    while not partida.deve_chutar():
        pergunta = partida.proxima_pergunta()
        if pergunta is None:
            break
        ganho = float(partida.ganhos()[pergunta])
        resposta = jogador.responder(pergunta)
        partida.responder(pergunta, resposta)
        historico_probs.append(partida.probabilidades.copy())
        passos.append({"pergunta": motor.perguntas[pergunta].texto, "resposta": resposta,
                       "ganho_esperado_bits": round(ganho, 3),
                       "prob_alvo": round(float(partida.probabilidades[alvo]), 4),
                       "entropia_bits": round(float(entropia(partida.probabilidades)), 3),
                       "favorito": base.nomes[partida.palpite()]})
    probs = np.array(historico_probs)                 # (passos+1, n_campeoes)
    x = np.arange(len(probs))

    # Os dois rivais que mais "ameaçaram" o campeão certo durante a partida.
    pico = probs.max(axis=0)
    pico[alvo] = -1
    rivais = np.argsort(pico)[::-1][:2]

    fig, (eixo_a, eixo_b) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                         gridspec_kw={"height_ratios": [1.6, 1]})
    # O campeão certo é desenhado por último (zorder maior) para ficar visível
    # nos trechos em que as três linhas empatam.
    for indice, cor, camada in zip([alvo, *rivais], [AZUL, LARANJA, VERDE_AGUA], [4, 3, 2]):
        eixo_a.plot(x, probs[:, indice], color=cor, marker="o", markersize=4,
                    label=base.nomes[indice] + (" (campeão certo)" if indice == alvo else " (rival)"),
                    zorder=camada)
    eixo_a.annotate(f"{base.nomes[alvo]}: {probs[-1, alvo]:.0%}", (x[-1], probs[-1, alvo]),
                    xytext=(-8, 8), textcoords="offset points", ha="right", fontsize=9, color=TINTA)
    # Enquanto as respostas não diferenciam os candidatos, as linhas ficam sobrepostas.
    empate = int(np.argmax(np.abs(probs[:, rivais[0]] - probs[:, alvo]) > 0.01))
    if empate >= 2:
        meio = empate // 2
        eixo_a.annotate("linhas sobrepostas:\nos três estavam empatados", (meio, probs[meio, alvo]),
                        xytext=(0, 40), textcoords="offset points", ha="center", fontsize=9,
                        color=TINTA_2, arrowprops=dict(arrowstyle="-", color=EIXO, linewidth=1))
    eixo_a.set_ylabel("Probabilidade")
    eixo_a.set_ylim(-0.03, 1.03)
    eixo_a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    eixo_a.set_title("Probabilidade do campeão certo e dos principais rivais")
    eixo_a.legend(loc="upper left")

    h = [entropia(p) for p in probs]
    eixo_b.plot(x, h, color=AZUL, marker="o", markersize=4)
    eixo_b.set_ylabel("Entropia (bits)")
    eixo_b.set_xlabel("Perguntas respondidas")
    eixo_b.set_title("Incerteza total (entropia) a cada resposta")
    eixo_b.set_xticks(x)
    eixo_b.annotate(f"{h[0]:.2f} bits = {base.n_campeoes} opções igualmente prováveis", (0, h[0]),
                    xytext=(10, 2), textcoords="offset points", fontsize=9, color=TINTA_2, va="bottom")
    eixo_b.set_ylim(0, h[0] * 1.2)

    _subtitulo(fig, f"Uma partida simulada: o jogador pensou em {nome}",
               f"O motor chutou após {partida.n_perguntas} perguntas com "
               f"{partida.confianca():.0%} de confiança (palpite: {base.nomes[partida.palpite()]})")
    fig.tight_layout()
    caminho = _salvar(fig, "03_partida_exemplo.png")
    return caminho, {"campeao": nome, "palpite": base.nomes[partida.palpite()],
                     "confianca": partida.confianca(), "passos": passos}


# --------------------------------------------------------------------------
# 4. Robustez a respostas erradas
# --------------------------------------------------------------------------
SERIES_ESTRATEGIA = [
    ("motor", "Motor bayesiano", AZUL),
    ("arvore", "Árvore de decisão", LARANJA),
    ("aleatorio", "Motor c/ perguntas aleatórias", VERDE_AGUA),
]


def comparacao_ruido(avaliacao: dict) -> Path:
    ruido = avaliacao["ruido"]
    x = np.array(ruido["niveis"]) * 100
    fig, (eixo_a, eixo_b) = plt.subplots(1, 2, figsize=(13, 4.8))
    for chave, rotulo, cor in SERIES_ESTRATEGIA:
        acuracia = [r["acuracia"] for r in ruido[chave]]
        perguntas = [r["media_perguntas"] for r in ruido[chave]]
        eixo_a.plot(x, acuracia, color=cor, marker="o", markersize=4, label=rotulo)
        eixo_b.plot(x, perguntas, color=cor, marker="o", markersize=4, label=rotulo)
        if chave == "motor":  # rótulo só na série de destaque (as outras terminam juntas)
            eixo_a.annotate(f"{acuracia[-1]:.0%}", (x[-1], acuracia[-1]), xytext=(7, 0),
                            textcoords="offset points", va="center", fontsize=9, color=TINTA)
        eixo_b.annotate(f"{perguntas[-1]:.1f}", (x[-1], perguntas[-1]), xytext=(7, 0),
                        textcoords="offset points", va="center", fontsize=9, color=TINTA)
    eixo_a.set_title("Acurácia (acertou no 1º palpite)")
    eixo_a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    eixo_a.set_ylim(0, 1.05)
    eixo_b.set_title("Média de perguntas até o palpite")
    eixo_b.set_ylim(0, None)
    for eixo in (eixo_a, eixo_b):
        eixo.set_xlabel("Chance de o jogador errar cada resposta (%)")
        eixo.set_xticks(x)
        eixo.set_xlim(-1, x[-1] + 3.5)
    eixo_a.legend(loc="lower left")
    _subtitulo(fig, "E se o jogador errar algumas respostas?",
               "A árvore desaba com qualquer erro; o motor bayesiano continua acertando "
               "(e escolher bem a pergunta economiza muitas perguntas)")
    fig.tight_layout()
    return _salvar(fig, "04_comparacao_ruido.png")


def distribuicao_perguntas(avaliacao: dict) -> Path:
    realista = avaliacao["realista"]
    series = [("motor_1_chute", "Motor bayesiano", AZUL), ("arvore", "Árvore de decisão", LARANJA)]
    maximo = max(max(realista[c]["perguntas_por_partida"]) for c, _, _ in series)
    valores = np.arange(1, maximo + 1)
    fig, eixo = plt.subplots(figsize=(11, 4.6))
    largura = 0.4
    for deslocamento, (chave, rotulo, cor) in zip([-0.21, 0.21], series):
        dados = np.array(realista[chave]["perguntas_por_partida"])
        freq = np.array([(dados == v).mean() for v in valores])
        media = realista[chave]["media_perguntas"]
        acuracia = realista[chave]["acuracia"]
        eixo.bar(valores + deslocamento, freq, width=largura, color=cor,
                 label=f"{rotulo}: média {media:.1f} perguntas, acerto {acuracia:.0%}")
    eixo.set_xticks(valores)
    eixo.set_xlabel("Perguntas feitas na partida")
    eixo.set_ylabel("Partidas")
    eixo.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    eixo.grid(axis="x", visible=False)
    eixo.legend(loc="upper right")
    minimo = avaliacao["minimo_teorico_bits"]
    eixo.axvline(minimo, color=TINTA_2, linewidth=1)
    eixo.text(minimo - 0.25, eixo.get_ylim()[1] * 0.96,
              f"mínimo teórico\nlog2({avaliacao['n_campeoes']}) ≈ {minimo:.1f}",
              fontsize=8.5, color=TINTA_2, va="top", ha="right")
    _subtitulo(fig, "Quantas perguntas cada partida precisou?",
               "Jogador simulado realista: erra mais nas perguntas subjetivas e diz \"Não sei\" em 5% delas")
    fig.tight_layout()
    return _salvar(fig, "05_distribuicao_perguntas.png")


# --------------------------------------------------------------------------
# 5. Quando chutar: limiar e calibração
# --------------------------------------------------------------------------
def curva_limiar(avaliacao: dict) -> Path:
    dados = avaliacao["limiar"]
    fig, eixo = plt.subplots(figsize=(9, 5.2))
    series = [("logistica", "Regressão logística (DecisorChute)", AZUL),
              ("prob_max", "Probabilidade do favorito (sem modelo)", LARANJA)]
    for chave, rotulo, cor in series:
        x = [p["media_perguntas"] for p in dados[chave]]
        y = [p["acuracia"] for p in dados[chave]]
        eixo.plot(x, y, color=cor, marker="o", markersize=4, label=rotulo)
        if chave == "logistica":
            for limiar, xi, yi in zip(dados["limiares"], x, y):
                eixo.annotate(f"{limiar:.2f}", (xi, yi), xytext=(-4, 8), textcoords="offset points",
                              fontsize=8, color=TINTA_2, ha="right")
            usado = dados["limiares"].index(config.LIMIAR_CHUTE)
            eixo.scatter([x[usado]], [y[usado]], s=140, facecolors="none", edgecolors=TINTA,
                         linewidths=1.2, zorder=5)
            eixo.annotate("limiar usado no jogo", (x[usado], y[usado]), xytext=(12, -16),
                          textcoords="offset points", fontsize=9, color=TINTA)
    eixo.set_xlabel("Média de perguntas por partida (menos é melhor)")
    eixo.set_ylabel("Acurácia no 1º palpite (mais é melhor)")
    eixo.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    eixo.legend(loc="lower right")
    _subtitulo(fig, "Certeza × rapidez: quando vale a pena chutar?",
               "Cada ponto é um limiar de confiança. Ponto mais à esquerda e acima = melhor")
    fig.tight_layout()
    return _salvar(fig, "06_curva_limiar.png")


def calibracao(avaliacao: dict) -> Path:
    dados = avaliacao["calibracao"]
    fig, eixo = plt.subplots(figsize=(6.4, 6.0))
    eixo.plot([0, 1], [0, 1], color=EIXO, linewidth=1)
    eixo.text(0.62, 0.55, "calibração perfeita", rotation=45, color=TINTA_2, fontsize=9,
              rotation_mode="anchor", transform_rotates_text=True)
    series = [("logistica", "Regressão logística", AZUL),
              ("prob_max", "Probabilidade bayesiana bruta", LARANJA)]
    for chave, rotulo, cor in series:
        x = [f["confianca_media"] for f in dados[chave]["faixas"]]
        y = [f["acerto_real"] for f in dados[chave]["faixas"]]
        eixo.plot(x, y, color=cor, marker="o", markersize=4,
                  label=f"{rotulo} (erro médio {dados[chave]['ece']:.1%})")
    eixo.set_xlabel("Confiança prevista pelo modelo")
    eixo.set_ylabel("Taxa de acerto real")
    for formato in (eixo.xaxis, eixo.yaxis):
        formato.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    eixo.set_xlim(0, 1)
    eixo.set_ylim(0, 1)
    eixo.set_aspect("equal")
    eixo.legend(loc="upper left")
    _subtitulo(fig, "O modelo sabe o quanto sabe?",
               "Quando diz \"80% de certeza\", deveria acertar 80% das vezes")
    fig.tight_layout()
    return _salvar(fig, "07_calibracao.png")


# --------------------------------------------------------------------------
# 6. Regressão linear: quantas perguntas faltam?
# --------------------------------------------------------------------------
def regressao_linear(motor: MotorAkinator, metricas: dict) -> Path:
    # Partidas NOVAS (outra semente): o modelo nunca viu estes pontos.
    dados = gerar_dados_progresso(motor, 2, np.random.default_rng(config.SEMENTE + 2))
    simples = metricas["estimador_progresso"]["simples_entropia"]
    x, y = dados["entropia"].to_numpy(), dados["perguntas_restantes"].to_numpy()
    previsto_simples = simples["inclinacao"] * x + simples["intercepto"]
    previsto = np.array([motor.estimador_progresso.prever(e) for e in dados[COLUNAS_ESTADO].to_numpy()])
    r2 = 1 - ((y - previsto_simples) ** 2).sum() / ((y - y.mean()) ** 2).sum()

    fig, (eixo_a, eixo_b) = plt.subplots(1, 2, figsize=(13, 4.9), gridspec_kw={"width_ratios": [1.5, 1]})
    eixo_a.scatter(x, y, s=10, color=AZUL, alpha=0.08, linewidths=0, label="estado de uma partida")
    faixas = np.linspace(0, x.max(), 15)
    centro = (faixas[:-1] + faixas[1:]) / 2
    grupo = np.digitize(x, faixas) - 1
    medias = [y[grupo == g].mean() if (grupo == g).sum() > 10 else np.nan for g in range(len(centro))]
    eixo_a.plot(centro, medias, color=VERDE_AGUA, marker="o", markersize=4, linewidth=0,
                label="média real por faixa")
    linha_x = np.linspace(0, x.max(), 50)
    eixo_a.plot(linha_x, simples["inclinacao"] * linha_x + simples["intercepto"], color=LARANJA,
                label=f"reta: faltam = {simples['inclinacao']:.2f} × entropia "
                      f"{simples['intercepto']:+.2f}")
    eixo_a.set_xlabel("Entropia atual (bits de incerteza)")
    eixo_a.set_ylabel("Perguntas que ainda faltaram")
    eixo_a.set_title(f"Regressão linear simples (R² = {r2:.2f})")
    eixo_a.legend(loc="upper left")

    residuos = previsto - y
    eixo_b.hist(residuos, bins=np.arange(-15.5, 8.5, 1), color=AZUL, rwidth=0.85)
    eixo_b.axvline(0, color=TINTA_2, linewidth=1)
    eixo_b.set_xlabel("Erro da previsão (previsto − real), em perguntas")
    eixo_b.set_ylabel("Quantidade")
    eixo_b.set_title(f"Erros da regressão múltipla (erro médio {np.abs(residuos).mean():.1f})")
    eixo_b.grid(axis="x", visible=False)

    _subtitulo(fig, "Regressão linear: quantas perguntas ainda faltam?",
               "Mais incerteza = mais perguntas pela frente. O modelo vira a barra de progresso do jogo")
    fig.tight_layout()
    return _salvar(fig, "08_regressao_linear.png")


# --------------------------------------------------------------------------
# 7. Regressão logística: já posso chutar?
# --------------------------------------------------------------------------
def regressao_logistica(motor: MotorAkinator, metricas: dict) -> Path:
    decisor = motor.decisor
    dados = gerar_dados_decisor(motor, 2, np.random.default_rng(config.SEMENTE + 3))
    estados = dados[COLUNAS_ESTADO].to_numpy()
    z = ((estados - decisor.media) / decisor.escala) @ decisor.pesos + decisor.intercepto
    real = dados["acertaria"].to_numpy()

    fig, eixos = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1.4, 0.9, 1]})

    # (a) A curva S: pontuação linear z -> probabilidade
    eixo = eixos[0]
    faixas = np.linspace(np.percentile(z, 1), np.percentile(z, 99), 18)
    grupo = np.digitize(z, faixas) - 1
    centro = (faixas[:-1] + faixas[1:]) / 2
    taxa = [real[grupo == g].mean() if (grupo == g).sum() > 15 else np.nan for g in range(len(centro))]
    curva_z = np.linspace(faixas[0], faixas[-1], 200)
    eixo.plot(curva_z, 1 / (1 + np.exp(-curva_z)), color=LARANJA, label="sigmoide: 1 / (1 + e^(−z))")
    eixo.plot(centro, taxa, color=AZUL, marker="o", markersize=5, linewidth=0,
              label="taxa de acerto real")
    eixo.axhline(config.LIMIAR_CHUTE, color=EIXO, linewidth=1)
    eixo.text(faixas[0], config.LIMIAR_CHUTE + 0.015, f"limiar de chute ({config.LIMIAR_CHUTE:.0%})",
              fontsize=8.5, color=TINTA_2, ha="left", va="bottom")
    eixo.set_xlabel("z = pontuação linear do estado (w·x + b)")
    eixo.set_ylabel("P(palpite certo)")
    eixo.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    eixo.set_title("A curva S da regressão logística")
    eixo.legend(loc="lower right")

    # (b) Matriz de confusão (dados de teste do treino)
    eixo = eixos[1]
    m = np.array(metricas["decisor_chute"]["matriz_confusao"])
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("azuis", AZUIS)
    eixo.imshow(m, cmap=cmap)
    rotulos = [["Verdadeiro\nnegativo", "Falso\npositivo"], ["Falso\nnegativo", "Verdadeiro\npositivo"]]
    for i in range(2):
        for j in range(2):
            cor = "white" if m[i, j] > m.max() * 0.45 else TINTA
            eixo.text(j, i, f"{m[i, j]}\n{rotulos[i][j]}", ha="center", va="center", color=cor, fontsize=9)
    eixo.set_xticks([0, 1], ["Esperar", "Chutar"])
    eixo.set_yticks([0, 1], ["Erraria", "Acertaria"])
    eixo.set_xlabel("Decisão do modelo")
    eixo.set_ylabel("O que aconteceria")
    eixo.grid(False)
    for lado in eixo.spines.values():
        lado.set_visible(False)
    d = metricas["decisor_chute"]
    eixo.set_title(f"Matriz de confusão (precisão {d['precisao']:.1%})")

    # (c) Pesos aprendidos (variáveis padronizadas)
    eixo = eixos[2]
    pesos = metricas["decisor_chute"]["coeficientes"]
    nomes = list(pesos)[::-1]
    valores = [pesos[n] for n in nomes]
    eixo.barh(nomes, valores, color=[AZUL if v > 0 else VERMELHO for v in valores], height=0.55)
    eixo.axvline(0, color=TINTA_2, linewidth=1)
    for i, v in enumerate(valores):
        eixo.annotate(f"{v:+.2f}", (v, i), xytext=(6 if v > 0 else -6, 0), textcoords="offset points",
                      ha="left" if v > 0 else "right", va="center", fontsize=9, color=TINTA)
    eixo.set_xlim(min(valores) - 0.6, max(valores) + 0.6)
    eixo.set_title("Pesos aprendidos (+ aumenta a chance de acerto)")
    eixo.grid(axis="y", visible=False)

    _subtitulo(fig, "Regressão logística: já posso chutar?",
               "Classificação binária treinada com partidas simuladas (treino e teste separados por partida)")
    fig.tight_layout()
    return _salvar(fig, "09_regressao_logistica.png")


# --------------------------------------------------------------------------
# 8. Árvore de decisão (linha de base)
# --------------------------------------------------------------------------
def arvore_decisao(motor: MotorAkinator, profundidade: int = 3) -> Path:
    arvore = treinar_arvore(motor.base)
    t = arvore.tree_
    posicoes: dict[int, tuple[float, int]] = {}
    contador = [0]

    def posicionar(no: int, nivel: int) -> None:
        """Posição x pela ordem das folhas (percurso em ordem); y pelo nível."""
        folha = t.children_left[no] == -1 or nivel == profundidade
        if folha:
            posicoes[no] = (contador[0], nivel)
            contador[0] += 1
            return
        posicionar(t.children_left[no], nivel + 1)
        posicionar(t.children_right[no], nivel + 1)
        posicoes[no] = ((posicoes[t.children_left[no]][0] + posicoes[t.children_right[no]][0]) / 2, nivel)

    posicionar(0, 0)
    fig, eixo = plt.subplots(figsize=(15, 6.5))
    eixo.axis("off")
    for no, (x, nivel) in posicoes.items():
        y = -nivel
        n = int(t.n_node_samples[no])
        expandido = t.children_left[no] != -1 and nivel < profundidade
        if expandido:
            texto = rotulo_curto(motor.perguntas[int(t.feature[no])].texto)
            texto = "\n".join(_quebrar(texto, 22)) + f"\n{n} campeões"
            caixa = dict(boxstyle="round,pad=0.5", facecolor="#eef5fd", edgecolor=AZUL, linewidth=1)
            for filho, rotulo in [(t.children_left[no], "não"), (t.children_right[no], "sim")]:
                fx, fn = posicoes[filho]
                eixo.plot([x, fx], [y - 0.12, -fn + 0.12], color=EIXO, linewidth=1, zorder=1)
                eixo.text((x + fx) / 2, (y - fn) / 2 * 1 - 0.02, rotulo, fontsize=8.5,
                          color=TINTA_2, ha="center", va="center",
                          bbox=dict(facecolor="white", edgecolor="none", pad=1))
        else:
            folha_real = t.children_left[no] == -1
            nome = motor.base.nomes[int(np.argmax(t.value[no]))]
            texto = nome if folha_real else f"{n} campeões\n(continua…)"
            caixa = dict(boxstyle="round,pad=0.45", facecolor="#f4f4f4", edgecolor=EIXO, linewidth=0.8)
        eixo.text(x, y, texto, ha="center", va="center", fontsize=8.5, color=TINTA, bbox=caixa, zorder=3)
    eixo.set_xlim(-0.7, contador[0] - 0.3)
    eixo.set_ylim(-profundidade - 0.4, 0.4)
    fig.subplots_adjust(left=0.0, right=1.0, top=0.97, bottom=0.0)
    _subtitulo(fig, "Árvore de decisão (scikit-learn, criterion=\"entropy\"): os 3 primeiros níveis",
               f"A árvore completa tem profundidade {arvore.get_depth()} e {arvore.get_n_leaves()} folhas "
               "(uma por campeão)")
    return _salvar(fig, "10_arvore_decisao.png")


def _quebrar(texto: str, largura: int) -> list[str]:
    linhas, atual = [], ""
    for palavra in texto.split():
        if len(atual) + len(palavra) + 1 > largura and atual:
            linhas.append(atual)
            atual = palavra
        else:
            atual = f"{atual} {palavra}".strip()
    return [*linhas, atual]


# --------------------------------------------------------------------------
def gerar_todos(motor: MotorAkinator, df: pd.DataFrame, avaliacao: dict, metricas: dict) -> list[Path]:
    caminhos = [
        visao_geral_dados(df),
        ganho_primeira_pergunta(motor),
    ]
    caminho, exemplo = partida_exemplo(motor)
    caminhos.append(caminho)
    (config.PASTA_RELATORIOS / "partida_exemplo.json").write_text(
        json.dumps(exemplo, indent=2, ensure_ascii=False), encoding="utf-8")
    caminhos += [
        comparacao_ruido(avaliacao),
        distribuicao_perguntas(avaliacao),
        curva_limiar(avaliacao),
        calibracao(avaliacao),
        regressao_linear(motor, metricas),
        regressao_logistica(motor, metricas),
        arvore_decisao(motor),
    ]
    return caminhos
