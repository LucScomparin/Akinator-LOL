"""
Comandos de "bastidores" do projeto: treinar, avaliar e gerar gráficos.

Ficam separados da interface de jogo (cli.py) porque são usados por quem
desenvolve o projeto, não por quem joga.
"""

from __future__ import annotations

import json
import time

from rich.console import Console
from rich.table import Table

from akinator import config
from akinator.dados import carregar_campeoes
from akinator.modelos import carregar_modelos, treinar_tudo
from akinator.motor import MotorAkinator
from akinator.perguntas import construir_base

console = Console()


def _motor_base() -> tuple[MotorAkinator, object]:
    df = carregar_campeoes()
    return MotorAkinator(construir_base(df)), df


def treinar() -> dict:
    motor, _ = _motor_base()
    inicio = time.perf_counter()
    with console.status("Simulando partidas e treinando as regressões..."):
        metricas = treinar_tudo(motor)
    console.print(f"[green]Modelos treinados em {time.perf_counter() - inicio:.1f}s[/] "
                  f"-> {config.PASTA_MODELOS}")

    d = metricas["decisor_chute"]
    tabela = Table(title="Regressão logística: já posso chutar? (dados de teste)")
    tabela.add_column("Métrica")
    tabela.add_column("Valor", justify="right")
    for nome, chave in [("Acurácia", "acuracia"), ("Precisão", "precisao"),
                        ("Revocação (recall)", "revocacao"), ("F1", "f1"), ("ROC AUC", "roc_auc")]:
        tabela.add_row(nome, f"{d[chave]:.3f}")
    console.print(tabela)

    p = metricas["estimador_progresso"]
    tabela = Table(title="Regressão linear: quantas perguntas faltam? (dados de teste)")
    for coluna in ["Modelo", "MAE", "RMSE", "R²"]:
        tabela.add_column(coluna, justify="right" if coluna != "Modelo" else "left")
    for nome, chave in [("Sempre a média (linha de base)", "linha_de_base_media"),
                        ("Linear simples (entropia)", "simples_entropia"),
                        ("Linear múltipla (usada no jogo)", "multipla"),
                        ("Não linear (só referência)", "referencia_nao_linear")]:
        m = p[chave]
        tabela.add_row(nome, f"{m['mae']:.2f}", f"{m['rmse']:.2f}", f"{m['r2']:.3f}")
    console.print(tabela)
    return metricas


def avaliar(repeticoes: int = 3) -> dict:
    from akinator.avaliacao import rodar_avaliacao

    motor, _ = _motor_base()
    motor.decisor, motor.estimador_progresso = carregar_modelos()
    if motor.decisor is None:
        treinar()
        motor.decisor, motor.estimador_progresso = carregar_modelos()

    inicio = time.perf_counter()
    with console.status(f"Rodando experimentos ({repeticoes} partidas por campeão em cada cenário)..."):
        resultados = rodar_avaliacao(motor, repeticoes)
    console.print(f"[green]Avaliação concluída em {time.perf_counter() - inicio:.1f}s[/] "
                  f"-> {config.ARQUIVO_AVALIACAO}")

    r = resultados["realista"]
    tabela = Table(title="Jogador simulado realista")
    for coluna in ["Estratégia", "Acurácia", "Média de perguntas", "Mediana", "Máximo"]:
        tabela.add_column(coluna, justify="right" if coluna != "Estratégia" else "left")
    for nome, chave in [("Motor bayesiano (1 palpite)", "motor_1_chute"),
                        (f"Motor bayesiano (até {config.MAX_CHUTES} palpites)", "motor_3_chutes"),
                        ("Motor com perguntas aleatórias", "aleatorio_1_chute"),
                        ("Árvore de decisão", "arvore")]:
        m = r[chave]
        tabela.add_row(nome, f"{m['acuracia']:.1%}", f"{m['media_perguntas']:.2f}",
                       f"{m['mediana_perguntas']:.0f}", str(m["max_perguntas"]))
    console.print(tabela)
    sem_erro = r["arvore_sem_erros"]
    console.print(f"Árvore com respostas perfeitas: {sem_erro['media_perguntas']:.2f} perguntas em média. "
                  f"Mínimo teórico: log2({resultados['n_campeoes']}) = "
                  f"{resultados['minimo_teorico_bits']:.2f}.")
    return resultados


def graficos() -> None:
    from akinator.graficos import gerar_todos

    motor, df = _motor_base()
    motor.decisor, motor.estimador_progresso = carregar_modelos()
    if motor.decisor is None or not config.ARQUIVO_AVALIACAO.exists():
        console.print("[yellow]Faltam modelos ou avaliação; rodando 'tudo' primeiro.[/]")
        return executar("tudo")
    avaliacao = json.loads(config.ARQUIVO_AVALIACAO.read_text(encoding="utf-8"))
    metricas = json.loads(config.ARQUIVO_METRICAS.read_text(encoding="utf-8"))
    with console.status("Gerando gráficos..."):
        caminhos = gerar_todos(motor, df, avaliacao, metricas)
    for caminho in caminhos:
        console.print(f"  [green]✓[/] {caminho.relative_to(config.RAIZ)}")


def executar(comando: str, repeticoes: int = 3) -> None:
    if comando == "treinar":
        treinar()
    elif comando == "avaliar":
        avaliar(repeticoes)
    elif comando == "graficos":
        graficos()
    elif comando == "tudo":
        treinar()
        avaliar(repeticoes)
        graficos()
    else:
        raise ValueError(f"Comando desconhecido: {comando}")
