"""
Ponto de entrada do projeto.

Uso:
    python main.py                 # joga (mesmo que "python main.py jogar")
    python main.py jogar --explicar  # joga mostrando o raciocínio do modelo
    python main.py treinar         # treina as regressões com partidas simuladas
    python main.py avaliar         # roda os experimentos de comparação
    python main.py graficos        # gera os gráficos em relatorios/graficos/
    python main.py tudo            # treinar + avaliar + graficos
    python main.py info            # resumo da base de conhecimento
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> None:
    # Garante acentos corretos no terminal do Windows.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="Akinator de League of Legends com Machine Learning.",
    )
    sub = parser.add_subparsers(dest="comando")

    jogar = sub.add_parser("jogar", help="joga uma partida no terminal (padrão)")
    jogar.add_argument("--explicar", action="store_true",
                       help="mostra probabilidades e ganho de informação a cada pergunta")
    sub.add_parser("treinar", help="treina a regressão logística e a regressão linear")
    avaliar = sub.add_parser("avaliar", help="compara estratégias com jogadores simulados")
    avaliar.add_argument("--repeticoes", type=int, default=3,
                         help="partidas simuladas por campeão em cada experimento")
    sub.add_parser("graficos", help="gera os gráficos em relatorios/graficos/")
    sub.add_parser("tudo", help="treinar + avaliar + graficos")
    sub.add_parser("info", help="resumo da base de conhecimento")

    args = parser.parse_args(argv)
    comando = args.comando or "jogar"

    # Importações aqui dentro: cada comando carrega só o que precisa.
    if comando == "jogar":
        from akinator.cli import jogar as jogar_cli
        try:
            jogar_cli(explicar=getattr(args, "explicar", False))
        except (KeyboardInterrupt, EOFError):
            print("\nAté a próxima!")
    elif comando == "info":
        from akinator.cli import mostrar_info
        mostrar_info()
    else:
        from akinator.tarefas import executar
        executar(comando, repeticoes=getattr(args, "repeticoes", 3))


if __name__ == "__main__":
    main()
