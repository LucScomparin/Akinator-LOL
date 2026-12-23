"""
Interface de terminal (CLI) do Akinator.

Esta camada SÓ cuida de mostrar textos e ler o teclado. Toda a lógica fica em
motor.py. Essa separação é o que vai permitir trocar o terminal por um
front-end web no futuro sem reescrever o modelo: o front-end só precisa
chamar os mesmos métodos da classe Partida.
"""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table

from akinator import config
from akinator.dados import carregar_campeoes
from akinator.modelos import carregar_modelos, treinar_tudo
from akinator.motor import RESPOSTAS, MotorAkinator, Partida, entropia
from akinator.perguntas import DESCONHECIDO, construir_base

console = Console()

# Atalhos aceitos no teclado para cada resposta.
ATALHOS = {
    "s": "Sim", "sim": "Sim", "1": "Sim",
    "ps": "Provavelmente sim", "2": "Provavelmente sim",
    "?": "Não sei", "ns": "Não sei", "nao sei": "Não sei", "não sei": "Não sei", "3": "Não sei",
    "pn": "Provavelmente não", "4": "Provavelmente não",
    "n": "Não", "nao": "Não", "não": "Não", "5": "Não",
}
LEGENDA = ("[bold]s[/] Sim · [bold]ps[/] Provavelmente sim · [bold]?[/] Não sei · "
           "[bold]pn[/] Provavelmente não · [bold]n[/] Não · [bold]v[/] Voltar · [bold]q[/] Sair")


# --------------------------------------------------------------------------
# Montagem do motor
# --------------------------------------------------------------------------
def criar_motor(treinar_se_preciso: bool = True) -> MotorAkinator:
    """Carrega dados + modelos salvos. Se os modelos não existirem, treina."""
    motor = MotorAkinator(construir_base(carregar_campeoes()))
    decisor, progresso = carregar_modelos()
    if (decisor is None or progresso is None) and treinar_se_preciso:
        with console.status("Primeira execução: treinando os modelos (leva alguns segundos)..."):
            treinar_tudo(motor)
        return motor
    motor.decisor, motor.estimador_progresso = decisor, progresso
    return motor


# --------------------------------------------------------------------------
# Partida
# --------------------------------------------------------------------------
def jogar(explicar: bool = False) -> None:
    motor = criar_motor()
    console.print(Panel.fit(
        "[bold]Pense em um campeão de League of Legends.[/]\n"
        f"Eu vou tentar adivinhar com o mínimo de perguntas possível.\n"
        f"[dim]{motor.base.n_campeoes} campeões · {motor.base.n_perguntas} perguntas possíveis[/]",
        title="[bold yellow]AKINATOR LoL[/]", border_style="yellow"))
    console.print(LEGENDA + "\n")

    while True:
        resultado = _jogar_uma_partida(motor, explicar)
        if resultado == "sair":
            break
        if not _perguntar_sim_nao("Jogar de novo?"):
            break
    console.print("[dim]Até a próxima![/]")


def _jogar_uma_partida(motor: MotorAkinator, explicar: bool) -> str:
    partida = motor.nova_partida()
    chutes = 0
    while True:
        pergunta = None if partida.deve_chutar() else partida.proxima_pergunta()

        if pergunta is None:  # ---- hora do palpite
            chutes += 1
            if _oferecer_palpite(partida):
                console.print(Panel(
                    f"Acertei em [bold]{partida.n_perguntas}[/] perguntas"
                    f"{'' if chutes == 1 else f' e {chutes} palpites'}!",
                    border_style="green"))
                return "fim"
            if chutes >= config.MAX_CHUTES:
                _derrota(partida)
                return "fim"
            partida.rejeitar_palpite(partida.palpite())
            console.print("[yellow]Hmm... vou continuar perguntando.[/]\n")
            continue

        # ---- pergunta normal
        _mostrar_cabecalho(partida)
        if explicar:
            _explicar_pergunta(partida, pergunta)
        acao = _ler_resposta(motor.perguntas[pergunta].texto)
        if acao == "sair":
            return "sair"
        if acao == "voltar":
            partida.desfazer()
            continue
        partida.responder(pergunta, RESPOSTAS[acao])
        if explicar:
            _mostrar_ranking(partida)


def _mostrar_cabecalho(partida: Partida) -> None:
    numero = partida.n_perguntas + 1
    faltam = partida.perguntas_restantes()
    if faltam is None:
        console.print(f"[bold cyan]Pergunta {numero}[/]")
        return
    # Progresso = perguntas feitas / (feitas + estimativa da regressão linear)
    total = partida.n_perguntas + faltam
    barra = ProgressBar(total=max(total, 1), completed=partida.n_perguntas, width=20)
    tabela = Table.grid(padding=(0, 1))
    tabela.add_row(f"[bold cyan]Pergunta {numero}[/]", barra,
                   f"[dim]~{max(round(faltam), 1)} restante(s)[/]")
    console.print(tabela)


def _explicar_pergunta(partida: Partida, pergunta: int) -> None:
    ganho = partida.ganhos()[pergunta]
    console.print(f"[dim]  Incerteza atual: {entropia(partida.probabilidades):.2f} bits · "
                  f"esta pergunta elimina ~{ganho:.2f} bits em média · "
                  f"confiança no favorito: {partida.confianca():.0%}[/]")


def _mostrar_ranking(partida: Partida) -> None:
    tabela = Table(title="Mais prováveis agora", title_style="dim", show_edge=False, box=None)
    tabela.add_column("Campeão")
    tabela.add_column("Probabilidade", justify="right")
    tabela.add_column("")
    for indice, prob in partida.ranking(5):
        tabela.add_row(partida.motor.base.nomes[indice], f"{prob:.1%}",
                       "[cyan]" + "█" * int(round(prob * 20)) + "[/]")
    console.print(tabela)
    console.print()


def _ler_resposta(texto: str) -> str:
    while True:
        bruto = console.input(f"[bold]{texto}[/] ").strip().casefold()
        if bruto in {"q", "sair"}:
            return "sair"
        if bruto in {"v", "voltar"}:
            return "voltar"
        if bruto in ATALHOS:
            return ATALHOS[bruto]
        console.print(f"[red]Resposta não reconhecida.[/] {LEGENDA}")


def _perguntar_sim_nao(texto: str) -> bool:
    while True:
        bruto = console.input(f"[bold]{texto}[/] (s/n) ").strip().casefold()
        if bruto in {"s", "sim"}:
            return True
        if bruto in {"n", "nao", "não", "q"}:
            return False


def _oferecer_palpite(partida: Partida) -> bool:
    base = partida.motor.base
    indice = partida.palpite()
    console.print(Panel(
        f"Estou pensando em...\n\n[bold yellow]{base.nomes[indice]}[/], "
        f"{base.titulos[indice]}\n\n[dim]confiança: {partida.confianca():.0%}[/]",
        title="Palpite", border_style="yellow"))
    return _perguntar_sim_nao("Acertei?")


def _derrota(partida: Partida) -> None:
    """O jogador venceu. Pedimos o campeão certo e mostramos as respostas divergentes.

    Isso ajuda a descobrir se o problema foi uma resposta enganada ou um
    dado errado na planilha (útil para melhorar a base no futuro).
    """
    console.print(Panel("Você me venceu!", border_style="red"))
    base = partida.motor.base
    nome = console.input("Qual era o campeão? (Enter para pular) ").strip()
    if not nome:
        return
    try:
        indice = base.indice_do_campeao(nome)
    except KeyError:
        console.print("[dim]Não conheço esse campeão.[/]")
        return

    tabela = Table(title=f"Onde suas respostas divergiram da base sobre {base.nomes[indice]}")
    tabela.add_column("Pergunta")
    tabela.add_column("Você disse")
    tabela.add_column("Base diz")
    nome_resposta = {v: k for k, v in RESPOSTAS.items()}
    for pergunta, resposta in partida.historico:
        valor = base.matriz[indice, pergunta]
        if valor != DESCONHECIDO and resposta != 0.5 and abs(resposta - valor) > 0.5:
            tabela.add_row(base.perguntas[pergunta].texto, nome_resposta[resposta],
                           "Sim" if valor == 1 else "Não")
    if tabela.row_count:
        console.print(tabela)
    else:
        console.print("[dim]Nenhuma resposta contradiz a base; eu só precisava de mais perguntas.[/]")


# --------------------------------------------------------------------------
# Outros comandos
# --------------------------------------------------------------------------
def mostrar_info() -> None:
    base = construir_base(carregar_campeoes())
    tabela = Table(title="Base de conhecimento")
    tabela.add_column("Grupo de perguntas")
    tabela.add_column("Qtd.", justify="right")
    tabela.add_column("Tipo(s)")
    grupos: dict[str, list] = {}
    for p in base.perguntas:
        grupos.setdefault(p.grupo, []).append(p)
    for grupo, perguntas in grupos.items():
        tipos = ", ".join(sorted({p.tipo for p in perguntas}))
        tabela.add_row(grupo, str(len(perguntas)), tipos)
    console.print(tabela)
    console.print(f"{base.n_campeoes} campeões × {base.n_perguntas} perguntas.")
