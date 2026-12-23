"""
Etapa 2 do pipeline: ENGENHARIA DE ATRIBUTOS (feature engineering).

Modelos de Machine Learning só entendem números. Aqui transformamos cada
característica da planilha em PERGUNTAS DE SIM/NÃO, e cada resposta em número:

    1.0  -> a resposta correta para este campeão é "Sim"
    0.0  -> a resposta correta para este campeão é "Não"
    0.5  -> não sabemos (dado faltando na planilha)

O resultado é uma MATRIZ (tabela de números):

                 ataca à distância?   é de Noxus?   é feminina?  ...
    Ahri                1.0              0.0           1.0
    Darius              0.0              1.0           0.0
    ...

Cada linha descreve um campeão e cada coluna é uma pergunta. Essa matriz é a
"base de conhecimento" que todos os modelos do projeto usam.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

import numpy as np
import pandas as pd

from akinator import config

DESCONHECIDO = 0.5


# --------------------------------------------------------------------------
# Estruturas de dados
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Pergunta:
    """Uma pergunta que o Akinator pode fazer.

    Atributos:
        id: identificador curto e único (útil para APIs e testes).
        texto: frase exibida ao jogador.
        grupo: assunto da pergunta (Região, Classe, ...), usado em gráficos.
        tipo: "objetiva", "conhecimento" ou "subjetiva". Define a taxa de erro
              esperada do jogador (veja config.TAXA_ERRO_POR_TIPO).
    """

    id: str
    texto: str
    grupo: str
    tipo: str

    @property
    def taxa_erro(self) -> float:
        return config.TAXA_ERRO_POR_TIPO[self.tipo]


@dataclass
class BaseDeConhecimento:
    """Tudo o que o motor precisa saber sobre os campeões."""

    nomes: list[str]
    titulos: list[str]
    perguntas: list[Pergunta]
    matriz: np.ndarray        # formato (n_campeoes, n_perguntas), valores 0 / 0.5 / 1
    taxas_erro: np.ndarray    # formato (n_perguntas,)

    @property
    def n_campeoes(self) -> int:
        return len(self.nomes)

    @property
    def n_perguntas(self) -> int:
        return len(self.perguntas)

    def indice_do_campeao(self, nome: str) -> int:
        """Procura um campeão pelo nome, sem diferenciar maiúsculas/minúsculas."""
        nome_normalizado = nome.strip().casefold()
        for indice, existente in enumerate(self.nomes):
            if existente.casefold() == nome_normalizado:
                return indice
        raise KeyError(f"Campeão não encontrado: {nome!r}")

    def como_dataframe(self) -> pd.DataFrame:
        """A matriz em formato de tabela, com nomes nas linhas e ids nas colunas."""
        return pd.DataFrame(
            self.matriz, index=self.nomes, columns=[p.id for p in self.perguntas]
        )


# --------------------------------------------------------------------------
# Funções auxiliares: cada uma gera UMA coluna da matriz
# --------------------------------------------------------------------------
def _igual(df: pd.DataFrame, coluna: str, valor: str) -> pd.Series:
    """1 se df[coluna] == valor, 0 se diferente, 0.5 se o dado estiver vazio."""
    resultado = (df[coluna] == valor).astype(float)
    resultado[df[coluna].isna()] = DESCONHECIDO
    return resultado


def _contem(df: pd.DataFrame, coluna: str, *valores: str) -> pd.Series:
    """Para colunas com listas do tipo "Topo|Selva": 1 se contém algum dos valores."""

    def verificar(texto):
        if pd.isna(texto):
            return DESCONHECIDO
        itens = set(texto.split("|"))
        return 1.0 if itens.intersection(valores) else 0.0

    return df[coluna].apply(verificar).astype(float)


def _em(df: pd.DataFrame, coluna: str, valores: set[str]) -> pd.Series:
    """1 se o valor da coluna pertence ao conjunto informado."""
    resultado = df[coluna].isin(valores).astype(float)
    resultado[df[coluna].isna()] = DESCONHECIDO
    return resultado


def _condicao(mascara: pd.Series) -> pd.Series:
    """Converte uma condição verdadeiro/falso (ex.: ano < 2013) em 1/0."""
    return mascara.astype(float)


def _ou(*colunas: pd.Series) -> pd.Series:
    """Combina duas fontes de informação: 1 se QUALQUER uma for 1.

    Ex.: "tem muita mobilidade?" é 1 se a nota de mobilidade for 3 OU se o
    cliente do jogo marcar o campeão com a tag "Móvel".
    """
    return pd.concat(colunas, axis=1).max(axis=1)


# --------------------------------------------------------------------------
# Catálogo de perguntas
# --------------------------------------------------------------------------
REGIOES = {
    "Íonia": "de Íonia",
    "Noxus": "de Noxus",
    "Freljord": "do Freljord",
    "Demacia": "de Demacia",
    "Zaun": "de Zaun",
    "Shurima": "de Shurima",
    "Ilhas das Sombras": "das Ilhas das Sombras",
    "Piltover": "de Piltover",
    "Vazio": "do Vazio",
    "Água Turva": "de Água Turva",
    "Ixtal": "de Ixtal",
    "Monte Targon": "do Monte Targon",
    "Bandópolis": "de Bandópolis (a terra dos yordles)",
}

CLASSES = {
    "Lutador": "Seu campeão é um Lutador?",
    "Mago": "Seu campeão é um Mago?",
    "Atirador": "Seu campeão é um Atirador?",
    "Tanque": "Seu campeão é um Tanque?",
    "Suporte": "Seu campeão é da classe Suporte?",
    "Assassino": "Seu campeão é um Assassino?",
}

POSICOES = {
    "Topo": "Seu campeão costuma ser jogado no Topo (top lane)?",
    "Selva": "Seu campeão costuma ser jogado na Selva (jungle)?",
    "Meio": "Seu campeão costuma ser jogado no Meio (mid lane)?",
    "Atirador": "Seu campeão costuma ser jogado como atirador na rota inferior (bot)?",
    "Suporte": "Seu campeão costuma ser jogado como Suporte?",
}

SUBCLASSES = {
    "Vanguarda": "Seu campeão é um 'Vanguarda' (tanque que inicia as lutas)?",
    "Guardião": "Seu campeão é um 'Guardião' (fica na frente para proteger aliados)?",
    "Colosso": "Seu campeão é um 'Colosso' (lutador muito resistente, porém pouco móvel)?",
    "Escaramuçador": "Seu campeão é um 'Escaramuçador' (vence duelos longos corpo a corpo)?",
    "Encantador": "Seu campeão é um 'Encantador' (fortalece aliados com escudos e curas)?",
    "Capturador": "Seu campeão é um 'Capturador' (prende inimigos com ganchos ou armadilhas)?",
    "Mago de batalha": "Seu campeão é um 'Mago de batalha' (fica no meio da luta causando dano)?",
    "Artilharia": "Seu campeão é um mago de 'Artilharia' (ataca de muito longe com magias)?",
    "Especialista": "Seu campeão é um 'Especialista' (estilo único, fora dos padrões)?",
}

ESPECIES = {
    "Humano": ("Seu campeão é humano?", "conhecimento"),
    "Yordle": ("Seu campeão é um Yordle?", "conhecimento"),
    "Vastaya": ("Seu campeão é um Vastaya (mistura de humano com animal)?", "conhecimento"),
    "Vazio": ("Seu campeão é uma criatura do Vazio?", "conhecimento"),
    "Darkin": ("Seu campeão é um Darkin?", "conhecimento"),
    "Morto-vivo": ("Seu campeão é um morto-vivo ou espectro?", "conhecimento"),
    "Celestial": ("Seu campeão é um ser celestial, espírito ou divindade?", "subjetiva"),
    "Demônio": ("Seu campeão é um demônio?", "conhecimento"),
    "Construto": ("Seu campeão é uma máquina, golem ou boneco com vida?", "conhecimento"),
    "Criatura": ("Seu campeão é um animal ou monstro?", "subjetiva"),
    "Planta": ("Seu campeão é uma planta ou ser da natureza?", "conhecimento"),
}

RECURSOS_FURIA = {"Fúria", "Raiva", "Fúria Carmesim", "Frenesi", "Ferocidade"}
RECURSOS_UNICOS = {"Vida", "Coragem", "Fluxo", "Poço de Sangue", "Escudo", "Calor", "Determinação"}


def _catalogo(df: pd.DataFrame) -> list[tuple[Pergunta, pd.Series]]:
    """Lista de (pergunta, coluna de respostas). É aqui que se adiciona uma pergunta nova."""
    itens: list[tuple[Pergunta, pd.Series]] = []

    def adicionar(id_, texto, grupo, tipo, coluna):
        itens.append((Pergunta(id_, texto, grupo, tipo), coluna))

    # --- Características básicas (objetivas) -------------------------------
    adicionar("alcance_distancia", "Seu campeão ataca à distância (não é corpo a corpo)?",
              "Combate", "objetiva", _igual(df, "tipo_alcance", "À distância"))
    adicionar("dano_magico", "O dano principal do seu campeão é mágico (AP)?",
              "Combate", "objetiva", _igual(df, "tipo_dano", "Mágico"))
    adicionar("dano_misto", "Seu campeão causa dano misto (físico E mágico)?",
              "Combate", "conhecimento", _contem(df, "tags_cliente", "Misto"))
    adicionar("genero_feminino", "Seu campeão é uma personagem feminina?",
              "Personagem", "objetiva", _genero_feminino(df))

    # --- Recurso (barra abaixo da vida) -------------------------------------
    adicionar("recurso_mana", "Seu campeão usa mana?",
              "Recurso", "objetiva", _igual(df, "recurso", "Mana"))
    adicionar("recurso_energia", "Seu campeão usa energia (barra amarela que recarrega rápido)?",
              "Recurso", "objetiva", _igual(df, "recurso", "Energia"))
    adicionar("recurso_nenhum", "Seu campeão não usa nenhum recurso (nem mana, nem energia)?",
              "Recurso", "objetiva", _igual(df, "recurso", "Nenhum"))
    adicionar("recurso_furia", "Seu campeão usa fúria ou raiva (barra que enche lutando)?",
              "Recurso", "conhecimento", _em(df, "recurso", RECURSOS_FURIA))
    adicionar("recurso_unico", "Seu campeão usa um recurso único (calor, coragem, fluxo, sangue...)?",
              "Recurso", "conhecimento", _em(df, "recurso", RECURSOS_UNICOS))

    # --- Região ---------------------------------------------------------------
    for regiao, trecho in REGIOES.items():
        adicionar(f"regiao_{_slug(regiao)}", f"Seu campeão é {trecho}?",
                  "Região", "conhecimento", _igual(df, "regiao", regiao))
    adicionar("regiao_sem_afiliacao", "Seu campeão NÃO pertence a nenhuma região (sem afiliação)?",
              "Região", "conhecimento", _igual(df, "regiao", "Sem afiliação"))

    # --- Espécie (complemento manual) ---------------------------------------
    for especie, (texto, tipo) in ESPECIES.items():
        adicionar(f"especie_{_slug(especie)}", texto, "Espécie", tipo,
                  _igual(df, "especie", especie))

    # --- Classe e posição -----------------------------------------------------
    for classe, texto in CLASSES.items():
        adicionar(f"classe_{_slug(classe)}", texto, "Classe", "conhecimento",
                  _contem(df, "classes_riot", classe))
    for posicao, texto in POSICOES.items():
        adicionar(f"posicao_{_slug(posicao)}", texto, "Posição", "conhecimento",
                  _contem(df, "posicoes", posicao))
    for subclasse, texto in SUBCLASSES.items():
        adicionar(f"subclasse_{_slug(subclasse)}", texto, "Subclasse", "subjetiva",
                  _contem(df, "funcoes", subclasse))

    # --- Estilo de jogo (subjetivas) -----------------------------------------
    # Algumas combinam duas fontes com _ou(), evitando perguntas repetidas.
    adicionar("estilo_mergulho", "Seu campeão avança direto em cima dos inimigos (mergulha)?",
              "Estilo", "subjetiva",
              _ou(_contem(df, "tags_cliente", "Mergulho"), _contem(df, "funcoes", "Mergulhador")))
    adicionar("estilo_explosao", "Seu campeão causa muito dano de uma vez só (explosão/burst)?",
              "Estilo", "subjetiva",
              _ou(_contem(df, "tags_cliente", "Explosão"), _contem(df, "funcoes", "Explosão")))
    adicionar("estilo_duelista", "Seu campeão é forte em duelos 1 contra 1?",
              "Estilo", "subjetiva", _contem(df, "tags_cliente", "Duelista"))
    adicionar("estilo_area", "Seu campeão causa dano em área (vários inimigos de uma vez)?",
              "Estilo", "subjetiva", _contem(df, "tags_cliente", "Dano em área"))
    adicionar("estilo_ataque_basico", "O dano do seu campeão vem principalmente de ataques básicos?",
              "Estilo", "subjetiva", _contem(df, "tags_cliente", "Ataque básico"))
    adicionar("estilo_protege", "Seu campeão protege aliados (com escudos ou curas)?",
              "Estilo", "subjetiva", _contem(df, "tags_cliente", "Proteção de aliados"))
    adicionar("estilo_iniciador", "Seu campeão costuma iniciar as lutas do time?",
              "Estilo", "subjetiva", _contem(df, "tags_cliente", "Iniciador"))
    adicionar("estilo_hipercarry", "Seu campeão é um 'hipercarry' (fica fortíssimo no fim do jogo)?",
              "Estilo", "subjetiva", _contem(df, "tags_cliente", "Hipercarry"))
    adicionar("estilo_longo_alcance", "Seu campeão acerta inimigos de MUITO longe?",
              "Estilo", "subjetiva", _contem(df, "tags_cliente", "Longo alcance"))
    adicionar("estilo_autocura", "Seu campeão se cura sozinho com frequência?",
              "Estilo", "subjetiva", _contem(df, "tags_cliente", "Autocura"))
    adicionar("estilo_dano_continuo", "Seu campeão causa dano ao longo do tempo (veneno, queimadura)?",
              "Estilo", "subjetiva",
              _contem(df, "tags_cliente", "Dano contínuo", "Dano ao longo do tempo"))
    adicionar("estilo_furtividade", "Seu campeão consegue ficar invisível ou camuflado?",
              "Estilo", "subjetiva", _contem(df, "tags_cliente", "Furtividade"))
    adicionar("estilo_invocacao", "Seu campeão invoca criaturas, torres ou clones?",
              "Estilo", "subjetiva", _contem(df, "tags_cliente", "Invocação"))
    adicionar("estilo_transforma", "Seu campeão muda de forma (se transforma)?",
              "Estilo", "subjetiva", _contem(df, "tags_cliente", "Mudança de forma"))

    # --- Notas oficiais de 1 a 3 (subjetivas) ---------------------------------
    adicionar("nota_dificil", "Seu campeão é considerado difícil de jogar?",
              "Atributos", "subjetiva", _condicao(df["dificuldade"] == 3))
    adicionar("nota_facil", "Seu campeão é considerado fácil de jogar?",
              "Atributos", "subjetiva", _condicao(df["dificuldade"] == 1))
    adicionar("nota_muito_dano", "Seu campeão causa MUITO dano?",
              "Atributos", "subjetiva", _condicao(df["dano"] == 3))
    adicionar("nota_pouco_dano", "Seu campeão causa pouco dano (o foco dele é outro)?",
              "Atributos", "subjetiva", _condicao(df["dano"] == 1))
    adicionar("nota_resistente", "Seu campeão é muito resistente (aguenta muito dano)?",
              "Atributos", "subjetiva",
              _ou(_condicao(df["resistencia"] == 3), _contem(df, "tags_cliente", "Resistente")))
    adicionar("nota_fragil", "Seu campeão é frágil (morre com facilidade)?",
              "Atributos", "subjetiva", _condicao(df["resistencia"] == 1))
    adicionar("nota_controle", "Seu campeão tem muito controle de grupo (atordoar, prender)?",
              "Atributos", "subjetiva",
              _ou(_condicao(df["controle"] == 3), _contem(df, "tags_cliente", "Controle de grupo")))
    adicionar("nota_mobilidade", "Seu campeão tem muita mobilidade (avanços, saltos, dashes)?",
              "Atributos", "subjetiva",
              _ou(_condicao(df["mobilidade"] == 3), _contem(df, "tags_cliente", "Móvel")))
    adicionar("nota_pouca_mobilidade", "Seu campeão é pouco móvel (quase não tem avanços)?",
              "Atributos", "subjetiva", _condicao(df["mobilidade"] == 1))
    adicionar("nota_utilidade", "Seu campeão traz muita utilidade para o time?",
              "Atributos", "subjetiva", _condicao(df["utilidade"] == 3))

    # --- Lançamento -------------------------------------------------------------
    ano = df["ano_lancamento"]
    adicionar("ano_2009", "Seu campeão é dos mais antigos (lançado em 2009)?",
              "Lançamento", "conhecimento", _condicao(ano == 2009))
    adicionar("ano_antes_2013", "Seu campeão foi lançado antes de 2013?",
              "Lançamento", "conhecimento", _condicao(ano < 2013))
    adicionar("ano_recente", "Seu campeão é recente (lançado de 2019 para cá)?",
              "Lançamento", "conhecimento", _condicao(ano >= 2019))

    # --- Curiosidades do nome (atributos derivados do próprio nome) ------------
    adicionar("nome_apostrofo", "O nome do seu campeão tem apóstrofo ( ' )?",
              "Nome", "objetiva", _condicao(df["nome"].str.contains("'")))
    adicionar("nome_composto", "O nome do seu campeão tem mais de uma palavra?",
              "Nome", "objetiva", _condicao(df["nome"].str.contains(" ")))

    return itens


def _genero_feminino(df: pd.DataFrame) -> pd.Series:
    """Feminino = 1, Masculino = 0, Indefinido (robôs, duplas...) ou vazio = 0.5."""
    mapa = {"Feminino": 1.0, "Masculino": 0.0, "Indefinido": DESCONHECIDO}
    return df["genero"].map(mapa).fillna(DESCONHECIDO).astype(float)


def _slug(texto: str) -> str:
    """'Água Turva' -> 'agua_turva' (identificador sem acentos nem espaços)."""
    sem_acento = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return sem_acento.lower().replace(" ", "_").replace("-", "_").replace("'", "")


# --------------------------------------------------------------------------
# Montagem final
# --------------------------------------------------------------------------
def construir_base(df: pd.DataFrame) -> BaseDeConhecimento:
    """Gera a matriz campeões x perguntas a partir do DataFrame limpo.

    Perguntas inúteis (a mesma resposta para todos os campeões) são
    descartadas, porque nunca ajudariam a diferenciar ninguém.
    """
    perguntas, colunas = [], []
    for pergunta, coluna in _catalogo(df):
        valores = coluna.to_numpy(dtype=float)
        conhecidos = valores[valores != DESCONHECIDO]
        if conhecidos.size == 0 or conhecidos.min() == conhecidos.max():
            continue  # pergunta sem variação: ganho de informação sempre zero
        perguntas.append(pergunta)
        colunas.append(valores)

    matriz = np.column_stack(colunas)
    return BaseDeConhecimento(
        nomes=df["nome"].tolist(),
        titulos=df["titulo"].fillna("").tolist(),
        perguntas=perguntas,
        matriz=matriz,
        taxas_erro=np.array([p.taxa_erro for p in perguntas]),
    )


def grupos_indistinguiveis(base: BaseDeConhecimento) -> list[list[str]]:
    """Campeões com respostas idênticas em TODAS as perguntas.

    Se dois campeões são iguais na matriz, nenhum modelo consegue separá-los.
    Esta função é usada nos testes para garantir que isso não acontece.
    """
    tabela = base.como_dataframe()
    repetidos = tabela[tabela.duplicated(keep=False)]
    grupos = repetidos.groupby(list(repetidos.columns)).groups
    return [sorted(nomes) for nomes in grupos.values()]
