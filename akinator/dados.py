"""
Etapa 1 do pipeline: CARREGAR e LIMPAR os dados.

Nenhum modelo é melhor do que os dados que recebe ("garbage in, garbage out").
Por isso, antes de qualquer Machine Learning, corrigimos os problemas
encontrados na planilha original:

1. Campeões duplicados (o Kled aparece duas vezes: montado e desmontado).
2. Formas alternativas que não são campeões selecionáveis (Mega Gnar).
3. Regiões faltando para alguns campeões (Bel'Veth e K'Sante).
4. Junção com o complemento manual (gênero e espécie), que não existe
   na planilha original, mas é essencial para um "Akinator".
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from akinator import config

# Formas de um campeão que aparecem como linha própria na planilha, mas que
# não são escolhidas no jogo. Usamos o id da API porque ele não muda.
FORMAS_ALTERNATIVAS = {"GnarBig"}

# Valores que estavam vazios e que conhecemos pela história (lore) do jogo.
CORRECOES_REGIAO = {
    "Bel'Veth": "Vazio",
    "K'Sante": "Shurima",
}


def carregar_bruto(caminho: Path = config.ARQUIVO_CAMPEOES) -> pd.DataFrame:
    """Lê o CSV original exatamente como ele é, sem mexer em nada."""
    return pd.read_csv(caminho, encoding="utf-8")


def limpar(df: pd.DataFrame) -> pd.DataFrame:
    """Corrige os problemas conhecidos da planilha e devolve uma cópia limpa."""
    df = df.copy()  # nunca alteramos o DataFrame recebido (evita efeitos colaterais)

    # 1) Remove formas alternativas (ex.: Mega Gnar).
    df = df[~df["id_api"].isin(FORMAS_ALTERNATIVAS)]

    # 2) Remove duplicatas pelo nome, mantendo a primeira ocorrência,
    #    que é a linha mais completa no caso do Kled.
    df = df.drop_duplicates(subset="nome", keep="first")

    # 3) Preenche regiões faltantes que conhecemos.
    for nome, regiao in CORRECOES_REGIAO.items():
        df.loc[df["nome"] == nome, "regiao"] = regiao

    # 4) Remove espaços sobrando no início/fim de todos os textos.
    for coluna in df.columns:
        if pd.api.types.is_string_dtype(df[coluna]):
            df[coluna] = df[coluna].str.strip()

    # 5) Cria uma coluna nova a partir de outra (engenharia de atributos):
    #    o ano de lançamento é mais fácil de perguntar do que a data completa.
    df["ano_lancamento"] = pd.to_datetime(df["data_lancamento"]).dt.year

    return df.reset_index(drop=True)


def adicionar_complemento(
    df: pd.DataFrame, caminho: Path = config.ARQUIVO_COMPLEMENTO
) -> pd.DataFrame:
    """Junta (merge) as colunas 'genero' e 'especie' do complemento manual.

    Funciona como um PROCV do Excel: para cada campeão, procura a linha de
    mesmo nome no complemento. Campeões sem informação ficam com NaN
    (valor vazio), que o modelo entende como "desconhecido".
    """
    complemento = pd.read_csv(caminho, encoding="utf-8")
    return df.merge(complemento, on="nome", how="left", validate="one_to_one")


def carregar_campeoes() -> pd.DataFrame:
    """Atalho usado pelo resto do projeto: carrega, limpa e complementa."""
    return adicionar_complemento(limpar(carregar_bruto()))
