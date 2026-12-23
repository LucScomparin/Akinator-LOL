"""
Configurações centrais do projeto.

Tudo o que é "número mágico" (caminhos de arquivos, taxas de erro, limites)
fica aqui. Assim, para experimentar outro valor, você muda em um único lugar.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Caminhos
# --------------------------------------------------------------------------
# Path(__file__) é este arquivo; .parent sobe uma pasta (akinator/) e
# outro .parent chega na raiz do projeto.
RAIZ = Path(__file__).resolve().parent.parent

PASTA_DADOS = RAIZ / "dados"
ARQUIVO_CAMPEOES = PASTA_DADOS / "campeoes_pt.csv"
ARQUIVO_COMPLEMENTO = PASTA_DADOS / "complemento_manual.csv"

PASTA_MODELOS = RAIZ / "modelos"
ARQUIVO_DECISOR = PASTA_MODELOS / "decisor_chute.joblib"
ARQUIVO_PROGRESSO = PASTA_MODELOS / "estimador_progresso.joblib"

PASTA_RELATORIOS = RAIZ / "relatorios"
PASTA_GRAFICOS = PASTA_RELATORIOS / "graficos"
ARQUIVO_METRICAS = PASTA_RELATORIOS / "metricas_treino.json"
ARQUIVO_AVALIACAO = PASTA_RELATORIOS / "avaliacao.json"

# --------------------------------------------------------------------------
# Confiabilidade das perguntas
# --------------------------------------------------------------------------
# Probabilidade de o jogador responder ERRADO cada tipo de pergunta.
# Perguntas objetivas ("ataca à distância?") quase nunca são erradas;
# perguntas subjetivas ("tem muita mobilidade?") são erradas com frequência.
# O motor usa esses valores para não "confiar cegamente" em cada resposta.
TAXA_ERRO_POR_TIPO = {
    "objetiva": 0.03,
    "conhecimento": 0.07,
    "subjetiva": 0.15,
}

# --------------------------------------------------------------------------
# Regras do jogo
# --------------------------------------------------------------------------
MAX_PERGUNTAS = 25          # depois disso o motor é obrigado a chutar
MAX_CHUTES = 3              # quantos palpites errados antes de desistir
LIMIAR_CHUTE = 0.90         # confiança mínima (0 a 1) para arriscar um palpite
MIN_PERGUNTAS_ANTES_DE_CHUTAR = 3

# --------------------------------------------------------------------------
# Simulação e treino
# --------------------------------------------------------------------------
SEMENTE = 42                # semente aleatória: garante resultados reproduzíveis
REPETICOES_TREINO = 6       # partidas simuladas por campeão para gerar dados
PROPORCAO_TESTE = 0.25      # 25% dos dados ficam guardados para teste
