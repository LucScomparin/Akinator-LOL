# 04 · Código

> **Objetivo:** explicar cada arquivo, as funções e classes mais importantes, e como os dados passam de um arquivo para outro. No fim há receitas para **estender** o projeto (nova pergunta, novo campeão, mudar regras).

---

## 1. Mapa dos arquivos

```text
main.py                     ponto de entrada: lê o comando digitado e chama o módulo certo
akinator/
├── __init__.py             marca a pasta como pacote Python; guarda a versão (2.0.0)
├── config.py               todas as constantes: caminhos, taxas de erro, regras, sementes
├── dados.py                etapa 1: carregar e limpar a planilha
├── perguntas.py            etapa 2: transformar características em perguntas (matriz)
├── motor.py                etapa 3: Naive Bayes + ganho de informação (o "cérebro")
├── simulador.py            etapa 4: jogadores simulados (dados sintéticos)
├── modelos.py              etapa 5: regressão logística e regressão linear
├── arvore.py               linha de base: árvore de decisão
├── avaliacao.py            etapa 6: experimentos de comparação
├── graficos.py             etapa 7: os 10 gráficos
├── cli.py                  interface do jogo no terminal
└── tarefas.py              comandos treinar / avaliar / graficos / tudo
tests/                      testes automatizados (pytest)
```

A regra que organiza tudo: **cada arquivo importa só os das etapas anteriores**. `dados.py` não sabe que `motor.py` existe; `motor.py` não sabe que existe um terminal. Isso evita que uma mudança em um lugar quebre tudo.

### O caminho dos dados

```mermaid
flowchart TD
    CSV[(campeoes_pt.csv)] -->|carregar_bruto| DF1[DataFrame bruto<br/>175 linhas]
    DF1 -->|limpar| DF2[DataFrame limpo<br/>173 linhas]
    COMP[(complemento_manual.csv)] -->|adicionar_complemento| DF3
    DF2 --> DF3[DataFrame completo<br/>+ genero, especie]
    DF3 -->|construir_base| BASE[BaseDeConhecimento<br/>matriz 173 × 83]
    BASE --> MOTOR[MotorAkinator<br/>p_sim 173 × 83]
    MOTOR -->|nova_partida| PARTIDA[Partida<br/>probabilidades 173]
    JOBLIB[(modelos/*.joblib)] -->|carregar_modelos| MOTOR
```

---

## 2. `config.py`: um lugar para cada número

Guarda os "números mágicos" do projeto. Para experimentar outro valor, você muda **só aqui**.

| Constante | Valor | Para que serve |
|:---|:-:|:---|
| `TAXA_ERRO_POR_TIPO` | 3% / 7% / 15% | chance esperada de erro em perguntas objetivas / de conhecimento / subjetivas |
| `MAX_PERGUNTAS` | 25 | depois disso o motor é obrigado a chutar |
| `MAX_CHUTES` | 3 | palpites errados antes de desistir |
| `LIMIAR_CHUTE` | 0,90 | confiança mínima para chutar |
| `MIN_PERGUNTAS_ANTES_DE_CHUTAR` | 3 | evita chutes logo de cara |
| `SEMENTE` | 42 | semente aleatória (reprodutibilidade) |
| `REPETICOES_TREINO` | 6 | partidas simuladas por campeão para gerar os dados de treino |
| `PROPORCAO_TESTE` | 0,25 | fatia dos dados guardada para teste |

Os caminhos usam `pathlib.Path`, montados a partir da localização do próprio arquivo (`Path(__file__).resolve().parent.parent`). Assim o projeto funciona de qualquer pasta, em qualquer sistema operacional.

---

## 3. `dados.py`: carregar e limpar

| Função | O que faz |
|:---|:---|
| `carregar_bruto()` | Lê o CSV exatamente como ele é. |
| `limpar(df)` | Remove Mega Gnar e o Kled duplicado, preenche regiões faltantes, tira espaços extras e cria `ano_lancamento`. Devolve uma **cópia**. |
| `adicionar_complemento(df)` | Junta gênero e espécie com `merge` (como um PROCV). |
| `carregar_campeoes()` | Atalho usado pelo resto do projeto: as três funções acima, em sequência. |

As decisões de limpeza estão explicadas em [02 · Dados](02-dados.md#2-limpeza-dadospy).

---

## 4. `perguntas.py`: a matriz de conhecimento

### Estruturas

```python
@dataclass(frozen=True)
class Pergunta:
    id: str      # "regiao_zaun"            -> identificador para código e APIs
    texto: str   # "Seu campeão é de Zaun?" -> o que o jogador lê
    grupo: str   # "Região"                 -> usado em gráficos e no comando info
    tipo: str    # "conhecimento"           -> define a taxa de erro
```

`@dataclass` gera automaticamente o `__init__` e outros métodos a partir dos atributos. `frozen=True` impede que uma pergunta seja alterada depois de criada.

`BaseDeConhecimento` junta tudo o que o motor precisa: `nomes`, `titulos`, `perguntas`, a `matriz` (173 × 83) e as `taxas_erro` (uma por pergunta). Tem também `indice_do_campeao("jinx")`, que procura um nome sem diferenciar maiúsculas/minúsculas.

### Funções

| Função | O que faz |
|:---|:---|
| `_igual`, `_contem`, `_em`, `_condicao`, `_ou` | Cada uma gera **uma coluna** da matriz (veja as técnicas em [02 · Dados](02-dados.md#as-técnicas-usadas)). |
| `_catalogo(df)` | A lista de todas as perguntas. **É aqui que se adiciona uma pergunta nova.** |
| `construir_base(df)` | Executa o catálogo, descarta perguntas sem variação e monta a `BaseDeConhecimento`. |
| `grupos_indistinguiveis(base)` | Procura campeões com respostas idênticas (usada nos testes). |

O `_` no começo do nome (`_igual`) é uma convenção do Python para dizer "função interna, de uso só deste arquivo".

---

## 5. `motor.py`: o cérebro

É o arquivo mais importante. A teoria está em [03 · Conceitos](03-conceitos.md#4-teorema-de-bayes), seções 4 a 8.

### Funções matemáticas

| Função | Entrada → Saída |
|:---|:---|
| `entropia(probabilidades)` | vetor de probabilidades → incerteza em bits |
| `ganho_de_informacao(probabilidades, p_sim)` | probabilidades atuais + matriz `p_sim` → ganho de **todas** as perguntas de uma vez |

`ganho_de_informacao` não tem nenhum `for`: usa **vetorização** do NumPy. Por exemplo, `probabilidades @ p_sim` (o `@` é multiplicação de matrizes) calcula, de uma vez, a chance de a resposta ser "Sim" para as 83 perguntas. Isso é dezenas de vezes mais rápido que um laço em Python, o que importa porque as simulações calculam o ganho centenas de milhares de vezes.

### `MotorAkinator`: o conhecimento fixo

```python
motor = MotorAkinator(base, decisor=None, estimador_progresso=None)
```

- No `__init__`, calcula `p_sim = erro + (1 − 2·erro) × matriz`: a chance de cada campeão receber "Sim" em cada pergunta, já com a margem de erro.
- `nova_partida()` cria uma `Partida`.
- `verossimilhanca(pergunta, resposta)` devolve P(resposta | campeão) para os 173 campeões.
- `decisor` e `estimador_progresso` são os dois modelos de regressão. São **opcionais**: sem eles, o motor usa a probabilidade do favorito como confiança e não mostra a estimativa de perguntas restantes. Os testes usam o motor sem modelos, o que os deixa rápidos e independentes de arquivos salvos.

### `Partida`: o estado do jogo

| Método | O que faz |
|:---|:---|
| `responder(pergunta, resposta)` | Aplica Bayes. Recusa respostas fora de 0–1 e perguntas repetidas. |
| `desfazer()` | Remove a última resposta e **recalcula tudo** a partir do histórico. |
| `rejeitar_palpite(campeao)` | Zera a probabilidade de um palpite errado. |
| `proxima_pergunta()` | Índice da pergunta com maior ganho, ou `None` se nenhuma ajuda mais. |
| `ranking(k)` / `palpite()` | Os k mais prováveis / o favorito. |
| `estado()` | Os 4 números `[prob_max, margem, entropia, n_perguntas]`: a entrada das regressões. |
| `confianca()` | Chance de o palpite estar certo (regressão logística, se houver). |
| `deve_chutar()` | Junta as regras: mínimo de 3 perguntas, máximo de 25, limiar de 0,90. |
| `perguntas_restantes()` | Estimativa da regressão linear. |
| `para_dict()` / `de_dict()` | Salvar e carregar a partida como JSON. |

Uma decisão de projeto importante: **o estado inteiro da partida é o histórico de respostas** (mais os palpites rejeitados). As probabilidades são sempre recalculáveis a partir dele. É isso que torna o "desfazer" trivial e permite salvar a partida em um JSON pequeno, ideal para um front-end web.

---

## 6. `simulador.py`: jogadores de mentira

| Elemento | O que faz |
|:---|:---|
| `JogadorSimulado(base, campeao, rng, taxa_erro, chance_nao_sei)` | Responde consultando a matriz, erra com a taxa do tipo da pergunta (ou uma taxa fixa, se informada) e diz "Não sei" às vezes. |
| `simular_partida(motor, jogador, max_chutes)` | Joga uma partida completa, do mesmo jeito que o `cli.py`, mas sem terminal. Devolve um `ResultadoPartida` (acertou? quantas perguntas? quantos chutes?). |
| `trajetoria_sem_chute(motor, jogador)` | Pergunta sem nunca chutar e registra, a cada passo, "(estado, acertaria se chutasse?)". São os dados de treino da regressão logística. |
| `avaliar(motor, rng, repeticoes, ...)` | Joga `repeticoes` partidas para **cada** campeão e resume: acurácia, média, mediana e máximo de perguntas. |

O `rng` (*random number generator*) é passado como parâmetro em vez de usar `random` global. Assim cada experimento controla sua própria sequência aleatória e os resultados são reproduzíveis.

---

## 7. `modelos.py`: as regressões

### Classes "empacotadas"

| Classe | Envolve | Método principal |
|:---|:---|:---|
| `DecisorChute` | `Pipeline(StandardScaler, LogisticRegression)` | `probabilidade_acerto(estado)`: a sigmoide calculada à mão |
| `EstimadorProgresso` | `LinearRegression` | `prever(estado)`: a soma ponderada, limitada em zero |

### Fluxo de treino (`treinar_tudo`)

```text
1. gerar_dados_decisor      6 partidas por campeão, sem chutar     → 18.687 linhas
2. treinar_decisor          divisão por partida + validação cruzada + métricas
3. motor.decisor = ...      o motor passa a usar a regressão logística para decidir o chute
4. gerar_dados_progresso    novas partidas, agora com o decisor ativo → 12.856 linhas
5. treinar_estimador        linha de base, simples, múltipla e não linear
6. salvar                   modelos/*.joblib + relatorios/metricas_treino.json
```

Por que a ordem importa? A regressão linear prevê "quantas perguntas faltam **até o motor chutar**". Quando ele chuta depende do decisor. Então o decisor precisa estar treinado e ativo antes de gerar os dados da regressão linear; caso contrário, ela aprenderia a duração de partidas que não são as que o jogador vê.

`joblib.dump` salva os objetos Python em arquivos `.joblib`, e `joblib.load` carrega de volta. É o jeito padrão de salvar modelos do scikit-learn.

---

## 8. `arvore.py`: a linha de base

| Função | O que faz |
|:---|:---|
| `treinar_arvore(base)` | `DecisionTreeClassifier(criterion="entropy")` com X = matriz e y = um número por campeão. |
| `profundidade_por_campeao(arvore, base)` | Quantas perguntas a árvore faz até cada campeão, com respostas perfeitas. |
| `jogar_arvore(arvore, jogador)` | Percorre a árvore nó por nó, perguntando ao jogador simulado. |
| `avaliar_arvore(...)` | Mesmo formato de resultado que `simulador.avaliar`, para comparar lado a lado. |

`jogar_arvore` lê a estrutura interna da árvore treinada (`arvore.tree_`): `children_left`, `children_right`, `feature` e `threshold`. É um bom exemplo de como "abrir" um modelo do scikit-learn para ver o que ele aprendeu.

---

## 9. `avaliacao.py`: os experimentos

| Função | Pergunta que responde |
|:---|:---|
| `comparar_ruido` | Como motor, árvore e perguntas aleatórias se comportam com 0%, 5%, ..., 25% de erro? |
| `jogador_realista` | E com um jogador que erra por tipo de pergunta e diz "Não sei" às vezes? Com 1 e com 3 palpites? |
| `curva_limiar` | Para cada limiar (0,60 a 0,95), quanto acerto e quantas perguntas? Logística × probabilidade do favorito. |
| `calibracao` | Quando o modelo diz 80%, acerta 80%? Usa partidas **novas** (outra semente). |
| `rodar_avaliacao` | Roda tudo e salva em `relatorios/avaliacao.json`. |

Os resultados estão em [05 · Resultados](05-resultados.md).

---

## 10. `graficos.py`: os 10 gráficos

Cada gráfico é uma função que recebe os dados e devolve o caminho do `.png` salvo. No topo do arquivo, `plt.rcParams.update({...})` define o estilo de **todos** os gráficos de uma vez (fontes, cores da grade, bordas). As cores ficam em constantes (`AZUL`, `LARANJA`, `VERDE_AGUA`) para que cada estratégia tenha sempre a mesma cor.

| Função | Arquivo |
|:---|:---|
| `visao_geral_dados` | `01_visao_geral_dados.png` |
| `ganho_primeira_pergunta` | `02_ganho_primeira_pergunta.png` |
| `partida_exemplo` | `03_partida_exemplo.png` (+ `relatorios/partida_exemplo.json`) |
| `comparacao_ruido` | `04_comparacao_ruido.png` |
| `distribuicao_perguntas` | `05_distribuicao_perguntas.png` |
| `curva_limiar` | `06_curva_limiar.png` |
| `calibracao` | `07_calibracao.png` |
| `regressao_linear` | `08_regressao_linear.png` |
| `regressao_logistica` | `09_regressao_logistica.png` |
| `arvore_decisao` | `10_arvore_decisao.png` |

`matplotlib.use("Agg")` no início do arquivo faz o Matplotlib desenhar direto em arquivo, sem abrir janelas. Isso permite gerar os gráficos em servidores ou em testes.

---

## 11. `cli.py` e `main.py`: a interface

`main.py` usa `argparse` para transformar `python main.py jogar --explicar` em uma chamada de função. As importações ficam **dentro** de cada comando, então `python main.py info` não precisa carregar o Matplotlib, por exemplo.

`cli.py` usa a biblioteca **Rich** para cores, painéis, tabelas e a barra de progresso. O laço principal, em `_jogar_uma_partida`, é praticamente o mesmo de `simular_partida`, só que lendo do teclado:

```python
while True:
    pergunta = None if partida.deve_chutar() else partida.proxima_pergunta()
    if pergunta is None:            # hora do palpite
        ...                         # acertou? fim. errou? rejeita e continua (até 3 vezes)
    acao = _ler_resposta(texto)     # aceita s, ps, ?, pn, n, v (voltar), q (sair)
    partida.responder(pergunta, RESPOSTAS[acao])
```

Quando o jogador vence, `_derrota()` pergunta qual era o campeão e mostra uma tabela com as respostas que **contradizem** a base de dados. Assim dá para saber se o erro foi da pessoa ou da planilha.

---

## 12. Testes (`tests/`)

São 30 testes, rodados com `python -m pytest`. `conftest.py` cria os objetos compartilhados (`df`, `base`, `motor`) uma vez só, o que deixa a suíte rápida (cerca de 2 segundos).

| Arquivo | O que garante (exemplos) |
|:---|:---|
| `test_dados.py` | A planilha bruta tem os problemas conhecidos; a limpeza os resolve; `limpar()` não altera o original. |
| `test_perguntas.py` | Matriz no formato certo; ids únicos; nenhuma pergunta inútil; **todo campeão é identificável**; respostas conhecidas (a Jinx é de Zaun...). |
| `test_motor.py` | Entropia e ganho com valores calculados à mão; "Não sei" não muda nada; **igual ao BernoulliNB do scikit-learn**; acerta todos com respostas perfeitas; desfazer, rejeitar e salvar/carregar funcionam. |
| `test_modelos.py` | A conta manual da sigmoide bate com o scikit-learn; o decisor é melhor que o acaso; a regressão linear é melhor que a média. |

Um bom teste de ML não testa "o modelo deu 92,7%", que mudaria a cada ajuste, e sim **propriedades** que precisam ser sempre verdadeiras: probabilidades somam 1, o ganho nunca é negativo, o modelo supera a linha de base.

---

## 13. Receitas: como estender o projeto

### Adicionar uma pergunta

Em `perguntas.py`, dentro de `_catalogo()`, adicione uma linha:

```python
adicionar("loja_barato", "Seu campeão é dos mais baratos da loja (225 de Essência Azul)?",
          "Loja", "conhecimento", _condicao(df["essencia_azul"] == 225))
```

Pronto: o motor passa a considerá-la automaticamente (23 campeões responderiam Sim). Depois rode `python main.py tudo` para retreinar as regressões e `python -m pytest` para conferir que nada quebrou (por exemplo, o teste de ids únicos).

Cuidado: se a coluna gerada tiver a mesma resposta para todos (por exemplo, um valor digitado errado que não existe na planilha), `construir_base()` descarta a pergunta **sem avisar**. Confira com `python main.py info` se o número de perguntas aumentou.

### Adicionar um campeão

1. Adicione a linha em `dados/campeoes_pt.csv`.
2. Adicione gênero e espécie em `dados/complemento_manual.csv`.
3. Rode `python main.py tudo` e `python -m pytest`. Se o novo campeão tiver exatamente as mesmas respostas que outro, `test_todo_campeao_pode_ser_identificado` vai avisar, e você precisa de uma pergunta nova que os diferencie.

### Mudar as regras do jogo

Edite `config.py`. Por exemplo, `LIMIAR_CHUTE = 0.95` deixa o jogo mais cauteloso (95% de acerto, cerca de 13 perguntas). O gráfico `06_curva_limiar.png` mostra o efeito de cada valor.

### Corrigir um dado errado

Se o jogo errar e a tabela de divergências mostrar que a **base** estava errada, corrija a célula no CSV. Correções que não podem ir para o CSV original podem ficar em `CORRECOES_REGIAO` (em `dados.py`) ou em um dicionário parecido.

---

**Anterior:** [03 · Conceitos](03-conceitos.md) · **Próximo:** [05 · Resultados](05-resultados.md)
