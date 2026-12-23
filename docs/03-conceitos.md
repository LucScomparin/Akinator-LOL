# 03 · Conceitos

> **Como ler este documento:** cada seção explica um conceito do zero, mostra um exemplo pequeno com números e aponta **onde ele aparece no código**. Não é preciso ler tudo de uma vez: use o índice e volte quando encontrar o termo no código.

## Índice

**Fundamentos**
1. [Machine Learning em uma página](#1-machine-learning-em-uma-página)
2. [Classificação × Regressão](#2-classificação--regressão)
3. [Probabilidade condicional](#3-probabilidade-condicional)

**O motor (quem é o campeão? o que perguntar?)**

4. [Teorema de Bayes](#4-teorema-de-bayes)
5. [O modelo de erro do jogador](#5-o-modelo-de-erro-do-jogador)
6. [Naive Bayes](#6-naive-bayes)
7. [Entropia](#7-entropia)
8. [Ganho de informação](#8-ganho-de-informação)

**Os modelos treinados (quando chutar? quanto falta?)**

9. [Regressão logística](#9-regressão-logística)
10. [Regressão linear](#10-regressão-linear)
11. [Árvore de decisão](#11-árvore-de-decisão)

**Como treinar e avaliar direito**

12. [Dados sintéticos e simulação](#12-dados-sintéticos-e-simulação)
13. [Treino, teste e overfitting](#13-treino-teste-e-overfitting)
14. [Vazamento de dados](#14-vazamento-de-dados)
15. [Validação cruzada](#15-validação-cruzada)
16. [Padronização](#16-padronização)
17. [Métricas de classificação](#17-métricas-de-classificação)
18. [Métricas de regressão](#18-métricas-de-regressão)
19. [Calibração](#19-calibração)
20. [Limiar de decisão](#20-limiar-de-decisão)
21. [Linha de base](#21-linha-de-base)
22. [Reprodutibilidade](#22-reprodutibilidade)

**Gráficos**

23. [Visualização de dados](#23-visualização-de-dados)

---

## 1. Machine Learning em uma página

Na programação tradicional, **você escreve as regras**: `se alcance == "distância" e regiao == "Zaun": é a Jinx`. Com 173 campeões e pessoas que erram, escrever todas essas regras à mão é impossível.

Em Machine Learning, você escreve **um modelo com parâmetros ajustáveis** e deixa que **os dados** definam esses parâmetros. O processo geral é sempre o mesmo:

```text
dados  →  limpar  →  transformar em números  →  treinar  →  avaliar  →  usar
```

Neste projeto há dois tipos de "aprendizado":

- O **motor bayesiano** tira seus parâmetros diretamente da tabela de campeões (a matriz de conhecimento) e das taxas de erro de cada pergunta. Não há uma etapa de `fit` demorada: a "memória" do modelo é a própria tabela.
- A **regressão logística** e a **regressão linear** são treinadas no sentido clássico: recebem milhares de exemplos (estado da partida → resultado) e ajustam seus pesos para errar o mínimo possível.

---

## 2. Classificação × Regressão

São os dois tipos mais comuns de problema de **aprendizado supervisionado** (quando temos exemplos com a resposta certa).

| | Classificação | Regressão |
|:---|:---|:---|
| Prevê | uma **categoria** | um **número** |
| Exemplo do dia a dia | e-mail é spam ou não? | qual o preço desta casa? |
| Neste projeto | "Qual campeão?" (173 classes) e "Vou acertar se chutar?" (2 classes) | "Quantas perguntas faltam?" |
| Modelos aqui | Naive Bayes, Regressão Logística, Árvore de Decisão | Regressão Linear |
| Como medir o erro | acurácia, precisão, revocação... | MAE, RMSE, R² |

Dica para não confundir: pergunte-se **"faz sentido a resposta ser 7,3?"**. Se sim, é regressão (7,3 perguntas restantes faz sentido). Se não, é classificação ("7,3 campeões" não faz sentido).

---

## 3. Probabilidade condicional

`P(A)` é a chance de A acontecer. `P(A | B)` (lê-se "probabilidade de A **dado** B") é a chance de A **sabendo que** B aconteceu.

Exemplo com os campeões:

- `P(é a Jinx)` = 1/173 ≈ 0,6% (sem saber nada).
- `P(é a Jinx | ataca à distância)` ≈ 1/83 ≈ 1,2% (só os 83 campeões à distância continuam no páreo).
- `P(responder "Sim" | é a Jinx)` ≈ 97% (a Jinx ataca à distância; a pessoa só responde "Não" se se enganar).

Repare que `P(A | B)` e `P(B | A)` são coisas **diferentes**. O Teorema de Bayes é justamente a ponte entre elas.

---

## 4. Teorema de Bayes

É a regra para **atualizar uma crença** quando chega uma evidência nova:

```text
P(campeão | resposta)  =  P(resposta | campeão) × P(campeão)  /  P(resposta)
       (depois)               (verossimilhança)      (antes)      (normalização)
```

- **Antes** (*prior*, ou "a priori"): o que achávamos antes da resposta.
- **Verossimilhança** (*likelihood*): se fosse esse campeão, qual a chance de a pessoa ter respondido isso?
- **Depois** (*posterior*, ou "a posteriori"): a crença atualizada.
- **Normalização**: divide tudo pela soma para os valores voltarem a somar 100%.

### Exemplo com 3 campeões

Imagine que só existem Jinx, Darius e Ahri, cada um com chance 1/3. Pergunta: *"ataca à distância?"* Resposta: **Sim**.

| Campeão | Antes | P(Sim \| campeão) | Antes × verossimilhança | Depois (÷ 0,657) |
|:---|:-:|:-:|:-:|:-:|
| Jinx (à distância) | 0,333 | 0,97 | 0,323 | **49,2%** |
| Darius (corpo a corpo) | 0,333 | 0,03 | 0,010 | **1,5%** |
| Ahri (à distância) | 0,333 | 0,97 | 0,323 | **49,2%** |
| **Soma** | 1 | | 0,657 | 100% |

O Darius **não foi eliminado**: caiu para 1,5%. Se as próximas respostas apontarem fortemente para ele, a chance dele volta a subir. É isso que torna o motor tolerante a erros.

📍 **No código:** `Partida.responder()` em `motor.py` faz exatamente essa conta para os 173 campeões de uma vez, com NumPy:

```python
self.probabilidades = self._normalizar(
    self.probabilidades * self.motor.verossimilhanca(indice_pergunta, resposta)
)
```

---

## 5. O modelo de erro do jogador

De onde veio o 0,97 da tabela acima? Supomos que a pessoa erra cada pergunta com uma chance `ε` (épsilon), que depende do tipo da pergunta (3%, 7% ou 15%, veja [02 · Dados](02-dados.md#5-tipos-de-pergunta-e-taxa-de-erro)):

```text
Se a resposta certa é Sim (1):   P(responder Sim) = 1 - ε
Se a resposta certa é Não (0):   P(responder Sim) = ε
Se não sabemos (0,5):            P(responder Sim) = 0,5
```

Tudo isso cabe em uma fórmula só, aplicada à matriz inteira de uma vez:

```python
self.p_sim = erro + (1.0 - 2.0 * erro) * base.matriz   # motor.py
```

Confira: com `ε = 0,03` e valor `1`, dá `0,03 + 0,94 × 1 = 0,97`. Com valor `0`, dá `0,03`. Com valor `0,5`, dá `0,5`.

### Respostas "Provavelmente"

"Provavelmente sim" vale `r = 0,75`: tratamos como "75% de chance de a pessoa querer dizer Sim e 25% de querer dizer Não":

```text
P(resposta | campeão) = r × P(Sim | campeão) + (1 − r) × P(Não | campeão)
```

| Resposta | `r` | Jinx (valor 1) | Darius (valor 0) | Quanto a Jinx passa a valer a mais que o Darius |
|:---|:-:|:-:|:-:|:-:|
| Sim | 1,00 | 0,970 | 0,030 | 32× |
| Provavelmente sim | 0,75 | 0,735 | 0,265 | 2,8× |
| Não sei | 0,50 | 0,500 | 0,500 | 1× (nada muda) |

"Não sei" dá o mesmo valor para todos os campeões; depois da normalização, as probabilidades ficam **exatamente iguais**. Existe um teste para isso (`test_nao_sei_nao_muda_nada`).

📍 **No código:** `MotorAkinator.verossimilhanca()`.

---

## 6. Naive Bayes

Com várias respostas, aplicamos Bayes uma vez por resposta, multiplicando as verossimilhanças:

```text
P(campeão | todas as respostas)  ∝  P(campeão) × P(resp₁ | campeão) × P(resp₂ | campeão) × ...
```

(O símbolo `∝` quer dizer "proporcional a": falta só normalizar.)

Essa multiplicação simples só é correta se as respostas forem **independentes** entre si, dado o campeão. Na prática isso nem sempre vale: quem responde "é um Mago?" com Sim quase sempre responde "dano mágico?" com Sim também. Supor independência mesmo assim é o que torna o modelo **"ingênuo"** (*naive*).

Por que usar mesmo assim?

- É **rápido**: atualizar 173 probabilidades é uma multiplicação de vetores.
- É **interpretável**: dá para ver exatamente quanto cada resposta mexeu em cada campeão.
- **Funciona bem na prática**: o modelo pode errar o valor exato da probabilidade e mesmo assim acertar **quem** é o mais provável, que é o que importa para o palpite.

Como as respostas são do tipo sim/não, este é um **Bernoulli Naive Bayes** (Bernoulli é o nome da distribuição de probabilidade de um evento com dois resultados). O teste `test_bate_com_bernoulli_naive_bayes_do_scikit_learn` compara o nosso motor feito à mão com o `BernoulliNB` do scikit-learn e mostra que, no caso simples (mesma taxa de erro para todas as perguntas), as probabilidades são idênticas.

---

## 7. Entropia

A **entropia de Shannon** mede a **incerteza** de uma distribuição de probabilidades, em **bits**:

```text
H = − Σ p × log₂(p)        (soma sobre todos os campeões)
```

Intuição: **1 bit é a incerteza de uma moeda honesta**, ou seja, o que uma pergunta de sim/não perfeita consegue resolver.

| Situação | Entropia |
|:---|:-:|
| Certeza total (um campeão com 100%) | 0 bits |
| 90% / 10% entre dois campeões | 0,47 bits |
| Moeda: 50% / 50% | 1 bit |
| 4 campeões igualmente prováveis | 2 bits |
| 173 campeões igualmente prováveis | log₂(173) = **7,43 bits** |

Por isso **7,43 perguntas** é o mínimo teórico do jogo: cada pergunta resolve **no máximo** 1 bit. Na prática, a média fica em 11,3, porque nenhuma pergunta divide os campeões exatamente ao meio e porque o motor precisa de perguntas extras para se proteger de respostas erradas.

📍 **No código:** `entropia()` em `motor.py`. O `np.clip(p, 1e-15, 1.0)` evita calcular `log(0)`, que é infinito.

---

## 8. Ganho de informação

É o critério que escolhe a **próxima pergunta**. Para cada pergunta, o motor simula as duas respostas possíveis:

```text
ganho = H(agora) − [ P(Sim) × H(se responder Sim)  +  P(Não) × H(se responder Não) ]
```

Ou seja: **quanto de incerteza a pergunta elimina, em média**. A pergunta com maior ganho é a escolhida.

### Exemplo com 4 campeões igualmente prováveis (H = 2 bits)

| Pergunta | Divide em | H depois (média) | Ganho |
|:---|:-:|:-:|:-:|
| A: metade Sim, metade Não | 2 / 2 | ½ × 1 + ½ × 1 = 1,00 | **1,00 bit** |
| B: um Sim, três Não | 1 / 3 | ¼ × 0 + ¾ × 1,585 = 1,19 | 0,81 bit |
| C: todos Não | 0 / 4 | 2,00 | 0 bit |

A melhor pergunta é a que **divide a dúvida ao meio**. Por isso o jogo começa com "ataca à distância?" (0,805 bits) e não com "é do Vazio?": quase todo mundo responderia Não, e a resposta ensinaria pouco.

O ganho é recalculado **depois de cada resposta**: a melhor segunda pergunta depende do que já se sabe. Depois de "à distância: Sim" e "dano mágico: Não", sobram quase só atiradores, e aí "é uma personagem feminina?" passa a ser a mais útil.

📍 **No código:** `ganho_de_informacao()` em `motor.py` calcula o ganho das 83 perguntas de uma vez, com operações de matriz (sem nenhum `for`). O gráfico `02_ganho_primeira_pergunta.png` mostra o ganho de cada pergunta no início do jogo.

> O mesmo critério é usado pelas **árvores de decisão** com `criterion="entropy"`. A diferença é que a árvore escolhe a ordem das perguntas **uma vez só**, no treino; o motor recalcula a cada resposta, levando em conta a chance de erro.

---

## 9. Regressão logística

### O problema que ela resolve

Depois de cada resposta, o jogo precisa decidir: **"se eu chutar o favorito agora, vou acertar?"**. É uma classificação **binária** (sim ou não). A regressão logística responde com uma **probabilidade** entre 0 e 1.

### Como funciona

1. Faz uma **soma ponderada** dos atributos de entrada (como na regressão linear):

   ```text
   z = w₁·prob_max + w₂·margem + w₃·entropia + w₄·n_perguntas + b
   ```

2. Passa `z` pela **função sigmoide**, que "espreme" qualquer número para o intervalo de 0 a 1:

   ```text
   P(acerto) = 1 / (1 + e^(−z))
   ```

| z | sigmoide(z) |
|:-:|:-:|
| −2,2 | 0,10 |
| 0 | 0,50 |
| +2,2 | **0,90** ← limiar de chute do jogo |
| +5 | 0,99 |

Durante o treino, o algoritmo procura os pesos `w` e o intercepto `b` que fazem as probabilidades previstas ficarem o mais perto possível do que aconteceu nos exemplos (isso se chama **maximizar a verossimilhança**, ou minimizar a *log loss*).

### As entradas: o "estado" da partida

| Atributo | O que mede | Peso aprendido* |
|:---|:---|:-:|
| `prob_max` | chance do favorito | +0,48 |
| `margem` | distância entre o 1º e o 2º colocado | +0,57 |
| `entropia` | incerteza total, em bits | **−1,81** |
| `n_perguntas` | quantas perguntas já foram feitas | −0,13 |
| intercepto `b` | | +0,16 |

\* Pesos sobre os atributos **padronizados** (veja [seção 16](#16-padronização)), por isso dá para comparar os tamanhos.

Como ler os pesos:

- **Sinal positivo** aumenta a chance de acerto; **negativo** diminui. Faz sentido: favorito forte e bem à frente do segundo → mais chance; muita incerteza → menos chance.
- **Tamanho**: a entropia é o sinal mais forte. Ela resume a distribuição inteira, não só os dois primeiros colocados.
- `n_perguntas` negativo: com os outros sinais iguais, uma partida longa costuma ser uma partida com respostas contraditórias, em que é mais fácil errar.
- ⚠️ Cuidado: `prob_max`, `margem` e `entropia` são muito **correlacionados** (andam juntos). Nesse caso, o peso individual de cada um deve ser lido com cautela; o que importa é a combinação.

### "Regressão" que classifica?

O nome é histórico: o modelo faz uma regressão (uma conta linear) **dentro** da sigmoide. Mas a saída é usada para **classificar**: se `P(acerto) ≥ 0,90`, a decisão é "chutar".

📍 **No código:** `DecisorChute` e `treinar_decisor()` em `modelos.py`. O treino usa o scikit-learn, mas a previsão é feita "na mão" com NumPy (`probabilidade_acerto()`). Isso deixa as simulações muito mais rápidas e mostra que um modelo treinado é, no fim das contas, **uma fórmula com pesos**. O teste `test_conta_manual_bate_com_scikit_learn` garante que as duas contas dão o mesmo resultado. O gráfico `09_regressao_logistica.png` mostra a curva em S, a matriz de confusão e os pesos.

---

## 10. Regressão linear

### O problema que ela resolve

Mostrar uma barra de progresso: **"quantas perguntas ainda faltam?"**. A resposta é um número, então é um problema de **regressão**.

### Regressão linear simples (uma variável)

É a famosa **reta** `y = a·x + b`. Usando só a entropia como entrada, o modelo aprendeu:

```text
perguntas que faltam  ≈  1,61 × entropia − 0,16
```

| Entropia agora | Previsão |
|:-:|:-:|
| 7,43 bits (início) | ≈ 11,8 perguntas |
| 3 bits | ≈ 4,7 perguntas |
| 1 bit | ≈ 1,5 pergunta |

Interpretação: **cada bit de incerteza custa cerca de 1,6 pergunta**. Se as perguntas fossem perfeitas, custaria 1 pergunta por bit; o 0,6 extra é o "preço" de perguntas imperfeitas e de respostas erradas.

### Regressão linear múltipla (várias variáveis)

A mesma ideia com os 4 atributos do estado:

```text
faltam = −0,82·prob_max − 0,19·margem + 1,49·entropia + 0,004·n_perguntas + 0,55
```

O algoritmo encontra os pesos pelo método dos **mínimos quadrados**: os pesos que deixam a soma dos erros ao quadrado (previsto − real)² a menor possível.

### Resultado: o simples empatou com o complexo

| Modelo | R² no teste |
|:---|:-:|
| Simples (só entropia) | 0,456 |
| Múltipla (4 atributos) | 0,456 |
| Não linear (gradient boosting, só para comparação) | 0,440 |

Adicionar variáveis não ajudou, porque a entropia já carrega quase toda a informação útil. E um modelo não linear bem mais poderoso também não ajudou. Conclusão: os 54% que nenhum modelo explica **não dependem do estado atual**, mas das **respostas futuras**, que ainda não aconteceram. Isso é uma aleatoriedade natural do problema, não uma falha do modelo.

O jogo usa a regressão múltipla. Uma regressão linear pode prever números negativos, o que não faz sentido aqui ("faltam −1 perguntas"), por isso `EstimadorProgresso.prever()` limita a previsão em zero.

📍 **No código:** `EstimadorProgresso` e `treinar_estimador_progresso()` em `modelos.py`; gráfico `08_regressao_linear.png`.

---

## 11. Árvore de decisão

Uma árvore de decisão é uma sequência de perguntas em forma de fluxograma. No treino, ela escolhe em cada "nó" a pergunta com maior ganho de informação e divide os dados em dois galhos, até cada folha ter um campeão só.

- **Vantagem:** muito interpretável e rápida. Com respostas perfeitas, precisa de só **7,5 perguntas** em média (quase o mínimo teórico).
- **Desvantagem neste problema:** **não tolera erros**. Cada resposta escolhe um galho, sem volta. Uma única resposta errada leva ao campeão errado.

A árvore treinada aqui começa por **"é humano?"** (gráfico `10_arvore_decisao.png`), uma escolha diferente da do motor ("ataca à distância?"). A árvore não considera que perguntas de espécie são mais difíceis de responder do que perguntas de alcance; o motor considera, porque a taxa de erro de cada pergunta entra no cálculo do ganho.

📍 **No código:** `arvore.py` (`DecisionTreeClassifier(criterion="entropy")`).

---

## 12. Dados sintéticos e simulação

Para treinar a regressão logística precisamos de milhares de exemplos do tipo "neste estado, o palpite estava certo?". Não temos milhares de partidas reais. Solução: **simular jogadores**.

O `JogadorSimulado` (`simulador.py`) "pensa" em um campeão e responde cada pergunta consultando a matriz, mas:

- erra de propósito com a taxa do tipo da pergunta (3%, 7% ou 15%);
- responde "Não sei" em 5% das vezes;
- quando a planilha não sabe a resposta (0,5), responde qualquer coisa.

Cada campeão é jogado 6 vezes para gerar os dados de treino (`REPETICOES_TREINO`), o que dá 18.687 exemplos para a regressão logística e 12.856 para a regressão linear.

> ⚠️ **O grande cuidado com dados sintéticos:** o modelo aprende o comportamento do **simulador**. Se pessoas reais erram de um jeito diferente (por exemplo, sempre confundem as mesmas duas regiões), os modelos podem ficar otimistas demais. A única forma de saber é medir com partidas reais.

---

## 13. Treino, teste e overfitting

Avaliar um modelo com os mesmos dados que ele usou para aprender é como fazer uma prova com o gabarito na mão: a nota não diz nada. Por isso os dados são divididos:

- **Treino (75%)**: o modelo aprende com eles.
- **Teste (25%)**: ficam guardados e só são usados **no fim**, para medir o desempenho em dados que o modelo nunca viu.

**Overfitting** (sobreajuste) é quando o modelo "decora" os dados de treino em vez de aprender o padrão geral: vai muito bem no treino e mal no teste. Modelos simples, como as regressões deste projeto, com só 4 atributos e milhares de exemplos, têm pouco risco de overfitting. Mesmo assim, toda métrica relatada é **do conjunto de teste**.

📍 **No código:** `config.PROPORCAO_TESTE = 0.25` e `_dividir_treino_teste()` em `modelos.py`.

---

## 14. Vazamento de dados

**Vazamento de dados** (*data leakage*) é quando informação do teste "vaza" para o treino, deixando as métricas melhores do que a realidade.

Aqui existe uma armadilha: cada partida gera vários exemplos (um por pergunta), e exemplos da mesma partida são muito parecidos entre si (o estado da pergunta 8 é quase igual ao da pergunta 9). Se a divisão fosse feita **linha por linha**, partes da mesma partida iriam para o treino e para o teste, e o modelo seria testado em algo que praticamente já viu.

A solução é dividir **por partida**: com `GroupShuffleSplit(groups=partida)`, cada partida inteira fica **ou** no treino **ou** no teste.

---

## 15. Validação cruzada

Uma única divisão treino/teste pode dar sorte (ou azar). A **validação cruzada** (*cross-validation*) repete o processo várias vezes:

```text
Treino dividido em 5 partes:   [1] [2] [3] [4] [5]
Rodada 1: treina em 2-5, testa em 1
Rodada 2: treina em 1,3-5, testa em 2
...
Rodada 5: treina em 1-4, testa em 5
```

Se as 5 notas forem parecidas, o desempenho é **estável**. Na regressão logística, o ROC AUC das 5 rodadas ficou entre **0,935 e 0,956**: estável.

📍 **No código:** `cross_val_score(..., cv=GroupKFold(n_splits=5))` em `treinar_decisor()`. É `GroupKFold`, e não `KFold`, pelo mesmo motivo da seção anterior: as partidas não podem ser quebradas entre treino e teste.

---

## 16. Padronização

Os atributos do estado têm escalas muito diferentes: `prob_max` vai de 0 a 1 e `n_perguntas` vai de 0 a 25. Sem tratamento, os pesos ficam impossíveis de comparar e o treino pode ficar instável.

A **padronização** (`StandardScaler`) transforma cada coluna para ter **média 0 e desvio padrão 1**:

```text
x_padronizado = (x − média) / desvio_padrão
```

Ela é colocada junto com o modelo em um **Pipeline** (`make_pipeline(StandardScaler(), LogisticRegression())`). Assim, a média e o desvio são calculados **só com os dados de treino** e aplicados igualzinho no teste e no jogo. Calcular a média usando também os dados de teste seria outro tipo de vazamento.

---

## 17. Métricas de classificação

Todas calculadas para a regressão logística, no conjunto de teste, com o limiar de 0,90 que o jogo usa.

### Matriz de confusão

Conta os 4 resultados possíveis de uma decisão sim/não:

| | Previu "não chutar" | Previu "chutar" |
|:---|:-:|:-:|
| **Na verdade erraria** | 2.098 ✔ (verdadeiro negativo) | **39** ✘ (falso positivo) |
| **Na verdade acertaria** | **750** ✘ (falso negativo) | 1.735 ✔ (verdadeiro positivo) |

Os dois tipos de erro têm **custos diferentes** no jogo:

- **Falso positivo** (chutou e errou): ruim, o jogador perde a paciência.
- **Falso negativo** (podia ter chutado e não chutou): só custa mais uma pergunta.

Por isso o limiar é alto (0,90): preferimos poucos falsos positivos, mesmo com mais falsos negativos.

### As métricas

| Métrica | Fórmula | Valor | Em palavras |
|:---|:---|:-:|:---|
| **Acurácia** | acertos / total | 82,9% | De todas as decisões, quantas estavam certas. |
| **Precisão** | VP / (VP + FP) | **97,8%** | Quando decidiu chutar, quantas vezes acertaria. |
| **Revocação** (*recall*) | VP / (VP + FN) | 69,8% | Das vezes em que daria para acertar, em quantas ele chutou. |
| **F1** | média harmônica de precisão e revocação | 81,5% | Um número só que equilibra as duas. |
| **ROC AUC** | área sob a curva ROC | **0,946** | Ver abaixo. |

**ROC AUC**, de forma simples: pegue ao acaso um momento em que o chute acertaria e outro em que erraria. O AUC é a chance de o modelo dar uma confiança **maior** ao primeiro. 0,5 seria chutar na sorte; 1,0 seria perfeito. A vantagem do AUC é **não depender do limiar** escolhido.

> **Acurácia pode enganar.** Se 95% dos exemplos fossem "erraria", um modelo que sempre diz "não chute" teria 95% de acurácia e seria inútil. Aqui as classes estão equilibradas (52% de positivos), mas é por isso que olhamos várias métricas.

---

## 18. Métricas de regressão

Para a regressão linear ("quantas perguntas faltam?"), no conjunto de teste:

| Métrica | O que mede | Linha de base (média) | Regressão linear |
|:---|:---|:-:|:-:|
| **MAE** (erro absoluto médio) | em média, a previsão erra por quantas perguntas | 3,75 | **2,65** |
| **RMSE** (raiz do erro quadrático médio) | parecido com o MAE, mas pune mais os erros grandes | 4,73 | **3,48** |
| **R²** (coeficiente de determinação) | quanto da variação o modelo explica (0 = nada, 1 = tudo) | 0,00 | **0,46** |

Lendo: a barra de progresso erra, em média, por **2,6 perguntas**. É bom o bastante para uma barra de progresso ("faltam umas 5"), mas não para uma promessa exata.

O R² é 0 para a linha de base por definição: prever sempre a média não explica nada. Um R² **negativo** significaria um modelo pior do que prever a média.

---

## 19. Calibração

Um modelo é **bem calibrado** quando suas probabilidades significam o que dizem: das vezes em que ele diz "80% de chance", ele acerta cerca de 80%.

Para medir, agrupamos as previsões em faixas (0–10%, 10–20%, ...) e comparamos a **confiança média** de cada faixa com a **taxa de acerto real**. Em um gráfico, um modelo perfeito fica em cima da diagonal (`07_calibracao.png`).

O **ECE** (*Expected Calibration Error*) resume isso em um número: a distância média entre confiança e acerto, ponderada pelo número de exemplos em cada faixa. Quanto menor, melhor.

| Fonte da confiança | ECE |
|:---|:-:|
| Probabilidade do favorito, direto do Naive Bayes | **0,8%** |
| Regressão logística | 2,3% |

**Resultado surpreendente, e importante:** a probabilidade do próprio Naive Bayes já veio **muito bem calibrada**, melhor até do que a regressão logística. O motivo: o jogador simulado erra **exatamente** do jeito que o motor supõe (mesmas taxas de erro, respostas independentes). Com pessoas reais, que erram de formas correlacionadas, é de se esperar que a probabilidade "crua" fique otimista demais, e aí uma camada de calibração treinada com partidas **reais** faria muito mais diferença. Os detalhes estão em [05 · Resultados](05-resultados.md#8-calibração-surpresa-o-naive-bayes-já-vem-calibrado).

---

## 20. Limiar de decisão

Um modelo de classificação devolve uma probabilidade; a **decisão** depende de um **limiar** (*threshold*). O padrão de muitas bibliotecas é 0,5, mas o limiar certo depende do custo de cada erro.

Neste jogo, o limiar controla uma **troca** (*trade-off*):

- Limiar **baixo** (0,60): chuta cedo, com menos perguntas, e erra mais.
- Limiar **alto** (0,95): chuta tarde, com mais perguntas, e erra menos.

| Limiar | Acerto | Perguntas em média |
|:-:|:-:|:-:|
| 0,60 | 80,0% | 9,6 |
| 0,80 | 88,1% | 10,5 |
| **0,90** (usado) | **92,7%** | **11,3** |
| 0,95 | 95,2% | 12,9 |

O valor 0,90 foi escolhido olhando essa curva (`06_curva_limiar.png`): acima dele, cada ponto de acerto custa cada vez mais perguntas.

📍 **No código:** `config.LIMIAR_CHUTE` e `Partida.deve_chutar()`.

---

## 21. Linha de base

Um número sozinho não diz nada: "92,7% de acerto" é bom? Depende de **comparado com o quê**. Uma **linha de base** (*baseline*) é uma solução simples que o modelo precisa superar para justificar sua complexidade.

| Para avaliar... | Linha de base usada | Resultado |
|:---|:---|:---|
| o motor inteiro | Árvore de decisão (a v1 do projeto) | 92,7% contra 40,1% de acerto |
| a escolha por ganho de informação | perguntas escolhidas ao acaso | 11,3 contra 24,3 perguntas |
| a regressão linear | prever sempre a média | MAE 2,65 contra 3,75 |
| a regressão logística | usar só a probabilidade do favorito | ganho pequeno (veja [05 · Resultados](05-resultados.md)) |

---

## 22. Reprodutibilidade

Simulações usam números aleatórios. Sem cuidado, cada execução daria um resultado um pouco diferente e ninguém conseguiria conferir os números da documentação.

Todo gerador aleatório do projeto nasce de uma **semente** fixa (`config.SEMENTE = 42`): `np.random.default_rng(config.SEMENTE)`. Mesma semente, mesma sequência de números, mesmos resultados. Rodar `python main.py tudo` duas vezes gera arquivos `.json` **idênticos**, byte a byte.

---

## 23. Visualização de dados

Os 10 gráficos (`graficos.py`, Matplotlib) seguem algumas regras de boa visualização:

| Regra | Por quê | Exemplo no projeto |
|:---|:---|:---|
| **O tipo de gráfico segue a pergunta** | Comparar tamanhos → barras; ver evolução → linhas; ver relação entre dois números → dispersão. | Ganho por pergunta = barras (02); probabilidade ao longo da partida = linhas (03); regressão = dispersão + reta (08). |
| **A cor tem um significado fixo** | O leitor aprende uma vez e reconhece em todos os gráficos. | Azul = motor bayesiano, laranja = árvore, verde-água = perguntas aleatórias. Vermelho só para "negativo" (erros, pesos negativos). |
| **No máximo 3 séries por gráfico** | Mais do que isso vira espaguete. | A partida de exemplo mostra só a Jinx e os dois rivais que mais a ameaçaram, não os 173 campeões. |
| **Um eixo Y por gráfico** | Dois eixos com escalas diferentes no mesmo gráfico permitem "fabricar" qualquer correlação. | "Acerto" e "perguntas" ficam em painéis separados lado a lado (04). |
| **Rótulos seletivos, nunca um número em cada ponto** | Números demais escondem o padrão. | Só o valor final de cada linha é escrito (04); o resto se lê pelo eixo. |
| **Grade e eixos discretos** | O destaque é o dado, não a moldura. | Grade cinza-clara, sem bordas superior e direita. |
| **Título que diz a conclusão** | O leitor sabe o que procurar antes de olhar. | Os subtítulos explicam como ler cada gráfico. |

---

**Anterior:** [02 · Dados](02-dados.md) · **Próximo:** [04 · Código](04-codigo.md)
