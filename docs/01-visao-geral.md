# 01 · Visão geral

> **Para quem é este documento:** para quem quer entender o projeto como um todo antes de mergulhar no código. Os conceitos citados aqui (Bayes, entropia, regressão...) são explicados com calma em [03 · Conceitos](03-conceitos.md).

---

## 1. O problema

O jogo é simples: você pensa em um campeão de League of Legends e o computador faz perguntas de sim/não até adivinhar. O desafio técnico tem três partes:

1. **Adivinhar certo**, mesmo quando a pessoa responde algo errado ("ela é de Zaun ou de Piltover mesmo?").
2. **Usar o mínimo de perguntas**. Com 173 campeões, o mínimo teórico é log₂(173) ≈ **7,4 perguntas** (cada pergunta de sim/não perfeita corta as opções pela metade, e 2⁷ = 128 < 173 < 256 = 2⁸).
3. **Saber a hora de parar**: chutar cedo demais faz errar; tarde demais deixa o jogo chato.

### Por que não usar só uma Árvore de Decisão?

A versão 1 do projeto (em `legado/`) usava uma Árvore de Decisão. Ela é ótima quando as respostas são perfeitas: neste projeto, a árvore separa os 173 campeões com **7,5 perguntas em média**, quase o mínimo teórico.

O problema é que **pessoas erram**. Na árvore, cada resposta escolhe um galho e não há volta: uma única resposta errada leva ao campeão errado. Com um jogador simulado que erra como uma pessoa, a árvore acerta só **40%** das vezes.

A solução desta versão é tratar cada resposta como **evidência**, e não como certeza. É isso que o motor bayesiano faz: uma resposta errada só diminui um pouco a chance do campeão certo, que se recupera com as respostas seguintes. Resultado: **92,7% de acerto** no primeiro palpite, com 11,3 perguntas em média.

---

## 2. Os cinco modelos e o papel de cada um

| # | Modelo | Pergunta que responde | Tipo de problema | Onde está |
|:-:|:---|:---|:---|:---|
| 1 | **Naive Bayes** | "Qual a chance de ser cada campeão?" | Classificação (173 classes) | `motor.py` |
| 2 | **Ganho de informação** | "Qual pergunta fazer agora?" | Critério de escolha (o mesmo das árvores) | `motor.py` |
| 3 | **Regressão Logística** | "Se eu chutar agora, acerto?" | Classificação binária | `modelos.py` |
| 4 | **Regressão Linear** | "Quantas perguntas ainda faltam?" | Regressão | `modelos.py` |
| 5 | **Árvore de Decisão** | (comparação) | Classificação | `arvore.py` |

Repare como o projeto usa **classificação e regressão** em papéis diferentes:

- **Classificação** = prever uma **categoria**. "Qual campeão?" (uma entre 173) e "vou acertar?" (sim ou não).
- **Regressão** = prever um **número**. "Quantas perguntas faltam?" (3,2? 7,8?).

> A Regressão Logística tem "regressão" no nome, mas é usada para **classificação**: ela calcula uma probabilidade entre 0 e 1 e, com um limite (limiar), vira uma decisão sim/não. Isso confunde muita gente, e está explicado em [03 · Conceitos](03-conceitos.md#9-regressão-logística).

---

## 3. Arquitetura

O código é um **pipeline**: cada etapa recebe o resultado da anterior. Cada arquivo de `akinator/` cuida de uma etapa só.

```mermaid
flowchart LR
    A[campeoes_pt.csv<br/>complemento_manual.csv] --> B[dados.py<br/>carregar e limpar]
    B --> C[perguntas.py<br/>matriz 173 × 83]
    C --> D[motor.py<br/>Naive Bayes +<br/>ganho de informação]
    D --> E[simulador.py<br/>jogadores simulados]
    E --> F[modelos.py<br/>regressão logística<br/>regressão linear]
    F -->|modelos .joblib| D
    D --> G[cli.py<br/>jogo no terminal]
    E --> H[avaliacao.py<br/>experimentos]
    H --> I[graficos.py<br/>10 gráficos]
```

Pontos importantes da arquitetura:

- **O motor não sabe nada sobre o terminal.** `motor.py` não tem nenhum `print` nem `input`. Quem conversa com o usuário é o `cli.py`. Por isso, trocar o terminal por um site é só escrever outra interface que use o mesmo motor (veja [06 · Front-end](06-frontend.md)).
- **Motor e Partida são separados.** O `MotorAkinator` guarda o conhecimento fixo (a matriz, os modelos). A `Partida` guarda só o que muda durante o jogo (as respostas). Um motor pode atender várias partidas ao mesmo tempo, como um site com vários jogadores.
- **Tudo que é configurável fica em `config.py`**: taxas de erro, limiar de chute, número máximo de perguntas, sementes aleatórias.

---

## 4. Uma partida por dentro

Veja o que acontece, passo a passo, quando você joga. O exemplo é uma partida pensando na **Jinx**: é a mesma do gráfico `03_partida_exemplo.png`, e dá para repeti-la no terminal respondendo `s, n, s, n, n, s, n, s`.

### Passo 0: todo mundo empatado

No início, cada campeão tem chance de 1/173 ≈ 0,6%. A incerteza é máxima: **7,43 bits**.

### Passo 1: escolher a pergunta

O motor calcula, para **cada uma das 83 perguntas**, quanto ela reduziria a incerteza em média (o **ganho de informação**). A melhor é:

> *"Seu campeão ataca à distância?"* → elimina **0,805 bits** em média.

Ela vence porque divide os campeões quase ao meio. Uma pergunta como "é do Vazio?" quase sempre recebe "Não" e por isso ensina pouco.

### Passo 2: atualizar as probabilidades (Teorema de Bayes)

Você responde **Sim**. Para cada campeão, o motor pergunta: "se fosse ele, qual a chance de a pessoa responder Sim?"

- Campeão à distância (como a Jinx): 97% (a pergunta é objetiva, com 3% de erro esperado).
- Campeão corpo a corpo (como o Darius): 3% (só se a pessoa se enganou).

Cada probabilidade é multiplicada por esse valor e depois tudo é dividido pela soma, para voltar a somar 100%. Os campeões corpo a corpo **não são eliminados**: só ficam muito menos prováveis.

### Passo 3: já dá para chutar?

O motor resume a partida em 4 números (o **estado**): a chance do favorito, a distância para o segundo colocado, a incerteza (entropia) e quantas perguntas já foram feitas. A **regressão logística** recebe esse estado e responde: "qual a chance de o palpite atual estar certo?". Se for **90% ou mais**, ele chuta.

Ao mesmo tempo, a **regressão linear** recebe o mesmo estado e estima quantas perguntas ainda faltam, o que alimenta a barra de progresso.

### Passos seguintes

O ciclo se repete. Na partida da Jinx:

| # | Pergunta | Resposta | Incerteza depois | Chance da Jinx |
|:-:|:---|:-:|:-:|:-:|
| 1 | Ataca à distância? | Sim | 6,59 bits | 1,2% |
| 2 | Dano principal é mágico? | Não | 5,63 bits | 2,9% |
| 3 | É uma personagem feminina? | Sim | 4,78 bits | 5,9% |
| 4 | Lançado antes de 2013? | Não | 4,08 bits | 10,0% |
| 5 | É recente (2019 para cá)? | Não | 3,68 bits | 17,2% |
| 6 | É humano? | Sim | 3,27 bits | 32,0% |
| 7 | É um Assassino? | Não | 3,16 bits | 50,7% |
| 8 | É de Zaun? | Sim | 0,96 bits | **87,2%** |

Depois da 8ª resposta, a regressão logística estima **91%** de chance de acerto, acima do limiar de 90%. O motor chuta **Jinx** e acerta.

### E se o palpite estiver errado?

O campeão rejeitado recebe probabilidade zero e o jogo continua perguntando. São até **3 palpites**. Se todos falharem, o jogo pergunta em quem você pensou e mostra quais respostas suas não bateram com a base de dados. Isso ajuda a descobrir se o erro foi da pessoa ou da planilha.

---

## 5. De onde vêm os dados de treino?

As regressões precisam de exemplos para aprender ("neste estado, o chute acertou?"). Como não temos milhares de pessoas jogando, o projeto cria **jogadores simulados**: um programa que "pensa" em um campeão, responde consultando a planilha e erra de propósito de vez em quando, nas mesmas taxas que esperamos de uma pessoa.

Isso se chama **dados sintéticos**. É uma técnica real e muito usada, mas tem um custo: os modelos aprendem o comportamento do **simulador**, não necessariamente o de pessoas reais. Essa limitação está discutida em [05 · Resultados](05-resultados.md#limitações).

---

## 6. Decisões de projeto (e por quê)

| Decisão | Motivo |
|:---|:---|
| Naive Bayes **feito à mão** com NumPy, em vez do `BernoulliNB` do scikit-learn | Precisamos atualizar as probabilidades uma resposta por vez, aceitar respostas "Provavelmente sim" (0,75) e usar uma taxa de erro diferente por pergunta. Um teste (`test_bate_com_bernoulli_naive_bayes_do_scikit_learn`) prova que, no caso simples, o resultado é idêntico ao da biblioteca. |
| Taxas de erro **por tipo de pergunta** | "Ataca à distância?" quase ninguém erra; "tem muita mobilidade?" depende de opinião. Confiar igualmente nas duas seria um erro. |
| Regressão logística para decidir o chute | A probabilidade do favorito sozinha não diz tudo: "60% com o segundo colocado em 35%" é diferente de "60% com o segundo em 2%". A logística combina vários sinais. Nos experimentos, o ganho foi pequeno (veja [05 · Resultados](05-resultados.md)). |
| Regressão **linear** para o progresso, e não um modelo mais complexo | Testamos um modelo não linear (gradient boosting) e ele **não foi melhor** (R² 0,44 contra 0,46). Quando o simples empata com o complexo, fica o simples: é mais rápido e mais fácil de explicar. |
| Sementes aleatórias fixas | Rodar `python main.py tudo` duas vezes gera exatamente os mesmos números. Sem isso, ninguém consegue conferir os resultados. |
| Divisão treino/teste **por partida** | Os estados de uma mesma partida são muito parecidos. Se parte fosse para o treino e parte para o teste, o modelo seria testado em algo que já viu (vazamento de dados). |

---

**Próximo:** [02 · Dados](02-dados.md): de onde vêm as 83 perguntas.
