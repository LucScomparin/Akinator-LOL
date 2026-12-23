# 05 · Resultados

> **De onde vêm os números:** `python main.py tudo` treina os modelos (`relatorios/metricas_treino.json`), roda os experimentos (`relatorios/avaliacao.json`) e gera os gráficos (`relatorios/graficos/`). Todas as sementes são fixas: rodar de novo dá **exatamente** os mesmos números. O processo todo leva cerca de 40 segundos.
>
> **Importante:** todas as avaliações usam **jogadores simulados** (veja [03 · Conceitos](03-conceitos.md#12-dados-sintéticos-e-simulação)). Elas medem bem a comparação **entre estratégias**, mas não garantem o mesmo desempenho com pessoas reais.

---

## 1. Resumo

| Pergunta | Resposta curta |
|:---|:---|
| O motor acerta? | **92,7%** no 1º palpite e **98,8%** com até 3 palpites, com um jogador que erra como uma pessoa. |
| Com quantas perguntas? | **11,3** em média (mediana 10). O mínimo teórico é 7,4. |
| É melhor que a árvore de decisão (v1)? | Muito: a árvore acerta só **40,1%** com o mesmo jogador. |
| Escolher a pergunta pelo ganho de informação importa? | Sim: perguntando ao acaso, são **24,3** perguntas para **52,6%** de acerto. |
| A regressão logística ajuda a decidir o chute? | **Um pouco**: cerca de 2 pontos percentuais a mais de acerto com o mesmo número de perguntas, na faixa de limiar usada. |
| A regressão linear prevê bem quantas perguntas faltam? | **Razoavelmente**: erra 2,6 perguntas em média (R² 0,46), contra 3,75 de quem chuta sempre a média. |
| As probabilidades são confiáveis? | Sim, e a surpresa é que as do próprio Naive Bayes estão **mais** bem calibradas que as da regressão logística. |

---

## 2. Os dados

![Visão geral dos dados](../relatorios/graficos/01_visao_geral_dados.png)

**Como ler:** três gráficos de barras horizontais (classe e região) e verticais (ano). Barras ordenadas do maior para o menor facilitam a comparação.

**O que mostra:**
- **Lutador** é a classe mais comum (50 campeões); **Íonia** é a região com mais campeões (23), seguida de campeões **sem afiliação** (21).
- **42 campeões** são do lançamento do jogo (2009); depois de 2013, o ritmo cai para cerca de 5 por ano.

**Por que importa para o modelo:** perguntas sobre grupos **grandes** dividem melhor os campeões. "É de Íonia?" (23 de 173) ensina mais do que "é do Monte Targon?" (7 de 173). É o que o próximo gráfico mede.

---

## 3. Qual a melhor primeira pergunta?

![Ganho de informação da primeira pergunta](../relatorios/graficos/02_ganho_primeira_pergunta.png)

**Como ler:** cada barra é uma pergunta; o comprimento é o ganho de informação (em bits) se ela for a primeira. O máximo possível é 1 bit.

**O que mostra:** as melhores perguntas são as que dividem os campeões perto da metade **e** são fáceis de responder:

| Pergunta | Ganho |
|:---|:-:|
| Ataca à distância? | 0,805 bits |
| Dano principal é mágico? | 0,802 bits |
| É uma personagem feminina? | 0,757 bits |
| É um Mago? | 0,625 bits |
| Lançado antes de 2013? | 0,598 bits |
| É humano? | 0,593 bits |

Nenhuma chega a 1 bit por dois motivos: nenhuma divide os 173 campeões exatamente ao meio, e o motor **desconta a chance de a resposta estar errada**.

Esse desconto tem uma fórmula simples. Uma pergunta que divide os campeões perfeitamente ao meio, mas que a pessoa erra com chance `ε`, vale no máximo `1 − H(ε)` bits, em que `H(ε)` é a entropia de uma "moeda viciada" com chance `ε`:

| Tipo da pergunta | Erro `ε` | Ganho máximo possível |
|:---|:-:|:-:|
| Objetiva | 3% | 0,81 bit |
| Conhecimento | 7% | 0,63 bit |
| Subjetiva | 15% | 0,39 bit |

Isso explica por que "ataca à distância?" (objetiva, 83 × 90 campeões) vence "é humano?" (conhecimento, 84 × 89): as duas dividem os campeões quase ao meio, mas a segunda é mais fácil de errar. Também explica por que as perguntas subjetivas quase nunca aparecem no começo da partida.

---

## 4. Uma partida por dentro

![Partida de exemplo](../relatorios/graficos/03_partida_exemplo.png)

**Como ler:** em cima, a probabilidade da Jinx (azul) e dos dois rivais que mais a ameaçaram, a cada resposta. Embaixo, a incerteza total (entropia) da partida.

**O que mostra:**
- Nas primeiras perguntas, a Jinx e os rivais sobem **juntos** (linhas sobrepostas): as respostas ainda não os diferenciam.
- A entropia cai rápido nas 4 primeiras perguntas (0,7 a 0,95 bit cada), desacelera nas seguintes (0,1 a 0,4 bit) e despenca na última: "é de Zaun?" derruba a incerteza de 3,2 para 1,0 bit de uma vez, porque entre os candidatos restantes só a Jinx era de Zaun.
- O motor chutou com **8 perguntas** e 91% de confiança. A tabela passo a passo está em [01 · Visão geral](01-visao-geral.md#passos-seguintes).

---

## 5. Robustez: e se o jogador errar?

![Comparação com ruído](../relatorios/graficos/04_comparacao_ruido.png)

**Como ler:** o eixo X é a chance de o jogador errar **cada** resposta (de 0% a 25%). Esquerda: acerto. Direita: perguntas usadas. Cada cor é uma estratégia.

| Erro do jogador | Motor bayesiano | Árvore de decisão | Motor com perguntas aleatórias |
|:-:|:-:|:-:|:-:|
| 0% | **100%** · 8,6 perguntas | 95,4% · 7,5 | 85,7% · 23,7 |
| 5% | **93,1%** · 10,6 | 63,6% · 7,5 | |
| 10% | **79,4%** · 12,4 | 47,2% · 7,5 | |
| 15% | **62,4%** · 13,9 | 30,6% · 7,5 | |
| 20% | **41,2%** · 13,7 | 17,9% · 7,5 | |
| 25% | **24,7%** · 13,9 | 13,1% · 7,5 | 13,7% · 24,5 |

**O que mostra:**
- **Sem erros**, a árvore usa menos perguntas (7,5 contra 8,6) e acerta 95%. Ela é quase ótima quando o mundo é perfeito.
- **Com qualquer erro**, a árvore desaba: com 5% de erro já cai para 64%. Ela continua fazendo 7,5 perguntas porque não percebe que algo deu errado.
- O motor **reage** aos erros: quando as respostas se contradizem, a confiança não sobe e ele faz mais perguntas antes de chutar (de 8,6 para ~14).
- Escolher perguntas **ao acaso** custa quase 3 vezes mais perguntas. O ganho de informação é o que torna o jogo curto.
- Com 20–25% de erro em **toda** resposta, nenhuma estratégia funciona bem. Isso equivale a errar 1 a cada 4 ou 5 perguntas, inclusive as objetivas.

> Por que a árvore acerta 95,4% (e não 100%) sem erros? Alguns campeões têm dados desconhecidos (0,5) na planilha; nesses casos o jogador simulado responde qualquer coisa, e a árvore não tem como se recuperar.

---

## 6. O cenário realista

O jogador "realista" erra conforme o tipo da pergunta (3% / 7% / 15%) e responde "Não sei" em 5% das vezes. São 519 partidas por estratégia (3 por campeão).

![Distribuição de perguntas](../relatorios/graficos/05_distribuicao_perguntas.png)

**Como ler:** um histograma. Cada barra mostra que fração das partidas usou aquele número de perguntas. A linha vertical marca o mínimo teórico.

| Estratégia | Acerto | Perguntas (média · mediana · máximo) |
|:---|:-:|:-:|
| Motor, 1 palpite | **92,7%** | 11,3 · 10 · 25 |
| Motor, até 3 palpites | **98,8%** | 11,7 · 10 · 25 |
| Motor com perguntas aleatórias | 52,6% | 24,3 · 25 · 25 |
| Árvore de decisão | 40,1% | 7,6 · 8 · 8 |

**O que mostra:** 71% das partidas do motor terminam entre 8 e 13 perguntas. Há uma "cauda" à direita: partidas difíceis, com respostas contraditórias, e 4% delas chegam ao limite de 25 perguntas. A árvore termina sempre com 7 ou 8 perguntas: rápida, mas errando a maioria.

---

## 7. Quando chutar: o limiar

![Curva do limiar](../relatorios/graficos/06_curva_limiar.png)

**Como ler:** cada ponto é um limiar de confiança (0,60 a 0,95). O eixo X mostra quantas perguntas o jogo usou; o eixo Y, quanto acertou. **Mais para cima e para a esquerda é melhor.** Duas regras de chute são comparadas:

- **azul**: confiança vinda da **regressão logística** (o que o jogo usa);
- **laranja**: confiança = probabilidade do favorito, direto do Naive Bayes, **sem modelo extra**.

**O que mostra:**
- A **troca** entre certeza e rapidez: subir o limiar de 0,60 para 0,95 aumenta o acerto de 80% para 95%, ao custo de ~3 perguntas a mais.
- A partir de 0,90, cada ponto de acerto custa cada vez mais perguntas. Por isso o jogo usa **0,90**.
- **Logística × probabilidade do favorito:** com cerca de 11,3 perguntas, a logística acerta 92,7% e a regra simples fica perto de 90–91%. Nos limiares baixos, elas se cruzam. **O ganho da regressão logística existe, mas é pequeno.**

---

## 8. Calibração: surpresa, o Naive Bayes já vem calibrado

![Calibração](../relatorios/graficos/07_calibracao.png)

**Como ler:** as previsões são agrupadas em faixas de confiança (0–10%, 10–20%, ...). O eixo X é a confiança média da faixa; o eixo Y, quantas vezes o palpite estava realmente certo. Um modelo perfeito fica **em cima da diagonal**. Os dados são partidas novas, que nenhum modelo viu no treino.

| Fonte da confiança | ECE (erro médio de calibração) |
|:---|:-:|
| Probabilidade bayesiana bruta (favorito) | **0,8%** |
| Regressão logística | 2,3% |

**O que mostra:** as duas fontes são bem calibradas, mas a probabilidade "crua" do Naive Bayes é **ainda melhor**. Quando ela diz 85%, o palpite acerta 89% das vezes; quando diz 98%, acerta 98%.

**Por que isso acontece, e por que é importante entender:** o jogador simulado erra **exatamente do jeito que o motor supõe** (mesmas taxas de erro, cada resposta independente da outra). Nesse mundo ideal, o Teorema de Bayes dá probabilidades corretas por construção. A regressão logística, que tenta aprender a confiança a partir de 4 números resumidos, só consegue empatar ou perder um pouco.

**O que esperar com pessoas reais:** pessoas erram de forma **correlacionada** (quem confunde Zaun com Piltover tende a errar todas as perguntas ligadas a isso, e não uma ao acaso). Aí a suposição "ingênua" do Naive Bayes deixa de valer e sua probabilidade tende a ficar **otimista demais**. Nesse cenário, uma regressão logística **treinada com partidas reais** é exatamente a ferramenta certa para corrigir a confiança. O projeto já tem a estrutura pronta para isso; falta coletar partidas reais.

> Uma nota de honestidade: no início do desenvolvimento, a hipótese era que a probabilidade bruta seria otimista demais e que a regressão logística corrigiria isso. O experimento mostrou o contrário **com dados simulados**. A documentação registra o resultado como ele é.

---

## 9. Regressão linear: quantas perguntas faltam?

![Regressão linear](../relatorios/graficos/08_regressao_linear.png)

**Como ler:**
- **Esquerda:** cada ponto azul-claro é um momento de uma partida (entropia naquele momento × quantas perguntas ainda vieram). Os pontos verdes são a média real por faixa de entropia; a reta laranja é a regressão linear simples.
- **Direita:** histograma dos erros (previsto − real) da regressão múltipla.

**Métricas no conjunto de teste:**

| Modelo | MAE | RMSE | R² |
|:---|:-:|:-:|:-:|
| Sempre prever a média (linha de base) | 3,75 | 4,73 | 0,00 |
| Linear simples (só entropia) | 2,66 | 3,48 | 0,456 |
| **Linear múltipla (usada no jogo)** | **2,65** | **3,48** | **0,456** |
| Não linear (gradient boosting, só referência) | 2,65 | 3,53 | 0,440 |

**O que mostra:**
- A **relação é linear**: os pontos verdes seguem a reta de perto. Cada bit de incerteza custa cerca de **1,6 pergunta**.
- O **espalhamento é grande**: com a mesma entropia, uma partida pode terminar em 2 ou em 15 perguntas, dependendo das respostas que ainda virão. Por isso o R² fica em 0,46, e nem um modelo não linear consegue melhorar.
- Os erros são **assimétricos** (direita): na maioria das vezes, o modelo superestima um pouco (erro de 0 a +4, "achou que faltava mais"); de vez em quando, subestima muito (cauda até −15): são as partidas difíceis, com respostas contraditórias, que se arrastam até o limite.
- Nas partidas novas usadas no gráfico, o R² ficou em 0,40 e o erro médio em 2,9, um pouco abaixo do conjunto de teste. É variação natural entre amostras. Conclusão prática: espere um erro de **2,5 a 3 perguntas**, suficiente para uma barra de progresso ("faltam umas 5"), não para uma promessa.

---

## 10. Regressão logística: já posso chutar?

![Regressão logística](../relatorios/graficos/09_regressao_logistica.png)

**Como ler:**
- **Esquerda:** a curva em S (sigmoide). O eixo X é o valor `z` (a soma ponderada dos 4 atributos); o eixo Y, a probabilidade de acerto. Os pontos azuis mostram a taxa de acerto real em cada faixa de `z`, medida em partidas simuladas novas. A linha horizontal cinza é o limiar de 0,90.
- **Meio:** matriz de confusão no limiar 0,90.
- **Direita:** os pesos aprendidos (azuis, para a direita, aumentam a chance de acerto; vermelhos, para a esquerda, diminuem).

**Métricas no conjunto de teste (4.622 exemplos, limiar 0,90):**

| Métrica | Valor |
|:---|:-:|
| Precisão | **97,8%** |
| Revocação | 69,8% |
| Acurácia | 82,9% |
| F1 | 81,5% |
| ROC AUC | **0,946** |
| ROC AUC na validação cruzada (5 rodadas) | 0,935 a 0,956 |

**O que mostra:**
- **Precisão alta, revocação moderada**, de propósito: com limiar 0,90, quando o modelo manda chutar, quase sempre acerta (só 39 falsos positivos em 4.622). O custo são 750 vezes em que daria para chutar e ele preferiu perguntar mais uma vez.
- A **entropia** é o atributo com mais peso (−1,81, padronizado): incerteza alta derruba a confiança.
- A validação cruzada variou pouco (0,935–0,956): o desempenho é **estável**, não sorte de uma divisão específica.

---

## 11. A árvore de decisão por dentro

![Árvore de decisão](../relatorios/graficos/10_arvore_decisao.png)

**Como ler:** os 3 primeiros níveis da árvore treinada. Cada caixa azul é uma pergunta, com o número de campeões que chegam até ela; as caixas cinza no fim são galhos que continuam para baixo.

**O que mostra:**
- A árvore começa por **"é humano?"** (84 sim × 89 não), e não por "ataca à distância?" como o motor. Ela só olha como os dados se dividem; não sabe que perguntas de espécie são mais difíceis de responder do que perguntas de alcance. O motor sabe, porque a taxa de erro entra no cálculo do ganho (seção 3).
- A árvore completa tem **profundidade 8** e **173 folhas** (uma por campeão). Com respostas perfeitas, são 7,5 perguntas em média: só 0,1 acima do mínimo teórico.

---

## Limitações

Um bom relatório diz também o que **não** sabe:

1. **Dados simulados.** Todos os modelos foram treinados e avaliados com jogadores simulados. O simulador segue as mesmas suposições do motor (taxas de erro, independência), o que favorece o motor e explica a calibração quase perfeita. Com pessoas reais, os números devem ser piores.
2. **Taxas de erro supostas.** 3%, 7% e 15% são estimativas razoáveis, não medições.
3. **Complemento manual.** Gênero e espécie foram preenchidos à mão e podem ter erros ou classificações discutíveis.
4. **Independência.** O Naive Bayes supõe respostas independentes. Perguntas parecidas ("é um Mago?" e "dano mágico?") contam como duas evidências separadas, o que pode deixar o motor confiante rápido demais.
5. **Perguntas subjetivas.** "Tem muita mobilidade?" depende de quem responde. O motor tolera isso com uma taxa de erro maior, mas não elimina o problema.
6. **Ruído simétrico.** O simulador erra "Sim → Não" e "Não → Sim" com a mesma chance. Pessoas reais provavelmente erram mais em uma direção em certas perguntas.

## Próximos passos sugeridos

- **Registrar partidas reais** (respostas + campeão certo) e usá-las para: medir as taxas de erro de cada pergunta, retreinar a regressão logística e reavaliar a calibração.
- **Aprender com as derrotas:** quando o jogador informa o campeão certo, a tabela de divergências já mostra onde a base pode estar errada.
- **Front-end web:** veja [06 · Front-end](06-frontend.md).

---

**Anterior:** [04 · Código](04-codigo.md) · **Próximo:** [06 · Front-end](06-frontend.md)
