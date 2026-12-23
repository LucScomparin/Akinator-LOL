# Glossário

Termos técnicos usados no projeto, em ordem alfabética, com uma explicação curta e onde aprender mais.

| Termo | Explicação | Mais detalhes |
|:---|:---|:---|
| **Acurácia** | Fração de previsões certas sobre o total. | [Conceitos §17](03-conceitos.md#17-métricas-de-classificação) |
| **Amostra** | Um exemplo dos dados (aqui, um momento de uma partida). | |
| **Aprendizado supervisionado** | Aprender a partir de exemplos que já têm a resposta certa. | [Conceitos §2](03-conceitos.md#2-classificação--regressão) |
| **Árvore de decisão** | Modelo em forma de fluxograma de perguntas; cada resposta leva a um galho. | [Conceitos §11](03-conceitos.md#11-árvore-de-decisão) |
| **Atributo** (*feature*) | Uma característica usada como entrada do modelo (ex.: entropia, "ataca à distância?"). | [Dados §4](02-dados.md#4-de-características-a-perguntas-perguntaspy) |
| **Baseline** (linha de base) | Solução simples usada como comparação mínima. | [Conceitos §21](03-conceitos.md#21-linha-de-base) |
| **Bernoulli** | Distribuição de probabilidade de um evento com dois resultados (sim/não). | [Conceitos §6](03-conceitos.md#6-naive-bayes) |
| **Bit** | Unidade de informação: a incerteza de uma moeda honesta. | [Conceitos §7](03-conceitos.md#7-entropia) |
| **Calibração** | Se as probabilidades do modelo correspondem à frequência real de acerto. | [Conceitos §19](03-conceitos.md#19-calibração) |
| **Classe** | Cada categoria possível em um problema de classificação (aqui, cada campeão). | |
| **Classificação** | Prever uma categoria. | [Conceitos §2](03-conceitos.md#2-classificação--regressão) |
| **Coeficiente** (peso) | Número que o modelo multiplica por cada atributo. | [Conceitos §9](03-conceitos.md#9-regressão-logística) |
| **Dados sintéticos** | Dados gerados por simulação, em vez de coletados do mundo real. | [Conceitos §12](03-conceitos.md#12-dados-sintéticos-e-simulação) |
| **DataFrame** | Tabela do pandas, com linhas e colunas nomeadas. | |
| **ECE** | *Expected Calibration Error*: distância média entre confiança e acerto real. | [Conceitos §19](03-conceitos.md#19-calibração) |
| **Engenharia de atributos** | Transformar dados brutos em atributos úteis para o modelo. | [Dados §4](02-dados.md#4-de-características-a-perguntas-perguntaspy) |
| **Entropia** | Medida da incerteza de uma distribuição, em bits. | [Conceitos §7](03-conceitos.md#7-entropia) |
| **F1** | Média harmônica entre precisão e revocação. | [Conceitos §17](03-conceitos.md#17-métricas-de-classificação) |
| **Falso positivo / negativo** | Previu "sim" e era "não" / previu "não" e era "sim". | [Conceitos §17](03-conceitos.md#17-métricas-de-classificação) |
| **Ganho de informação** | Quanto uma pergunta reduz a entropia, em média. | [Conceitos §8](03-conceitos.md#8-ganho-de-informação) |
| **Gradient boosting** | Modelo não linear que soma muitas árvores pequenas; usado aqui só como referência. | [Conceitos §10](03-conceitos.md#10-regressão-linear) |
| **Intercepto** | O termo constante `b` de uma regressão: o valor previsto quando todos os atributos são zero. | |
| **Joblib** | Biblioteca para salvar e carregar objetos Python (modelos) em arquivo. | [Código §7](04-codigo.md#7-modelospy-as-regressões) |
| **Limiar** (*threshold*) | Valor de corte que transforma uma probabilidade em decisão. | [Conceitos §20](03-conceitos.md#20-limiar-de-decisão) |
| **MAE** | Erro absoluto médio: em média, quanto a previsão erra. | [Conceitos §18](03-conceitos.md#18-métricas-de-regressão) |
| **Matriz de confusão** | Tabela com acertos e erros de cada tipo de um classificador. | [Conceitos §17](03-conceitos.md#17-métricas-de-classificação) |
| **Mínimos quadrados** | Método que ajusta a regressão linear minimizando a soma dos erros ao quadrado. | [Conceitos §10](03-conceitos.md#10-regressão-linear) |
| **Naive Bayes** | Classificador que aplica o Teorema de Bayes supondo atributos independentes. | [Conceitos §6](03-conceitos.md#6-naive-bayes) |
| **Normalizar** | Dividir valores pela soma para que somem 1 (100%). | [Conceitos §4](03-conceitos.md#4-teorema-de-bayes) |
| **One-hot encoding** | Transformar uma categoria em várias colunas de 0/1, uma por valor. | [Dados §4](02-dados.md#as-técnicas-usadas) |
| **Overfitting** | Quando o modelo decora o treino e vai mal em dados novos. | [Conceitos §13](03-conceitos.md#13-treino-teste-e-overfitting) |
| **Padronização** | Deixar cada atributo com média 0 e desvio padrão 1. | [Conceitos §16](03-conceitos.md#16-padronização) |
| **Pipeline** | Sequência de etapas (ex.: padronizar → regressão) tratada como um modelo só. | [Conceitos §16](03-conceitos.md#16-padronização) |
| **Posterior / Prior** | Probabilidade depois / antes de ver uma evidência. | [Conceitos §4](03-conceitos.md#4-teorema-de-bayes) |
| **Precisão** | Das vezes em que o modelo disse "sim", quantas estavam certas. | [Conceitos §17](03-conceitos.md#17-métricas-de-classificação) |
| **R²** | Quanto da variação dos dados a regressão explica (0 = nada, 1 = tudo). | [Conceitos §18](03-conceitos.md#18-métricas-de-regressão) |
| **Regressão** | Prever um número. | [Conceitos §2](03-conceitos.md#2-classificação--regressão) |
| **Regressão linear** | Prevê um número como soma ponderada dos atributos. | [Conceitos §10](03-conceitos.md#10-regressão-linear) |
| **Regressão logística** | Prevê uma probabilidade passando uma soma ponderada pela sigmoide; usada para classificar. | [Conceitos §9](03-conceitos.md#9-regressão-logística) |
| **Reprodutibilidade** | Rodar de novo e obter exatamente o mesmo resultado. | [Conceitos §22](03-conceitos.md#22-reprodutibilidade) |
| **Revocação** (*recall*) | Dos casos que eram "sim", quantos o modelo encontrou. | [Conceitos §17](03-conceitos.md#17-métricas-de-classificação) |
| **RMSE** | Raiz do erro quadrático médio; pune mais os erros grandes que o MAE. | [Conceitos §18](03-conceitos.md#18-métricas-de-regressão) |
| **ROC AUC** | Chance de o modelo dar nota maior a um caso positivo do que a um negativo. | [Conceitos §17](03-conceitos.md#17-métricas-de-classificação) |
| **Semente** (*seed*) | Número que fixa a sequência aleatória, para resultados reproduzíveis. | [Conceitos §22](03-conceitos.md#22-reprodutibilidade) |
| **Sigmoide** | Função em S que transforma qualquer número em um valor entre 0 e 1. | [Conceitos §9](03-conceitos.md#9-regressão-logística) |
| **Stateless** (sem estado) | Servidor que não guarda nada entre requisições; o cliente envia o estado. | [Front-end §2](06-frontend.md#2-a-lógica-da-api-testada) |
| **Teorema de Bayes** | Regra para atualizar uma probabilidade com uma evidência nova. | [Conceitos §4](03-conceitos.md#4-teorema-de-bayes) |
| **Treino / Teste** | Dados para o modelo aprender / dados guardados para medir o desempenho. | [Conceitos §13](03-conceitos.md#13-treino-teste-e-overfitting) |
| **Validação cruzada** | Repetir treino/teste em várias divisões para medir a estabilidade. | [Conceitos §15](03-conceitos.md#15-validação-cruzada) |
| **Vazamento de dados** | Informação do teste que "vaza" para o treino e infla as métricas. | [Conceitos §14](03-conceitos.md#14-vazamento-de-dados) |
| **Verossimilhança** (*likelihood*) | Chance de observar uma resposta, supondo um campeão específico. | [Conceitos §4](03-conceitos.md#4-teorema-de-bayes) |
| **Vetorização** | Fazer contas com vetores/matrizes inteiros de uma vez (NumPy), sem laços `for`. | [Código §5](04-codigo.md#5-motorpy-o-cérebro) |

---

**Voltar ao início:** [README](../README.md) · [01 · Visão geral](01-visao-geral.md)
