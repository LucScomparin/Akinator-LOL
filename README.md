<!-- BANNER -->
<p align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:010a13,100:0bc4e3&height=220&section=header&text=Akinator%20de%20LoL&fontSize=46&fontColor=c89b3c&animation=fadeIn&fontAlignY=35&desc=Naive%20Bayes%20%E2%80%A2%20Regress%C3%A3o%20Log%C3%ADstica%20%E2%80%A2%20Regress%C3%A3o%20Linear&descAlignY=60&descColor=ffffff"/>
</p>

<!-- TYPING -->
<p align="center">
  <img src="https://readme-typing-svg.herokuapp.com?font=Inter&weight=600&size=18&pause=1200&color=C89B3C&center=true&vCenter=true&width=640&lines=Pense+em+um+campe%C3%A3o+de+League+of+Legends...;...eu+adivinho+em+cerca+de+11+perguntas!;173+campe%C3%B5es+%E2%80%A2+83+perguntas+%E2%80%A2+92%25+de+acerto"/>
</p>

<!-- BADGES -->
<p align="center">
  <img src="https://img.shields.io/badge/Python_3.10+-010a13?style=for-the-badge&logo=python&logoColor=3776AB"/>
  <img src="https://img.shields.io/badge/NumPy-010a13?style=for-the-badge&logo=numpy&logoColor=4DABCF"/>
  <img src="https://img.shields.io/badge/Pandas-010a13?style=for-the-badge&logo=pandas&logoColor=white"/>
  <img src="https://img.shields.io/badge/Scikit--learn-010a13?style=for-the-badge&logo=scikitlearn&logoColor=F7931E"/>
  <img src="https://img.shields.io/badge/Matplotlib-010a13?style=for-the-badge&logo=plotly&logoColor=white"/>
  <img src="https://img.shields.io/badge/Pytest-010a13?style=for-the-badge&logo=pytest&logoColor=0A9EDC"/>
</p>

---

<h2 align="center">✦ Sobre o projeto</h2>

<p align="center">
Um <b>"Akinator" de League of Legends</b> feito com <b>Machine Learning</b>. <br>
Você pensa em <b>qualquer um dos 173 campeões</b>, responde perguntas de sim/não no terminal <br>
e o modelo tenta adivinhar quem é <b>com o menor número de perguntas possível</b>. <br><br>
O projeto junta, em um só jogo, os conceitos de <b>classificação</b>, <b>regressão</b> e <b>visualização de dados</b>: <br>
um classificador <b>Naive Bayes</b> descobre <i>quem</i> é o campeão, o <b>ganho de informação</b> escolhe <i>o que</i> perguntar, <br>
uma <b>regressão logística</b> decide <i>quando</i> chutar e uma <b>regressão linear</b> estima <i>quanto falta</i>.
</p>

---

<h2 align="center">✦ Resultados em números</h2>

<div align="center">

| Métrica (jogador simulado que erra como uma pessoa) | Resultado |
|:---|:---:|
| Acerto no **1º palpite** | **92,7%** |
| Acerto com até **3 palpites** | **98,8%** |
| Média de perguntas por partida | **11,3** (mediana 10) |
| Mínimo teórico (log₂ 173) | 7,4 perguntas |
| Mesma tarefa com **perguntas aleatórias** | 52,6% de acerto em 24,3 perguntas |
| Mesma tarefa com a **Árvore de Decisão** (versão 1) | 40,1% de acerto |

</div>

<p align="center">
<i>Todos os números vêm de <code>python main.py tudo</code> e são reproduzíveis (sementes fixas). <br>
Detalhes e limitações em <a href="docs/05-resultados.md">docs/05-resultados.md</a>.</i>
</p>

---

<h2 align="center">✦ Como funciona</h2>

<table align="center">
  <tr>
    <td align="center" width="25%">
      <h3>📊 Dados</h3>
      Planilha com <b>173 campeões</b> <br>
      limpa e completada <br>
      com gênero e espécie
    </td>
    <td align="center" width="25%">
      <h3>❓ Perguntas</h3>
      Cada característica vira <br>
      uma pergunta de sim/não: <br>
      matriz <b>173 × 83</b>
    </td>
    <td align="center" width="25%">
      <h3>🧠 Motor bayesiano</h3>
      Atualiza a chance de cada <br>
      campeão a cada resposta <br>
      e escolhe a melhor pergunta
    </td>
    <td align="center" width="25%">
      <h3>📈 Regressões</h3>
      Decidem a hora do palpite <br>
      e estimam quantas <br>
      perguntas ainda faltam
    </td>
  </tr>
</table>

<div align="center">

| Modelo | Pergunta que ele responde | Tipo |
|:---|:---|:---:|
| **Naive Bayes** (feito do zero com NumPy) | "Qual a chance de ser cada campeão?" | Classificação (173 classes) |
| **Ganho de informação** (entropia de Shannon) | "Qual a próxima pergunta mais útil?" | Critério de decisão |
| **Regressão Logística** (scikit-learn) | "Se eu chutar agora, vou acertar?" | Classificação binária |
| **Regressão Linear** (scikit-learn) | "Quantas perguntas ainda faltam?" | Regressão |
| **Árvore de Decisão** (scikit-learn) | Linha de base para comparação (era a v1) | Classificação |

</div>

<p align="center">
O motor <b>não confia cegamente</b> nas respostas: cada pergunta tem uma taxa de erro esperada <br>
(3% nas objetivas, 7% nas de conhecimento, 15% nas subjetivas). Por isso uma resposta errada <br>
<b>atrasa</b> o acerto, mas quase nunca o impede, ao contrário da árvore de decisão.
</p>

---

<h2 align="center">✦ Preview</h2>

```text
┌─────────────────────── AKINATOR LoL ────────────────────────┐
│ Pense em um campeão de League of Legends.                   │
│ Eu vou tentar adivinhar com o mínimo de perguntas possível. │
│ 173 campeões · 83 perguntas possíveis                       │
└─────────────────────────────────────────────────────────────┘
s Sim · ps Provavelmente sim · ? Não sei · pn Provavelmente não · n Não · v Voltar · q Sair

Pergunta 1                      ~12 restante(s)
Seu campeão ataca à distância (não é corpo a corpo)?  s
Pergunta 2 ━                    ~10 restante(s)
O dano principal do seu campeão é mágico (AP)?  n
Pergunta 3 ━━━                  ~9 restante(s)
Seu campeão é uma personagem feminina?  s
   ...
Pergunta 8 ━━━━━━━━━━━          ~5 restante(s)
Seu campeão é de Zaun?  s
┌─────────────────────────── Palpite ───────────────────────────┐
│ Estou pensando em...                                          │
│ Jinx, o Gatilho Desenfreado                                   │
│ confiança: 91%                                                │
└───────────────────────────────────────────────────────────────┘
Acertei? (s/n) s
┌───────────────────────────────────────────────────────────────┐
│ Acertei em 8 perguntas!                                       │
└───────────────────────────────────────────────────────────────┘
```

<p align="center">
<i>Com <code>--explicar</code>, o jogo mostra a incerteza em bits, o ganho de cada pergunta e o ranking dos favoritos.</i>
</p>

---

<h2 align="center">✦ Gráficos</h2>

<p align="center">
O comando <code>python main.py graficos</code> gera 10 gráficos em <code>relatorios/graficos/</code>. Três deles:
</p>

<p align="center">
  <img src="relatorios/graficos/03_partida_exemplo.png" width="90%" alt="Probabilidade dos campeões a cada pergunta em uma partida"/>
</p>
<p align="center"><i>Uma partida real: a chance da Jinx sobe a cada resposta enquanto a incerteza cai de 7,4 para 1 bit.</i></p>

<p align="center">
  <img src="relatorios/graficos/04_comparacao_ruido.png" width="90%" alt="Acerto e perguntas de cada estratégia conforme o jogador erra mais"/>
</p>
<p align="center"><i>Quanto mais o jogador erra, mais a árvore de decisão desaba; o motor bayesiano resiste muito melhor.</i></p>

<p align="center">
  <img src="relatorios/graficos/09_regressao_logistica.png" width="90%" alt="Regressão logística que decide a hora do palpite"/>
</p>
<p align="center"><i>A regressão logística aprende quando é seguro chutar (ROC AUC 0,95).</i></p>

<p align="center">
Todos os gráficos, com explicação de como ler cada um: <a href="docs/05-resultados.md">docs/05-resultados.md</a>.
</p>

---

<h2 align="center">✦ Como executar</h2>

```bash
# 1. Clone o repositório
git clone https://github.com/LucScomparin/Akinator-LOL.git
cd Akinator-LOL

# 2. Crie um ambiente virtual (recomendado) e ative
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

# 3. Instale as dependências
pip install -r requirements.txt

# 4. Jogue! (na primeira vez, os modelos são treinados automaticamente)
python main.py
```

<div align="center">

| Comando | O que faz |
|:---|:---|
| `python main.py` | Joga uma partida no terminal |
| `python main.py jogar --explicar` | Joga mostrando o "raciocínio" do modelo |
| `python main.py treinar` | Treina a regressão logística e a regressão linear |
| `python main.py avaliar` | Roda os experimentos (acerto, perguntas, calibração) |
| `python main.py graficos` | Gera os 10 gráficos em `relatorios/graficos/` |
| `python main.py tudo` | Treinar + avaliar + gráficos (≈ 40 segundos) |
| `python main.py info` | Resumo da base de conhecimento |
| `python -m pytest` | Roda os 30 testes automatizados |

</div>

---

<h2 align="center">✦ Estrutura do projeto</h2>

```text
Akinator-LOL/
├── main.py                  # ponto de entrada (comandos do terminal)
├── akinator/                # o pacote com todo o código
│   ├── config.py            # caminhos, taxas de erro e regras do jogo
│   ├── dados.py             # 1. carregar e limpar a planilha
│   ├── perguntas.py         # 2. transformar características em perguntas (matriz)
│   ├── motor.py             # 3. Naive Bayes + ganho de informação
│   ├── simulador.py         # 4. jogadores simulados (dados sintéticos)
│   ├── modelos.py           # 5. regressão logística e regressão linear
│   ├── arvore.py            #    árvore de decisão (linha de base)
│   ├── avaliacao.py         # 6. experimentos e métricas
│   ├── graficos.py          # 7. gráficos com Matplotlib
│   ├── cli.py               #    interface do terminal (Rich)
│   └── tarefas.py           #    comandos treinar / avaliar / graficos
├── dados/                   # planilha original + complemento manual
├── modelos/                 # modelos treinados (.joblib)
├── relatorios/              # métricas (.json) e gráficos (.png)
├── tests/                   # testes automatizados (pytest)
├── docs/                    # documentação completa
└── legado/                  # versão 1 do projeto (preservada)
```

---

<h2 align="center">✦ Documentação</h2>

<p align="center">
Escrita para quem está começando: cada conceito é explicado do zero, com exemplos.
</p>

<div align="center">

| Documento | Conteúdo |
|:---|:---|
| [01 · Visão geral](docs/01-visao-geral.md) | O problema, a arquitetura e como uma partida funciona por dentro |
| [02 · Dados](docs/02-dados.md) | A planilha, a limpeza e como características viram perguntas |
| [03 · Conceitos](docs/03-conceitos.md) | Classificação, regressão, Bayes, entropia, métricas... com exemplos |
| [04 · Código](docs/04-codigo.md) | Cada arquivo e cada função, e como estender o projeto |
| [05 · Resultados](docs/05-resultados.md) | Experimentos, os 10 gráficos e o que eles mostram |
| [06 · Front-end](docs/06-frontend.md) | Como ligar uma interface web ao motor |
| [Glossário](docs/glossario.md) | Os termos técnicos em uma frase cada |

</div>

---

<h2 align="center">✦ Destaques</h2>

<p align="center">
✅ Naive Bayes implementado do zero e <b>conferido contra o scikit-learn</b> em um teste automatizado <br>
✅ Escolha de perguntas por <b>ganho de informação</b>: 11 perguntas em média contra 24 escolhendo ao acaso <br>
✅ Regressão <b>logística</b> e <b>linear</b> com papel real no jogo, avaliadas com treino/teste e validação cruzada <br>
✅ Comparação honesta com uma linha de base (a árvore de decisão da versão 1) <br>
✅ Aceita "Provavelmente sim", "Não sei", desfazer resposta e até 3 palpites <br>
✅ 10 gráficos gerados por código, 30 testes e resultados 100% reproduzíveis <br>
✅ Motor separado da interface: pronto para receber um front-end web
</p>

---

<h2 align="center">✦ Limitações</h2>

<p align="center">
🔸 Os modelos foram treinados e avaliados com <b>jogadores simulados</b>, não com pessoas reais <br>
🔸 Gênero e espécie foram preenchidos à mão e podem conter erros de interpretação da história do jogo <br>
🔸 O Naive Bayes supõe que as respostas são independentes, o que nem sempre é verdade <br>
🔸 Perguntas subjetivas ("tem muita mobilidade?") dependem da opinião de quem joga
</p>

---

<h2 align="center">✦ Próximos passos</h2>

<p align="center">
🔹 Front-end web (FastAPI + página HTML ou Streamlit), já preparado em <a href="docs/06-frontend.md">docs/06-frontend.md</a> <br>
🔹 Guardar partidas reais e usar os erros dos jogadores para recalibrar as taxas de erro <br>
🔹 Aprender campeões novos quando o modelo perde ("em quem você pensou?") <br>
🔹 Notebook Jupyter com a análise exploratória dos dados
</p>

---

<h2 align="center">✦ Versão 1</h2>

<p align="center">
A primeira versão (9 campeões, 5 perguntas fixas, árvore de decisão) está preservada em <code>legado/</code>. <br>
Ela virou a <b>linha de base</b> desta versão: o gráfico de comparação mostra por que a troca valeu a pena.
</p>

---

<h2 align="center">✦ Sobre mim</h2>

<p align="center">
Sou <b>Lucas Gabriel Scomparin Campos da Cruz</b>, estudante de <b>Analise e Desenvolvimento de Sistemas</b>. <br>
Este projeto faz parte dos meus estudos em <b>Python e Machine Learning</b>.
</p>

<p align="center">
<a href="mailto:lucasscomparin17@gmail.com">
  <img src="https://img.shields.io/badge/Email-c89b3c?style=for-the-badge&logo=gmail&logoColor=white"/>
</a>
<a href="https://linkedin.com/in/lucasscomparin">
  <img src="https://img.shields.io/badge/LinkedIn-c89b3c?style=for-the-badge&logo=linkedin&logoColor=white"/>
</a>
<a href="https://github.com/Luczin10">
  <img src="https://img.shields.io/badge/GitHub-c89b3c?style=for-the-badge&logo=github&logoColor=white"/>
</a>
</p>

---

<p align="center">
✦ <i>Projeto desenvolvido por Lucas Scomparin — 2026</i>
</p>

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0bc4e3,100:010a13&height=120&section=footer"/>
</p>
