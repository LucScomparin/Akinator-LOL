# 02 · Dados

> **Resumo:** a planilha tem 175 linhas e 35 colunas. Depois da limpeza ficam **173 campeões**. Juntando um complemento manual (gênero e espécie), as características viram **83 perguntas de sim/não**, guardadas em uma matriz de 173 × 83 números.

Código deste documento: `akinator/dados.py` (limpeza) e `akinator/perguntas.py` (perguntas).

---

## 1. A planilha original

Arquivo: `dados/campeoes_pt.csv` (UTF-8, uma linha por campeão). As colunas usadas pelo projeto:

| Coluna | Exemplo (Jinx) | Usada para |
|:---|:---|:---|
| `nome`, `titulo` | Jinx, o Gatilho Desenfreado | identificar o campeão |
| `data_lancamento` | 2013-10-10 | perguntas de ano |
| `regiao` | Zaun | perguntas de região |
| `classes_riot` | Atirador | perguntas de classe |
| `recurso` | Mana | perguntas de recurso |
| `tipo_alcance` | À distância | "ataca à distância?" |
| `tipo_dano` | Físico | "dano mágico?" |
| `posicoes` | Atirador | perguntas de rota (listas separadas por `\|`) |
| `funcoes` | Atirador | perguntas de subclasse |
| `tags_cliente` | Ataque básico\|Hipercarry\|... | perguntas de estilo |
| `dificuldade`, `dano`, `resistencia`, `controle`, `mobilidade`, `utilidade` | notas de 1 a 3 | perguntas de atributos |

Colunas como `vida_base`, `armadura_base` e o texto das habilidades (`q`, `w`, `e`, `r`) **não viraram perguntas**: ninguém sabe de cabeça a armadura base de um campeão, e uma pergunta que a pessoa não sabe responder não ajuda o jogo.

---

## 2. Limpeza (`dados.py`)

> "Garbage in, garbage out": nenhum modelo é melhor do que os dados que recebe.

Antes de qualquer Machine Learning, a função `limpar()` corrige os problemas que encontramos explorando a planilha:

| Problema encontrado | Correção | Por quê |
|:---|:---|:---|
| **Kled** aparece duas vezes | `drop_duplicates(subset="nome", keep="first")` | Dois "Kleds" iguais dividiriam a probabilidade entre si e o jogo nunca teria certeza. |
| **Mega Gnar** tem linha própria | removido pelo `id_api` (`GnarBig`) | É uma forma do Gnar, não um campeão que se escolhe no jogo. |
| **Bel'Veth** e **K'Sante** sem região | preenchidas pela história do jogo (Vazio e Shurima) | Dado faltando vira "não sei", o que enfraquece as perguntas de região para eles. |
| Espaços sobrando nos textos | `.str.strip()` em todas as colunas de texto | `"Zaun "` e `"Zaun"` seriam valores diferentes para o computador. |
| Data completa é ruim de perguntar | nova coluna `ano_lancamento` | "Foi lançado antes de 2013?" é uma pergunta que dá para responder; "foi lançado em 10/10/2013?" não. |

Detalhe de boas práticas: `limpar()` começa com `df = df.copy()`. Assim a função **nunca altera** o DataFrame que recebeu, só devolve uma cópia corrigida. Existe um teste para isso (`test_limpar_nao_altera_o_original`).

---

## 3. O complemento manual (`dados/complemento_manual.csv`)

Duas características essenciais para um "Akinator" **não existiam** na planilha:

- **`genero`**: Masculino, Feminino ou Indefinido.
  - *Indefinido* (6 campeões): Blitzcrank, Fiddlesticks, Kindred, Kog'Maw, Nocturne e Vel'Koz. São robôs, entidades ou duplas, sem gênero claro.
- **`especie`**: Humano, Yordle, Vastaya, Vazio, Darkin, Morto-vivo, Celestial, Demônio, Construto, Criatura ou Planta.
  - Ficou **em branco** para 11 campeões cuja espécie é ambígua na história do jogo (Briar, Cassiopeia, Kai'Sa, Locke, Nautilus, Sett, Shyvana, Urgot, Yone, Yunara e Zac). Em branco = "desconhecido".

A junção é feita com `df.merge(complemento, on="nome", how="left", validate="one_to_one")`, que funciona como um **PROCV do Excel**. O `validate="one_to_one"` faz o pandas dar erro se algum nome aparecer duplicado em qualquer um dos lados, protegendo contra junções erradas.

> ⚠️ **Limitação honesta:** esse complemento foi preenchido à mão, a partir do conhecimento sobre a história do jogo. Algumas classificações são discutíveis (um Vastaya é "humano"? Um campeão possuído é "demônio"?). Se você discordar de alguma, basta editar o CSV: o resto do projeto se ajusta sozinho.

---

## 4. De características a perguntas (`perguntas.py`)

Modelos de Machine Learning só entendem números. Esta etapa, chamada **engenharia de atributos** (*feature engineering*), transforma cada característica em perguntas de sim/não e cada resposta em um número:

| Valor | Significado |
|:-:|:---|
| `1.0` | a resposta certa para este campeão é **Sim** |
| `0.0` | a resposta certa para este campeão é **Não** |
| `0.5` | **desconhecido** (dado faltando) |

O resultado é a **matriz de conhecimento**: uma linha por campeão, uma coluna por pergunta.

```text
                ataca à distância?   é de Zaun?   é feminina?   é humano?  ...
    Jinx               1.0              1.0          1.0          1.0
    Darius             0.0              0.0          0.0          1.0
    Kog'Maw            1.0              0.0          0.5          0.0
    ...
```

Das 173 × 83 = 14.359 células, só **179 (1,2%)** são desconhecidas.

### As técnicas usadas

Cada pergunta é gerada por uma função auxiliar pequena. Juntas, elas mostram as técnicas mais comuns de engenharia de atributos:

| Técnica | Função | Exemplo |
|:---|:---|:---|
| **One-hot encoding** (uma coluna por categoria) | `_igual()` | A coluna `regiao` tem 14 valores possíveis, então vira 14 perguntas: "é de Noxus?", "é de Zaun?"... |
| **Multirrótulo** (vários valores na mesma célula) | `_contem()` | `posicoes = "Topo\|Selva"` responde Sim para "joga no Topo?" **e** para "joga na Selva?" |
| **Agrupar categorias** | `_em()` | Fúria, Raiva, Frenesi e Ferocidade viram uma pergunta só: "usa fúria ou raiva?" |
| **Limiar numérico** | `_condicao()` | `ano_lancamento < 2013` vira "foi lançado antes de 2013?" |
| **Combinar duas fontes** | `_ou()` | "Tem muita mobilidade?" é Sim se a nota de mobilidade for 3 **ou** se o jogo marcar o campeão como "Móvel" |
| **Atributo derivado** | `_condicao()` sobre o nome | "O nome tem apóstrofo?" (Kai'Sa, Cho'Gath...) |

Por que **one-hot** e não "Noxus = 1, Zaun = 2, Demacia = 3"? Porque números inteiros sugerem uma ordem e uma distância que não existem: Demacia não é "maior" que Zaun. A versão 1 do projeto usava esse tipo de codificação (`Mago=1, Assassino=2...`); a versão 2 corrigiu isso.

### O catálogo: 83 perguntas em 12 grupos

| Grupo | Nº | Exemplos |
|:---|:-:|:---|
| Região | 14 | É de Íonia? · É de Noxus? · Não pertence a nenhuma região? |
| Estilo | 14 | Mergulha nos inimigos? · Fica invisível? · Se transforma? |
| Espécie | 11 | É humano? · É um Yordle? · É uma criatura do Vazio? |
| Atributos | 10 | É difícil de jogar? · Causa MUITO dano? · É frágil? |
| Subclasse | 9 | É um Encantador? · É um Capturador? · É Artilharia? |
| Classe | 6 | É um Lutador? · É um Mago? · É um Tanque? |
| Recurso | 5 | Usa mana? · Usa energia? · Não usa recurso? |
| Posição | 5 | Joga no Topo? · Joga na Selva? · Joga de Suporte? |
| Combate | 3 | Ataca à distância? · Dano mágico? · Dano misto? |
| Lançamento | 3 | É de 2009? · Antes de 2013? · De 2019 para cá? |
| Nome | 2 | Tem apóstrofo? · Tem mais de uma palavra? |
| Personagem | 1 | É uma personagem feminina? |

A lista completa, com o texto exato de cada pergunta, está na função `_catalogo()` de `perguntas.py`.

### Perguntas inúteis são descartadas

`construir_base()` remove automaticamente qualquer pergunta em que **todos** os campeões têm a mesma resposta. Uma pergunta assim tem ganho de informação zero e nunca seria escolhida. Hoje nenhuma das 83 é descartada, mas a regra protege contra erros futuros.

### Todo campeão pode ser identificado

Se dois campeões tivessem exatamente as mesmas 83 respostas, nenhum modelo conseguiria separá-los (a versão 1 tinha esse problema com Jinx/Tristana e Aurora/Kayle). A função `grupos_indistinguiveis()` procura esses casos e o teste `test_todo_campeao_pode_ser_identificado` garante que **não existe nenhum**.

---

## 5. Tipos de pergunta e taxa de erro

Nem toda pergunta é igualmente confiável. Cada uma tem um **tipo**, que define a chance esperada de a pessoa responder errado (`config.TAXA_ERRO_POR_TIPO`):

| Tipo | Nº | Taxa de erro | Exemplo | Por quê |
|:---|:-:|:-:|:---|:---|
| **Objetiva** | 8 | 3% | "Ataca à distância?" | Qualquer jogador sabe. |
| **Conhecimento** | 40 | 7% | "É de Shurima?" | Depende de conhecer a história ou o jogo a fundo. |
| **Subjetiva** | 35 | 15% | "Tem muita mobilidade?" | Depende de opinião; duas pessoas podem discordar. |

Essas taxas são **suposições razoáveis**, não valores medidos com pessoas reais. Elas entram no motor como uma "margem de dúvida" (veja [03 · Conceitos](03-conceitos.md#5-o-modelo-de-erro-do-jogador)) e também definem quanto o jogador simulado erra. Medir as taxas reais com partidas de verdade é um dos próximos passos do projeto.

---

**Anterior:** [01 · Visão geral](01-visao-geral.md) · **Próximo:** [03 · Conceitos](03-conceitos.md)
