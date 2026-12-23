# 06 · Front-end

> **Objetivo:** mostrar como trocar o terminal por uma interface web **sem mexer no motor**. Nada deste documento está implementado no projeto ainda; é o caminho preparado para o próximo passo.

---

## 1. Por que o projeto já está pronto para isso

Três decisões de arquitetura tornam a troca simples:

1. **O motor não conversa com o usuário.** `motor.py` não tem `print` nem `input`. Toda a conversa está em `cli.py`. Uma interface web é só "outro `cli.py`".
2. **Um motor, várias partidas.** O `MotorAkinator` (dados e modelos, pesado) é carregado uma vez; cada jogador ganha uma `Partida` (leve).
3. **A partida cabe em um JSON pequeno.** `Partida.para_dict()` devolve só o histórico de respostas e os palpites rejeitados; `Partida.de_dict()` reconstrói tudo a partir disso:

```json
{
  "historico": [["alcance_distancia", 1.0], ["dano_magico", 0.0], ["genero_feminino", 1.0]],
  "rejeitados": []
}
```

Os ids das perguntas (`"alcance_distancia"`) são usados no lugar das posições na lista. Assim, um JSON salvo continua válido mesmo se a ordem das perguntas mudar.

---

## 2. A lógica da API (testada)

O jeito mais simples de servir o jogo é uma API **sem estado no servidor** (*stateless*): o navegador guarda o JSON da partida e o envia a cada resposta. O servidor não precisa lembrar de ninguém, o que facilita colocar o site no ar.

O código abaixo não depende de nenhum framework web. Ele foi testado jogando uma partida completa (a da Jinx), com o estado indo e voltando como JSON a cada resposta.

```python
# api/logica.py
from akinator import config
from akinator.cli import criar_motor
from akinator.motor import Partida

motor = criar_motor()  # carregado uma única vez, compartilhado por todas as partidas
IDS = {p.id: i for i, p in enumerate(motor.perguntas)}


def proximo_passo(partida: Partida) -> dict:
    """O que o front-end deve mostrar agora: uma pergunta ou um palpite."""
    estado = partida.para_dict()
    pergunta = None if partida.deve_chutar() else partida.proxima_pergunta()
    if pergunta is None:
        campeao = partida.palpite()
        return {
            "tipo": "palpite",
            "campeao": motor.base.nomes[campeao],
            "titulo": motor.base.titulos[campeao],
            "confianca": round(partida.confianca(), 3),
            "ultimo_palpite": len(partida.rejeitados) + 1 >= config.MAX_CHUTES,
            "estado": estado,
        }
    faltam = partida.perguntas_restantes()
    return {
        "tipo": "pergunta",
        "numero": partida.n_perguntas + 1,
        "id": motor.perguntas[pergunta].id,
        "texto": motor.perguntas[pergunta].texto,
        "faltam_aprox": None if faltam is None else round(faltam),
        "estado": estado,
    }


def iniciar() -> dict:
    return proximo_passo(motor.nova_partida())


def responder(estado: dict, pergunta_id: str, resposta: float) -> dict:
    partida = Partida.de_dict(motor, estado)
    partida.responder(IDS[pergunta_id], resposta)
    return proximo_passo(partida)


def rejeitar(estado: dict, campeao: str) -> dict:
    partida = Partida.de_dict(motor, estado)
    partida.rejeitar_palpite(motor.base.indice_do_campeao(campeao))
    return proximo_passo(partida)
```

### Fluxo de uma partida pela API

```mermaid
sequenceDiagram
    participant N as Navegador
    participant S as Servidor (logica.py)
    N->>S: iniciar()
    S-->>N: pergunta "alcance_distancia" + estado vazio
    N->>S: responder(estado, "alcance_distancia", 1.0)
    S-->>N: próxima pergunta + estado atualizado
    Note over N,S: ... repete ...
    S-->>N: palpite "Jinx" (confiança 0,91)
    alt acertou
        N->>N: mostra a vitória
    else errou
        N->>S: rejeitar(estado, "Jinx")
        S-->>N: próxima pergunta
    end
```

---

## 3. Opção A: FastAPI (API + página HTML própria)

**FastAPI** transforma funções Python em endpoints HTTP. É a opção mais "profissional": o front-end pode ser feito em HTML/JavaScript, React, ou até um app de celular.

```bash
pip install fastapi uvicorn
```

```python
# api/servidor.py  (esboço)
from fastapi import FastAPI
from pydantic import BaseModel

from api import logica

app = FastAPI(title="Akinator de LoL")


class Estado(BaseModel):
    historico: list[tuple[str, float]] = []
    rejeitados: list[str] = []


class Resposta(BaseModel):
    estado: Estado
    pergunta_id: str
    resposta: float  # 1 = Sim, 0.75 = Provavelmente sim, 0.5 = Não sei...


class Rejeicao(BaseModel):
    estado: Estado
    campeao: str


@app.post("/partidas")
def iniciar():
    return logica.iniciar()


@app.post("/partidas/responder")
def responder(dados: Resposta):
    return logica.responder(dados.estado.model_dump(), dados.pergunta_id, dados.resposta)


@app.post("/partidas/rejeitar")
def rejeitar(dados: Rejeicao):
    return logica.rejeitar(dados.estado.model_dump(), dados.campeao)
```

```bash
uvicorn api.servidor:app --reload
# abra http://127.0.0.1:8000/docs para testar os endpoints no navegador
```

O **Pydantic** (`BaseModel`) valida o JSON recebido: se alguém mandar `"resposta": "talvez"`, a API devolve um erro claro sem nem chamar o motor. A página `/docs` é gerada automaticamente pelo FastAPI e é ótima para mostrar em entrevistas.

Cuidados antes de publicar: validar que `pergunta_id` existe (hoje um id desconhecido gera `KeyError`, que vira erro 500), limitar o tamanho do histórico e tratar campeões que não existem em `rejeitar`.

---

## 4. Opção B: Streamlit (protótipo rápido, só Python)

**Streamlit** cria uma página web direto do Python, sem HTML. É o caminho mais rápido para ter algo clicável, ideal para um portfólio.

```bash
pip install streamlit
```

```python
# app_streamlit.py  (esboço)
import streamlit as st

from akinator.cli import criar_motor
from akinator.motor import RESPOSTAS


@st.cache_resource          # carrega o motor uma vez só, não a cada clique
def carregar_motor():
    return criar_motor()


motor = carregar_motor()
if "partida" not in st.session_state:   # cada visitante tem sua própria partida
    st.session_state.partida = motor.nova_partida()
partida = st.session_state.partida

st.title("Akinator de League of Legends")
pergunta = None if partida.deve_chutar() else partida.proxima_pergunta()

if pergunta is None:
    campeao = partida.palpite()
    st.subheader(f"Seu campeão é {motor.base.nomes[campeao]}?")
    st.caption(f"Confiança: {partida.confianca():.0%}")
    acertou, errou = st.columns(2)
    if acertou.button("Acertou!"):
        st.balloons()
    if errou.button("Errou"):
        partida.rejeitar_palpite(campeao)
        st.rerun()
else:
    faltam = partida.perguntas_restantes() or 0
    st.progress(partida.n_perguntas / max(partida.n_perguntas + faltam, 1))
    st.subheader(motor.perguntas[pergunta].texto)
    for coluna, (rotulo, valor) in zip(st.columns(5), RESPOSTAS.items()):
        if coluna.button(rotulo):
            partida.responder(pergunta, valor)
            st.rerun()

if st.button("Recomeçar"):
    st.session_state.partida = motor.nova_partida()
    st.rerun()
```

```bash
streamlit run app_streamlit.py
```

Como o Streamlit funciona: **a cada clique, o script inteiro roda de novo**, de cima para baixo. Por isso a partida fica guardada em `st.session_state` (que sobrevive entre as execuções) e o motor em `@st.cache_resource` (que evita recarregar a planilha a cada clique).

O esboço não limita o número de palpites; para isso, conte `len(partida.rejeitados)` e compare com `config.MAX_CHUTES`, como faz o `cli.py`.

---

## 5. Ideias para a interface

- **Imagem do campeão no palpite** (o `id_api` da planilha é o nome usado pelas imagens oficiais do jogo).
- **Gráfico ao vivo** com os 5 favoritos (`partida.ranking(5)`), como o modo `--explicar` do terminal.
- **Botão "voltar"** usando `partida.desfazer()`.
- **Registrar as partidas** (estado final + campeão certo) em um arquivo ou banco de dados. É o primeiro passo para treinar os modelos com dados reais (veja [05 · Resultados](05-resultados.md#próximos-passos-sugeridos)).

---

**Anterior:** [05 · Resultados](05-resultados.md) · **Próximo:** [Glossário](glossario.md)
