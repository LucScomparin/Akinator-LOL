"""Testes das regressões (treino rápido com poucas partidas simuladas)."""

import numpy as np
import pytest

from akinator.arvore import profundidade_por_campeao, treinar_arvore
from akinator.modelos import (
    gerar_dados_decisor,
    gerar_dados_progresso,
    treinar_decisor,
    treinar_estimador_progresso,
)
from akinator.motor import COLUNAS_ESTADO


@pytest.fixture(scope="module")
def decisor_treinado(base):
    from akinator.motor import MotorAkinator

    motor = MotorAkinator(base)
    dados = gerar_dados_decisor(motor, repeticoes=1, rng=np.random.default_rng(0))
    decisor, metricas = treinar_decisor(dados)
    return motor, dados, decisor, metricas


def test_dados_do_decisor(decisor_treinado):
    _, dados, _, _ = decisor_treinado
    assert list(dados.columns) == [*COLUNAS_ESTADO, "acertaria", "partida"]
    assert set(dados["acertaria"].unique()) == {0, 1}


def test_conta_manual_bate_com_scikit_learn(decisor_treinado):
    """A sigmoide calculada "na mão" deve ser igual ao predict_proba do Pipeline."""
    _, dados, decisor, _ = decisor_treinado
    amostra = dados[COLUNAS_ESTADO].head(50)
    esperado = decisor.pipeline.predict_proba(amostra)[:, 1]
    calculado = [decisor.probabilidade_acerto(linha) for linha in amostra.to_numpy()]
    np.testing.assert_allclose(calculado, esperado, atol=1e-9)


def test_decisor_e_melhor_que_o_acaso(decisor_treinado):
    _, _, _, metricas = decisor_treinado
    assert metricas["roc_auc"] > 0.85          # 0.5 seria chutar ao acaso
    assert metricas["precisao"] > 0.9


def test_estimador_de_progresso(decisor_treinado):
    motor, _, decisor, _ = decisor_treinado
    motor.decisor = decisor
    dados = gerar_dados_progresso(motor, repeticoes=1, rng=np.random.default_rng(1))
    estimador, metricas = treinar_estimador_progresso(dados)
    # Precisa ser melhor do que "sempre prever a média".
    assert metricas["multipla"]["mae"] < metricas["linha_de_base_media"]["mae"]
    assert metricas["multipla"]["r2"] > 0.2
    # Nunca prevê número negativo de perguntas.
    assert estimador.prever(np.array([1.0, 1.0, 0.0, 30.0])) >= 0.0


def test_arvore_separa_todos_os_campeoes(base):
    arvore = treinar_arvore(base)
    assert arvore.get_n_leaves() == base.n_campeoes
    assert (arvore.predict(base.matriz) == np.arange(base.n_campeoes)).all()
    assert profundidade_por_campeao(arvore, base).mean() >= np.log2(base.n_campeoes) - 1e-9
