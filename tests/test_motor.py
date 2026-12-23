"""Testes do motor bayesiano: matemática, regras do jogo e serialização."""

import numpy as np
import pytest
from sklearn.naive_bayes import BernoulliNB

from akinator.motor import MotorAkinator, Partida, entropia, ganho_de_informacao
from akinator.perguntas import BaseDeConhecimento
from akinator.simulador import JogadorSimulado, avaliar


# ---------------------------------------------------------------- matemática
def test_entropia_uniforme_e_certeza():
    assert entropia(np.full(8, 1 / 8)) == pytest.approx(3.0)   # log2(8)
    assert entropia(np.array([1.0, 0.0, 0.0])) == pytest.approx(0.0)


def test_ganho_de_pergunta_perfeitamente_dividida_e_1_bit():
    probs = np.full(4, 0.25)
    p_sim = np.array([[1.0], [1.0], [0.0], [0.0]])   # metade sim, metade não
    assert ganho_de_informacao(probs, p_sim)[0] == pytest.approx(1.0)


def test_ganho_nunca_negativo(motor):
    assert (motor.nova_partida().ganhos() >= -1e-9).all()


def test_probabilidades_somam_um(motor):
    partida = motor.nova_partida()
    for _ in range(5):
        partida.responder(partida.proxima_pergunta(), 1.0)
        assert partida.probabilidades.sum() == pytest.approx(1.0)


def test_nao_sei_nao_muda_nada(motor):
    partida = motor.nova_partida()
    antes = partida.probabilidades.copy()
    partida.responder(0, 0.5)
    np.testing.assert_allclose(partida.probabilidades, antes)


def test_bate_com_bernoulli_naive_bayes_do_scikit_learn(base):
    """Nossa implementação "do zero" deve dar o MESMO resultado da biblioteca.

    Com taxa de erro igual (ε) para todas as perguntas, o motor é exatamente
    um Bernoulli Naive Bayes com suavização alpha, em que (1+α)/(1+2α) = 1-ε.
    """
    erro = 0.05
    binaria = (base.matriz > 0.5).astype(float)
    base_simples = BaseDeConhecimento(base.nomes, base.titulos, base.perguntas, binaria,
                                      np.full(base.n_perguntas, erro))
    motor = MotorAkinator(base_simples)
    alpha = erro / (1 - 2 * erro)
    sklearn_nb = BernoulliNB(alpha=alpha, binarize=None).fit(binaria, np.arange(base.n_campeoes))

    rng = np.random.default_rng(0)
    respostas = rng.integers(0, 2, base.n_perguntas).astype(float)
    partida = motor.nova_partida()
    for indice, resposta in enumerate(respostas):
        partida.responder(indice, resposta)

    esperado = sklearn_nb.predict_proba(respostas.reshape(1, -1))[0]
    np.testing.assert_allclose(partida.probabilidades, esperado, atol=1e-9)


# ---------------------------------------------------------------- regras do jogo
def test_acerta_todos_com_respostas_perfeitas(motor):
    resultado = avaliar(motor, np.random.default_rng(0), repeticoes=1, taxa_erro=0.0)
    # Só erra se o campeão tiver dados desconhecidos e o jogador "chutar" errado.
    assert resultado["acuracia"] >= 0.98


def test_nao_repete_perguntas(motor):
    partida = motor.nova_partida()
    feitas = []
    for _ in range(20):
        pergunta = partida.proxima_pergunta()
        assert pergunta not in feitas
        feitas.append(pergunta)
        partida.responder(pergunta, 0.0)


def test_responder_duas_vezes_da_erro(motor):
    partida = motor.nova_partida()
    partida.responder(0, 1.0)
    with pytest.raises(ValueError):
        partida.responder(0, 1.0)


def test_desfazer_volta_ao_estado_anterior(motor):
    partida = motor.nova_partida()
    partida.responder(partida.proxima_pergunta(), 1.0)
    antes = partida.probabilidades.copy()
    partida.responder(partida.proxima_pergunta(), 0.0)
    partida.desfazer()
    np.testing.assert_allclose(partida.probabilidades, antes)


def test_palpite_rejeitado_vai_a_zero(motor):
    partida = motor.nova_partida()
    favorito = partida.palpite()
    partida.rejeitar_palpite(favorito)
    assert partida.probabilidades[favorito] == 0.0
    assert partida.palpite() != favorito


def test_obriga_chute_no_limite_de_perguntas(base):
    motor = MotorAkinator(base, max_perguntas=5)
    partida = motor.nova_partida()
    for _ in range(5):
        partida.responder(partida.proxima_pergunta(), 0.5)
    assert partida.deve_chutar()


def test_salvar_e_carregar_partida(motor):
    jogador = JogadorSimulado(motor.base, 10, np.random.default_rng(1))
    partida = motor.nova_partida()
    for _ in range(4):
        pergunta = partida.proxima_pergunta()
        partida.responder(pergunta, jogador.responder(pergunta))
    partida.rejeitar_palpite(partida.palpite())

    copia = Partida.de_dict(motor, partida.para_dict())
    np.testing.assert_allclose(copia.probabilidades, partida.probabilidades)
    assert copia.historico == partida.historico
