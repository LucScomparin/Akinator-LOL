"""Objetos compartilhados pelos testes (fixtures do pytest).

scope="session" faz cada objeto ser criado uma única vez para todos os testes,
o que deixa a suíte bem mais rápida.
"""

import pytest

from akinator.dados import carregar_campeoes
from akinator.motor import MotorAkinator
from akinator.perguntas import construir_base


@pytest.fixture(scope="session")
def df():
    return carregar_campeoes()


@pytest.fixture(scope="session")
def base(df):
    return construir_base(df)


@pytest.fixture
def motor(base):
    # Sem modelos treinados: os testes do motor não dependem de arquivos salvos.
    return MotorAkinator(base)
