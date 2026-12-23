"""Testes da engenharia de atributos (matriz campeões x perguntas)."""

import numpy as np

from akinator.perguntas import grupos_indistinguiveis


def test_formato_da_matriz(base):
    assert base.matriz.shape == (base.n_campeoes, base.n_perguntas)
    assert set(np.unique(base.matriz)) <= {0.0, 0.5, 1.0}


def test_ids_unicos(base):
    ids = [p.id for p in base.perguntas]
    assert len(ids) == len(set(ids))


def test_todo_campeao_pode_ser_identificado(base):
    # Se dois campeões tivessem respostas idênticas, nenhum modelo os separaria.
    assert grupos_indistinguiveis(base) == []


def test_nenhuma_pergunta_inutil(base):
    for coluna in base.matriz.T:
        conhecidos = coluna[coluna != 0.5]
        assert conhecidos.min() != conhecidos.max()


def test_exemplos_conhecidos(base):
    def resposta(nome, id_pergunta):
        ids = [p.id for p in base.perguntas]
        return base.matriz[base.indice_do_campeao(nome), ids.index(id_pergunta)]

    assert resposta("Jinx", "alcance_distancia") == 1.0
    assert resposta("Darius", "alcance_distancia") == 0.0
    assert resposta("Darius", "regiao_noxus") == 1.0
    assert resposta("Ahri", "genero_feminino") == 1.0
    assert resposta("Teemo", "especie_yordle") == 1.0
    assert resposta("Kai'Sa", "nome_apostrofo") == 1.0
    assert resposta("Kindred", "genero_feminino") == 0.5   # indefinido


def test_busca_de_campeao_ignora_maiusculas(base):
    assert base.indice_do_campeao("  aHRi ") == base.indice_do_campeao("Ahri")
