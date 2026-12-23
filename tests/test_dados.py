"""Testes da etapa de carregamento e limpeza."""

from akinator.dados import carregar_bruto, limpar


def test_planilha_bruta_tem_os_problemas_conhecidos():
    bruto = carregar_bruto()
    assert bruto["nome"].duplicated().any()          # Kled duplicado
    assert "GnarBig" in set(bruto["id_api"])         # Mega Gnar


def test_limpeza_remove_duplicatas_e_formas_alternativas(df):
    assert not df["nome"].duplicated().any()
    assert "Mega Gnar" not in set(df["nome"])
    assert len(df) == 173


def test_regioes_preenchidas(df):
    assert df["regiao"].notna().all()
    assert df.loc[df["nome"] == "Bel'Veth", "regiao"].item() == "Vazio"


def test_complemento_cobre_todos_os_campeoes(df):
    assert df["genero"].notna().all()
    assert set(df["genero"]) <= {"Masculino", "Feminino", "Indefinido"}


def test_limpar_nao_altera_o_original():
    bruto = carregar_bruto()
    antes = bruto.copy()
    limpar(bruto)
    assert bruto.equals(antes)


def test_ano_de_lancamento(df):
    assert df["ano_lancamento"].between(2009, 2030).all()
