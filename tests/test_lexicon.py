# -*- coding: utf-8 -*-
"""Testes estruturais do léxico (rápidos, sem carregar modelos)."""
from src.lexicon import LEXICON, PRIORIDADE_SINTOMAS


def test_todas_categorias_tem_prioridade_definida():
    assert set(LEXICON.keys()) == set(PRIORIDADE_SINTOMAS)


def test_nenhuma_categoria_vazia():
    for categoria, frases in LEXICON.items():
        assert len(frases) > 0, f"{categoria} não deveria estar vazia"


def test_sem_frases_duplicadas_na_mesma_categoria():
    for categoria, frases in LEXICON.items():
        assert len(frases) == len(set(frases)), f"{categoria} tem frases duplicadas"


def test_intencao_suicida_e_a_maior_prioridade():
    assert PRIORIDADE_SINTOMAS[0] == "IntencaoSuicida"


def test_frase_dormir_e_nao_acordar_nao_esta_mais_no_lexico():
    # essa frase causava falso positivo grave: "dormir" sozinho tem alta
    # similaridade com ela, classificando qualquer menção trivial de
    # insônia como intenção suicida (ver README > Limitações).
    assert "dormir e não acordar" not in LEXICON["IntencaoSuicida"]
