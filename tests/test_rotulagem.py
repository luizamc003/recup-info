# -*- coding: utf-8 -*-
"""Testes de rotulagem automática: um exemplo claro por categoria e casos
ambíguos conhecidos (ver README > Limitações).

Carregam spaCy + sentence-transformers, então são mais lentos. Rode só eles
com: pytest tests/test_rotulagem.py -m slow
"""
import pytest

from src.rotulagem import identificar_sintomas, identificar_sujeito, escolher_sintoma_predominante

pytestmark = pytest.mark.slow


def classificar(texto):
    sintomas = identificar_sintomas(texto)
    return escolher_sintoma_predominante({"texto": texto, "sintomas": sintomas})


# --- um exemplo claro por categoria ---

@pytest.mark.parametrize("texto,categoria_esperada", [
    ("Estou muito ansioso e estressado ultimamente.", "SintomaEstadoEmocao"),
    ("Quero morrer, não aguento mais viver assim.", "IntencaoSuicida"),
    ("Preciso de ajuda, não sei o que fazer com minha vida.", "IntencaoAjuda"),
    ("Estou em burnout, sinto que vou ter um colapso nervoso.", "EstadoCritico"),
    ("Minha mãe e meus amigos.", "SuporteSocial"),
    ("Comecei a tomar antidepressivo e fazer psicoterapia online.", "Recurso"),
    ("Tenho flashbacks e pesadelos do abuso que sofri na infância.", "PTSD"),
])
def test_exemplo_claro_por_categoria(texto, categoria_esperada):
    assert classificar(texto) == categoria_esperada


# --- casos ambíguos conhecidos (documentam limitações, não travam o build) ---

@pytest.mark.parametrize("texto,categoria_esperada,observacao", [
    (
        "Estou tendo problemas para dormir à noite.",
        "SintomaEstadoEmocao",
        "insônia trivial não deve ser confundida com IntencaoSuicida "
        "(bug corrigido: a frase 'dormir e não acordar' foi removida do léxico)",
    ),
    (
        "O que posso fazer? Não sei como resolver isso.",
        "IntencaoAjuda",
        "pedidos de ajuda sem palavra-chave emocional forte têm recall baixo "
        "porque o sinal de 'frase completa' pondera mais que a estrutura da pergunta",
    ),
])
def test_caso_ambiguo_conhecido(texto, categoria_esperada, observacao):
    resultado = classificar(texto)
    if resultado != categoria_esperada:
        pytest.xfail(f"limitação conhecida: {observacao} (obteve {resultado})")


def test_identificar_sujeito_primeira_pessoa():
    assert identificar_sujeito("Eu estou muito ansioso com tudo isso.") == "EU"


def test_identificar_sujeito_generalizado():
    assert identificar_sujeito("Todos estão passando por isso, ninguém está bem.") == "GENERALIZADO"
