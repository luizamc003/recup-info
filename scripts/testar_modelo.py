# -*- coding: utf-8 -*-
"""Avalia o modelo T5 treinado com BLEU/ROUGE/METEOR contra data/dataset_teste.jsonl.

Uso (a partir da raiz do projeto):
    python scripts/testar_modelo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import evaluate
import json

from src.treino import gerar_apoio as gerar_apoio_emocional

print("Iniciando avaliação do modelo...")

# =========================================================
# Carregar dataset de teste (exemplo: jsonl)
# =========================================================
DATASET_TESTE = "data/dataset_teste.jsonl"

referencias = []
predicoes = []

print("Carregando dataset de teste...")
with open(DATASET_TESTE, "r", encoding="utf-8") as f:
    for linha in f:
        item = json.loads(linha)
        texto = item["texto"]
        sintoma = item.get("sintoma", "Desconhecido")
        sujeito = item.get("sujeito", "EU")
        resposta_real = item["resposta"]

        resposta_gerada = gerar_apoio_emocional(texto, sintoma, sujeito)
        
        referencias.append([resposta_real])  # precisa ser lista de listas
        predicoes.append(resposta_gerada)

print("Respostas geradas para avaliação!")

# =========================================================
# Métricas
# =========================================================
metrics = {
    "BLEU": evaluate.load("bleu"),
    "ROUGE": evaluate.load("rouge"),
    "METEOR": evaluate.load("meteor"),
}

resultados = {}
for nome, metrica in metrics.items():
    print(f"Calculando {nome}...")
    score = metrica.compute(predictions=predicoes, references=referencias)
    resultados[nome] = score

print("\nResultados da Avaliação:")
for nome, valor in resultados.items():
    print(f"{nome}: {valor}")
