# -*- coding: utf-8 -*-
import json

print("Analisando o dataset preparado.jsonl:")

with open("dataset_preparado.jsonl", "r", encoding="utf-8") as f:
    linhas = f.readlines()

print(f" Total de exemplos: {len(linhas)}")

# Verificar a estrutura dos dados
respostas_vazias = 0
for i, linha in enumerate(linhas[:10]):  # Primeiras 10 linhas
    data = json.loads(linha)
    print(f"\nExemplo {i+1}:")
    print(f"   Texto: {data['texto'][:60]}...")
    print(f"   Resposta: '{data.get('resposta', 'N/A')}'")
    print(f"   Sintoma: {data.get('sintoma', 'N/A')}")
    print(f"   Sujeito: {data.get('sujeito', data.get('sujeito_predominante', 'N/A'))}")
    
    if not data.get('resposta', '').strip():
        respostas_vazias += 1

print(f"\nRespostas vazias: {respostas_vazias}/{len(linhas)}")