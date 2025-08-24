# -*- coding: utf-8 -*-
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import evaluate
import json

# Configurações
MODEL_PATH = "./t5-apoio-emocional"
MAX_INPUT_LENGTH = 512

print("Iniciando avaliação do modelo...")

# Carregar tokenizer e modelo
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, legacy=False)
modelo = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH).eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
modelo.to(device)

# Função de geração
def gerar_apoio_emocional(texto, sintoma="Desconhecido", sujeito="EU", max_length=128):
    input_text = f"Sintoma: {sintoma}. Sujeito: {sujeito}. Texto: {texto}"
    inputs = tokenizer(
        input_text, 
        return_tensors="pt", 
        truncation=True, 
        padding=True, 
        max_length=MAX_INPUT_LENGTH
    ).to(device)

    with torch.no_grad():
        outputs = modelo.generate(
            **inputs,
            max_length=max_length,
            num_beams=4,
            early_stopping=True,
            temperature=0.7,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# =========================================================
# Carregar dataset de teste (exemplo: jsonl)
# =========================================================
DATASET_TESTE = "dataset_teste.jsonl"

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
