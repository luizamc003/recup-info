# -*- coding: utf-8 -*-
import json
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Configurações
MODEL_PATH = "./t5-apoio-emocional"
DATASET_TESTE = "dataset_teste.jsonl"
NUM_EXEMPLOS = 10  # Número de exemplos para mostrar

# Carregar modelo e tokenizer
print("Carregando modelo...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, legacy=False)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Função de geração
def gerar_resposta(texto, sintoma="Desconhecido", sujeito="EU", max_length=128):
    input_text = f"Sintoma: {sintoma}. Sujeito: {sujeito}. Texto: {texto}"
    inputs = tokenizer(
        input_text, 
        return_tensors="pt", 
        truncation=True, 
        max_length=512
    ).to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            num_beams=4,
            early_stopping=True,
            temperature=0.7,
            do_sample=True
        )
    
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# Carregar e mostrar exemplos do dataset de teste
print(f"\nMostrando {NUM_EXEMPLOS} exemplos do dataset de teste:\n")
print("=" * 100)

with open(DATASET_TESTE, "r", encoding="utf-8") as f:
    linhas = f.readlines()[:NUM_EXEMPLOS]

for i, linha in enumerate(linhas):
    data = json.loads(linha)
    texto = data["texto"]
    sintoma = data.get("sintoma", "Desconhecido")
    sujeito = data.get("sujeito", "EU")
    resposta_real = data["resposta"]
    
    # Gerar resposta
    resposta_gerada = gerar_resposta(texto, sintoma, sujeito)
    
    print(f"\nEXEMPLO {i+1}:")
    print(f"  Texto: {texto}")
    print(f"  Sintoma: {sintoma}")
    print(f"  Sujeito: {sujeito}")
    print(f"  Resposta Real: {resposta_real}")
    print(f"  Resposta Gerada: {resposta_gerada}")
    print("=" * 100)

# Gerar respostas para inputs customizados
CUSTOM_EXAMPLES = [
    "Estou me sentindo muito ansioso ultimamente",
    "Minha mãe está com depressão e não sei como ajudar",
    "As pessoas deveriam falar mais sobre saúde mental"
]

print(f"\n\n TESTE COM EXEMPLOS CUSTOMIZADOS:")
print("=" * 100)

for i, texto in enumerate(CUSTOM_EXAMPLES):
    # Identificar sintoma e sujeito (simulação - na prática usaríamos os módulos de classificação)
    if "ansioso" in texto.lower():
        sintoma = "SintomaEmocional"
    elif "depressão" in texto.lower():
        sintoma = "EmocaoNegativa"
    else:
        sintoma = "Desconhecido"
    
    if "minha mãe" in texto.lower():
        sujeito = "OUTRA_PESSOA"
    elif "pessoas" in texto.lower():
        sujeito = "GENERALIZADO"
    else:
        sujeito = "EU"
    
    resposta_gerada = gerar_resposta(texto, sintoma, sujeito)
    
    print(f"\nEXEMPLO PERSONALIZADO {i+1}:")
    print(f" Texto: {texto}")
    print(f" Sintoma detectado: {sintoma}")
    print(f" Sujeito detectado: {sujeito}")
    print(f" Resposta Gerada: {resposta_gerada}")
    print("=" * 100)