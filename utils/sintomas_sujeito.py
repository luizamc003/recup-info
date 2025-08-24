# -*- coding: utf-8 -*-
import csv
import json
import spacy
from datasets import load_dataset

# =========================================================
# 1. Configurações
# =========================================================
LABELS_NER = [
    "SintomaEmocional", "EmocaoNegativa", "IntencaoSuicida", "EstadoCritico",
    "SuporteSocial", "Recurso", "PTSD", "IntencaoAjuda",
    "EU", "OUTRA_PESSOA", "GENERALIZADO"
]

LEXICON = {
    "SintomaEmocional": ["ansiedade", "nervoso", "irritado", "insônia", "medo", "desânimo", "apatia", "desespero"],
    "EmocaoNegativa": ["triste", "culpa", "vazio", "solidão", "ódio", "fracasso", "vergonha"],
    "IntencaoSuicida": ["quero morrer", "não aguento mais", "me matar", "suicídio", "acabar com tudo"],
    "IntencaoAjuda": ["preciso de ajuda", "me ajuda", "quero conversar", "não sei o que fazer"],
    "EstadoCritico": ["esgotado", "exausto", "sem esperança", "desesperado", "sem forças", "cansei de tudo"],
    "SuporteSocial": ["mãe", "pai", "amigo", "familia", "terapeuta", "psicólogo", "namorado", "esposa"],
    "Recurso": ["terapia", "psiquiatra", "tratamento", "remédio", "medicação", "antidepressivo", "centro de saúde mental"]
}

nlp = spacy.load("pt_core_news_sm")

# =========================================================
# 2. Função para carregar CSV local
# =========================================================
def load_dataset_local(caminho_csv):
    dataset = []
    with open(caminho_csv, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if row:
                frase = row[0].strip()
                dataset.append({"text": frase})
    return dataset

# =========================================================
# 3. Função para identificar sintoma
# =========================================================
def identificar_sintoma(texto):
    texto_lower = texto.lower()
    for label, palavras in LEXICON.items():
        for palavra in palavras:
            if palavra in texto_lower:
                return label
    return None

# =========================================================
# 4. Função para identificar sujeito
# =========================================================
def identificar_sujeito(texto):
    doc = nlp(texto.lower())
    contagem = {"EU": 0, "OUTRA_PESSOA": 0, "GENERALIZADO": 0}

    for token in doc:
        if token.pos_ == "PRON":
            person = token.morph.get("Person")
            if "1" in person:
                contagem["EU"] += 1
            elif "2" in person or "3" in person:
                contagem["OUTRA_PESSOA"] += 1
        if token.text.lower() in ["ninguém", "alguém", "pessoas", "todos", "todo", "qualquer"]:
            contagem["GENERALIZADO"] += 1

    sujeito_final = max(contagem, key=contagem.get)
    return sujeito_final

# =========================================================
# 5. Pipeline de anotação
# =========================================================
def process_dataset(dataset):
    anotacoes = []
    for exemplo in dataset:
        texto = exemplo["text"]
        sintoma = identificar_sintoma(texto)
        sujeito = identificar_sujeito(texto)
        anotacoes.append({
            "texto": texto,
            "sintoma": sintoma,
            "sujeito_predominante": sujeito
        })
    return anotacoes

# =========================================================
# 6. Main
# =========================================================
if __name__ == "__main__":
    print("Carregando dataset local DepreRedditBR.csv...")
    depred_dataset = load_dataset_local("dataset.csv")

    print("Carregando dataset Hugging Face mental-health-pt_BR...")
    hf_dataset = load_dataset("orion-research/mental-health-pt_BR", split="train")
    # hf_dataset_list = [{"text": x["input"]} for x in hf_dataset]
    
    # Converter para lista e limitar a 500 exemplos
    hf_dataset_list = [{"text": x["input"]} for x in hf_dataset][:20]

    # Unir com seu dataset local
    full_dataset = depred_dataset + hf_dataset_list


    # Unir datasets
    full_dataset = depred_dataset + hf_dataset_list


    # Processar
    print("Processando anotações de sintoma e sujeito...")
    anotacoes = process_dataset(full_dataset)

    # Salvar JSON
    output_file = "anotacoes_sintomas_sujeito.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(anotacoes, f, indent=4, ensure_ascii=False)

    print(f"✅ Pipeline concluído! Arquivo salvo em '{output_file}'")
