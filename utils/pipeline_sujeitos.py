# -*- coding: utf-8 -*-
import csv
import json
import spacy
from datasets import load_dataset

# =========================================================
# 1. Configurações e léxico de sintomas
# =========================================================
LABELS_NER = [
    "SintomaEmocional", "EmocaoNegativa", "IntencaoSuicida", "EstadoCritico",
    "SuporteSocial", "Recurso", "PTSD", "IntencaoAjuda"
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

# Carregar spaCy para análise de sujeito
nlp = spacy.load("pt_core_news_sm")

# =========================================================
# 2. Funções auxiliares
# =========================================================
def identificar_sintoma(texto):
    texto_lower = texto.lower()
    contagem = {label: 0 for label in LEXICON.keys()}
    primeira_ocorrencia = {}

    for label, palavras in LEXICON.items():
        for palavra in palavras:
            if palavra in texto_lower:
                contagem[label] += 1
                if label not in primeira_ocorrencia:
                    # guardar posição da primeira ocorrência
                    primeira_ocorrencia[label] = texto_lower.find(palavra)

    # Nenhum sintoma identificado
    if all(v == 0 for v in contagem.values()):
        return "Desconhecido"

    # Pegar o(s) com maior frequência
    max_freq = max(contagem.values())
    candidatos = [label for label, qtd in contagem.items() if qtd == max_freq]

    if len(candidatos) == 1:
        return candidatos[0]

    # Se empate, pega o que apareceu primeiro no texto
    candidatos.sort(key=lambda x: primeira_ocorrencia.get(x, float("inf")))
    return candidatos[0]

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

    return max(contagem, key=contagem.get)

# =========================================================
# 3. Função para carregar CSV local
# =========================================================
def load_dataset_local(caminho_csv, limit=None):
    dataset = []
    with open(caminho_csv, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            if row:
                # Criar um dicionário em vez de string simples
                dataset.append({"texto": row[0].strip()})
            if limit and i + 1 >= limit:
                break
    return dataset

# =========================================================
# 4. Preparar dataset combinado
# =========================================================
# =========================================================
# 4. Preparar dataset combinado (CORRIGIDA)
# =========================================================
def preparar_dataset(local_csv_path, hf_dataset_name="orion-research/mental-health-pt_BR", hf_limit=500):
    # Dataset local
    print("Carregando dataset local...")
    local_dataset = load_dataset_local(local_csv_path)

    # Dataset Hugging Face - COM VERIFICAÇÃO DE ESTRUTURA
    print("Carregando dataset Hugging Face...")
    hf_dataset = load_dataset(hf_dataset_name, split="train")
    
    # Verificar a estrutura do dataset
    print(f"Tipo do primeiro item: {type(hf_dataset[0])}")
    print(f"Primeiro item: {hf_dataset[0]}")
    
    # Processar de acordo com a estrutura real
    hf_dataset_list = []
    for i, item in enumerate(hf_dataset):
        if i >= hf_limit:
            break
            
        # Diferentes possíveis estruturas do dataset
        if isinstance(item, dict) and "input" in item and "output" in item:
            # Estrutura esperada: dicionário com input/output
            hf_dataset_list.append({"texto": item["input"], "resposta": item["output"]})
        elif isinstance(item, dict) and "text" in item:
            # Estrutura alternativa: dicionário com text
            hf_dataset_list.append({"texto": item["text"], "resposta": ""})
        elif isinstance(item, str):
            # Se for apenas texto simples
            hf_dataset_list.append({"texto": item, "resposta": ""})
        else:
            # Outras estruturas - adicionar como está
            hf_dataset_list.append({"texto": str(item), "resposta": ""})

    # Combinar
    full_dataset = []
    for item in local_dataset:
        item["resposta"] = ""  # sem resposta disponível
        item["sintoma"] = identificar_sintoma(item["texto"])
        item["sujeito"] = identificar_sujeito(item["texto"])
        full_dataset.append(item)

    for item in hf_dataset_list:
        item["sintoma"] = identificar_sintoma(item["texto"])
        item["sujeito"] = identificar_sujeito(item["texto"])
        full_dataset.append(item)

    return full_dataset
# =========================================================
# 5. Main
# =========================================================
if __name__ == "__main__":
    output_file = "dataset_preparado_final.jsonl"
    dataset_completo = preparar_dataset("dataset.csv", hf_limit=10)

    print(f"Salvando {len(dataset_completo)} exemplos em '{output_file}'...")
    with open(output_file, "w", encoding="utf-8") as f:
        for d in dataset_completo:
            json.dump(d, f, ensure_ascii=False)
            f.write("\n")

    print("Pipeline de preparação concluído!")
