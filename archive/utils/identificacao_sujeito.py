import re
import json
import spacy
from datasets import load_dataset

# =========================================================
# 1. MODELOS BASE
# =========================================================
# Carregar spaCy para análise linguística
nlp_spacy = spacy.load("pt_core_news_sm")

# =========================================================
# 2. FUNÇÃO DE SUJEITO PREDOMINANTE
# =========================================================
def sujeito_predominante(texto: str) -> str:
    doc = nlp_spacy(texto)
    contagem = {"EU": 0, "OUTRA_PESSOA": 0, "GENERALIZADO": 0}

    for token in doc:
        if token.pos_ == "PRON":
            person = token.morph.get("Person")
            if "1" in person:   # Eu, me, mim, nós
                contagem["EU"] += 1
            elif "2" in person: # Você, vocês, tu
                contagem["OUTRA_PESSOA"] += 1
            elif "3" in person: # Ele, ela, eles, delas
                contagem["OUTRA_PESSOA"] += 1

        if token.text.lower() in ["ninguém", "alguém", "pessoas", "todo", "todos", "qualquer"]:
            contagem["GENERALIZADO"] += 1

    sujeito_final = max(contagem, key=contagem.get)
    return sujeito_final

# =========================================================
# 3. FUNÇÃO DE ANOTAÇÃO (REGRA SIMPLES)
# =========================================================
def rule_based_annotate(text):
    annotations = []
    pronouns = {
        r"\b(eu|meu|minha|mim|comigo)\b": "EU",
        r"\b(ele|ela|dele|dela)\b": "OUTRA_PESSOA",
        r"\b(você|vocês|tu|teu|sua)\b": "OUTRA_PESSOA",
        r"\b(ninguém|alguém|pessoas|todos|todo)\b": "GENERALIZADO",
    }

    for pattern, label in pronouns.items():
        for match in re.finditer(pattern, text, re.IGNORECASE):
            annotations.append((match.start(), match.end(), label, 1.0, "rules"))

    return annotations

# =========================================================
# 4. FUSÃO DE ANOTAÇÕES
# =========================================================
def fuse_annotations(text, annotations_list):
    seen = set()
    dedup = []
    for ann in annotations_list:
        for a in ann:
            key = (a[0], a[1], a[2])
            if key not in seen:
                seen.add(key)
                dedup.append(a)

    return {
        "text": text,
        "entities": [{"start": s, "end": e, "label": lab, "score": sc, "source": src}
                     for (s, e, lab, sc, src) in dedup],
        "sujeito_predominante": sujeito_predominante(text)
    }
    
# importando csv
import csv

def load_dataset_local(caminho_csv):
    """
    Carrega dataset local do DepreRedditBR.csv
    Onde cada linha do arquivo corresponde a uma frase.
    Retorna uma lista de dicionários no formato:
    [{"text": "frase1"}, {"text": "frase2"}, ...]
    """
    dataset = []
    with open(caminho_csv, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if row:  # Ignora linhas vazias
                # Se tiver mais de 1 coluna por acidente, pega só a primeira
                frase = row[0].strip()
                dataset.append({"text": frase})
    return dataset

# =========================================================
# MAIN – CARREGA O DepreRedditBR E PROCESSA
# =========================================================
if __name__ == "__main__":
    # Carregar dataset local
    dataset = load_dataset_local("dataset.csv")

    anotacoes = []
    for exemplo in dataset:
        texto = exemplo["text"]

        # suas funções de anotação entram aqui:
        anns = [rule_based_annotate(texto)]
        fusao = fuse_annotations(texto, anns)

        anotacoes.append(fusao)

    # Salvar saída para visualização
    with open("amostra_visualizar.json", "w", encoding="utf-8") as f:
        json.dump(anotacoes, f, indent=4, ensure_ascii=False)

    print("✅ Processamento concluído! Arquivo salvo em 'amostra_visualizar.json'")

