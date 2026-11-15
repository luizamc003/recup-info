# -*- coding: utf-8 -*-
"""Rotulagem automática de sintomas e sujeito a partir do LEXICON.

Carrega spaCy e o modelo de embeddings, e expõe as funções usadas para
rotular o dataset de treino (identificar_sintomas, identificar_sujeito,
escolher_sintoma_predominante, preparar_respostas_rotuladas).

Uso (gera data/dataset_treino.jsonl a partir do dataset do Hugging Face):
    python -m src.rotulagem
"""
import json
import spacy
from datasets import load_dataset
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

from src.lexicon import LEXICON, PRIORIDADE_SINTOMAS

print("Carregando modelos...")
nlp = spacy.load("pt_core_news_sm")  # para NER e sujeito

print("Carregando modelo de embeddings...")
embedding_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")

# embeddings
print("Gerando embeddings do léxico...")
lexicon_embeddings = {
    label: embedding_model.encode(phrases, convert_to_tensor=True)
    for label, phrases in LEXICON.items()
}

# classificando
PESO_FRASE = 0.7
PESO_PALAVRA = 0.3

# threshold calibrado contra amostra_para_rotular.jsonl (ver avaliacao.py):
# 0.65 teve a melhor acurácia entre os valores testados (0.5 a 0.7) após a
# correção que combina similaridade de frase completa + palavra isolada.
THRESHOLD_PADRAO = 0.65


def identificar_sintomas(texto, thresholds=None):
    if thresholds is None:
        thresholds = {label: THRESHOLD_PADRAO for label in LEXICON.keys()}

    doc = nlp(texto.lower())
    palavras = [token.lemma_ for token in doc
                if token.pos_ in ['NOUN', 'ADJ', 'VERB'] and len(token.lemma_) > 2]

    if not palavras:
        return ["Desconhecido"]

    # sinal principal: a frase completa do usuário contra cada frase do léxico
    frase_embedding = embedding_model.encode([texto.lower()])
    # sinal secundário: palavras isoladas (lemas) contra as frases do léxico
    palavras_embeddings = embedding_model.encode(palavras)

    categorias_detectadas = []

    for label, phrases_embeddings in lexicon_embeddings.items():
        score_frase = cosine_similarity(frase_embedding, phrases_embeddings).max()
        score_palavra = cosine_similarity(palavras_embeddings, phrases_embeddings).max()
        score_final = PESO_FRASE * score_frase + PESO_PALAVRA * score_palavra

        if score_final >= thresholds.get(label, 0.5):
            categorias_detectadas.append(label)

    return categorias_detectadas if categorias_detectadas else ["Desconhecido"]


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


def escolher_sintoma_predominante(item):
    sintomas = item.get("sintomas", [])
    if not sintomas or sintomas == ["Desconhecido"]:
        return "Desconhecido"

    for categoria in PRIORIDADE_SINTOMAS:
        if categoria in sintomas:
            return categoria

    return sintomas[0]


# preparando dataset
def preparar_respostas_rotuladas(hf_dataset_name="orion-research/mental-health-pt_BR", limit=12000):
    print("Carregando dataset Hugging Face...")
    hf_dataset = load_dataset(hf_dataset_name, split="train")

    hf_dataset_list = [{"texto": x["input"], "resposta": x["output"]} for x in hf_dataset][:limit]

    rotulado = []
    for item in hf_dataset_list:
        sintomas = identificar_sintomas(item["texto"])
        sujeito = identificar_sujeito(item["texto"])
        rotulado.append({
            "texto": item["texto"],
            "resposta": item["resposta"],
            "sintomas": sintomas,
            "sujeito": sujeito
        })

    return rotulado


def filtrar_sintomas_desconhecidos(dataset):
    return [item for item in dataset if item["sintomas"] != ["Desconhecido"]]


if __name__ == "__main__":
    output_file = "data/dataset_treino.jsonl"

    rotulado = preparar_respostas_rotuladas(limit=12000)
    print(f"Dataset original: {len(rotulado)} exemplos")

    rotulado_filtrado = filtrar_sintomas_desconhecidos(rotulado)
    print(f"Dataset filtrado: {len(rotulado_filtrado)} exemplos")
    print(f"Removidos: {len(rotulado) - len(rotulado_filtrado)} exemplos com sintoma desconhecido")

    for item in rotulado_filtrado:
        item["sintoma"] = escolher_sintoma_predominante(item)
        if "sintomas" in item:
            del item["sintomas"]

    contagem_sintomas = {}
    for item in rotulado_filtrado:
        sintoma = item["sintoma"]
        contagem_sintomas[sintoma] = contagem_sintomas.get(sintoma, 0) + 1

    print("\nDistribuição dos sintomas:")
    for sintoma, quantidade in contagem_sintomas.items():
        print(f"   {sintoma}: {quantidade} exemplos")

    print(f"\nSalvando {len(rotulado_filtrado)} exemplos em '{output_file}'...")
    with open(output_file, "w", encoding="utf-8") as f:
        for d in rotulado_filtrado:
            json.dump(d, f, ensure_ascii=False)
            f.write("\n")

    print("Pipeline de classificação e filtragem concluído!")
