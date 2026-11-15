# -*- coding: utf-8 -*-
"""Calibra o threshold de similaridade de cada categoria do léxico.

Usa a amostra rotulada manualmente (data/amostra_para_rotular.jsonl) como
referência: para cada categoria, varia o threshold e escolhe o valor que
maximiza o F1 binário (categoria vs. resto) considerando a hierarquia de
prioridade definida em src/lexicon.py.

Uso (a partir da raiz do projeto):
    python scripts/calibrar_thresholds.py --input data/amostra_para_rotular.jsonl
"""
import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import cosine_similarity

from src.lexicon import LEXICON, PRIORIDADE_SINTOMAS
from src.rotulagem import nlp, embedding_model, lexicon_embeddings, PESO_FRASE, PESO_PALAVRA


def scores_por_categoria(texto):
    """Calcula, para cada categoria, a mesma combinação frase+palavra usada
    em rotulagem.identificar_sintomas."""
    doc = nlp(texto.lower())
    palavras = [token.lemma_ for token in doc
                if token.pos_ in ['NOUN', 'ADJ', 'VERB'] and len(token.lemma_) > 2]

    if not palavras:
        return {label: 0.0 for label in LEXICON.keys()}

    frase_embedding = embedding_model.encode([texto.lower()])
    palavras_embeddings = embedding_model.encode(palavras)

    scores = {}
    for label, phrases_embeddings in lexicon_embeddings.items():
        score_frase = cosine_similarity(frase_embedding, phrases_embeddings).max()
        score_palavra = cosine_similarity(palavras_embeddings, phrases_embeddings).max()
        scores[label] = float(PESO_FRASE * score_frase + PESO_PALAVRA * score_palavra)

    return scores


def escolher_com_thresholds(scores, thresholds):
    detectadas = [label for label, score in scores.items() if score >= thresholds[label]]
    if not detectadas:
        return "Desconhecido"
    for categoria in PRIORIDADE_SINTOMAS:
        if categoria in detectadas:
            return categoria
    return detectadas[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/amostra_para_rotular.jsonl")
    parser.add_argument("--candidatos", type=float, nargs="+",
                         default=[0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7])
    args = parser.parse_args()

    exemplos = []
    with open(args.input, encoding="utf-8") as f:
        for linha in f:
            linha = linha.strip()
            if not linha:
                continue
            item = json.loads(linha)
            if item.get("sintoma_manual"):
                exemplos.append(item)

    print(f"Calculando scores de similaridade para {len(exemplos)} exemplos...")
    todos_scores = [scores_por_categoria(item["texto"]) for item in exemplos]
    rotulos_manuais = [item["sintoma_manual"] for item in exemplos]

    thresholds_otimos = {label: 0.5 for label in LEXICON.keys()}

    print("\nCalibrando threshold por categoria (maximizando F1 binário):\n")
    for label in LEXICON.keys():
        y_true = [1 if r == label else 0 for r in rotulos_manuais]
        melhor_f1 = -1
        melhor_threshold = 0.5

        for t in args.candidatos:
            y_pred = [1 if scores[label] >= t else 0 for scores in todos_scores]
            if sum(y_pred) == 0 and sum(y_true) == 0:
                f1 = 1.0
            else:
                f1 = f1_score(y_true, y_pred, zero_division=0)
            if f1 > melhor_f1:
                melhor_f1 = f1
                melhor_threshold = t

        thresholds_otimos[label] = melhor_threshold
        print(f"   {label:<20} threshold={melhor_threshold:.2f}  F1={melhor_f1:.2f}  (support={sum(y_true)})")

    print("\nAvaliação final com os thresholds calibrados e a hierarquia de prioridade:\n")
    y_true = rotulos_manuais
    y_pred = [escolher_com_thresholds(scores, thresholds_otimos) for scores in todos_scores]

    from sklearn.metrics import classification_report
    labels = sorted(set(y_true) | set(y_pred))
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0))

    acertos = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    print(f"Acurácia: {acertos / len(y_true):.2%}")

    print("\nThresholds sugeridos (copie para o código, se quiser fixá-los):")
    print(json.dumps(thresholds_otimos, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
