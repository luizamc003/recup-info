# -*- coding: utf-8 -*-
"""Avalia a rotulagem automática (léxico) contra rótulos manuais.

Reclassifica cada texto com rotulagem.identificar_sintomas na hora da
avaliação (não usa o campo 'sintoma_automatico' congelado no jsonl), para
que o relatório sempre reflita a versão atual do léxico/lógica.

Uso:
    python -m src.avaliacao --input data/amostra_para_rotular.jsonl
"""
import json
import argparse
from collections import defaultdict

from sklearn.metrics import classification_report, confusion_matrix

from src.rotulagem import identificar_sintomas, escolher_sintoma_predominante


def carregar(path):
    automatico, manual = [], []
    pendentes = 0
    with open(path, encoding="utf-8") as f:
        for linha in f:
            linha = linha.strip()
            if not linha:
                continue
            item = json.loads(linha)
            if not item.get("sintoma_manual"):
                pendentes += 1
                continue
            sintomas = identificar_sintomas(item["texto"])
            predito = escolher_sintoma_predominante({"texto": item["texto"], "sintomas": sintomas})
            automatico.append(predito)
            manual.append(item["sintoma_manual"])

    if pendentes:
        print(f"Aviso: {pendentes} exemplos sem 'sintoma_manual' preenchido foram ignorados.\n")

    return automatico, manual


def imprimir_matriz_confusao(y_true, y_pred, labels):
    matriz = confusion_matrix(y_true, y_pred, labels=labels)
    largura = max(len(l) for l in labels) + 2

    print("Matriz de confusão (linhas = manual, colunas = automático):\n")
    cabecalho = " " * largura + "".join(f"{l[:8]:>10}" for l in labels)
    print(cabecalho)
    for i, linha_label in enumerate(labels):
        linha = f"{linha_label:<{largura}}" + "".join(f"{v:>10}" for v in matriz[i])
        print(linha)
    print()


def principais_confusoes(y_true, y_pred, top=10):
    contagem = defaultdict(int)
    for t, p in zip(y_true, y_pred):
        if t != p:
            contagem[(t, p)] += 1

    pares = sorted(contagem.items(), key=lambda x: -x[1])[:top]
    if not pares:
        print("Nenhum erro encontrado — o léxico acertou 100% da amostra manual.")
        return

    print(f"Top {len(pares)} confusões mais frequentes (manual -> automático):")
    for (t, p), c in pares:
        print(f"   {t} -> {p}: {c} vezes")
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/amostra_para_rotular.jsonl")
    args = parser.parse_args()

    automatico, manual = carregar(args.input)

    if not manual:
        print("Nenhum exemplo rotulado manualmente encontrado. Preencha 'sintoma_manual' antes de avaliar.")
        return

    labels = sorted(set(manual) | set(automatico))

    print(f"Exemplos avaliados: {len(manual)}\n")

    print("Relatório de classificação (precisão/recall/F1 por categoria):\n")
    print(classification_report(manual, automatico, labels=labels, zero_division=0))

    imprimir_matriz_confusao(manual, automatico, labels)
    principais_confusoes(manual, automatico)


if __name__ == "__main__":
    main()
