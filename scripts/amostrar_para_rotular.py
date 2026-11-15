# -*- coding: utf-8 -*-
"""Sorteia uma amostra do dataset rotulado automaticamente para rotulagem manual.

Uso (a partir da raiz do projeto):
    python scripts/amostrar_para_rotular.py --input data/dataset_treino.jsonl
"""
import json
import random
import argparse

CATEGORIAS = [
    "SintomaEstadoEmocao", "IntencaoSuicida", "IntencaoAjuda",
    "EstadoCritico", "SuporteSocial", "Recurso", "PTSD", "Desconhecido"
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/dataset_treino.jsonl")
    parser.add_argument("--output", default="data/amostra_para_rotular.jsonl")
    parser.add_argument("--n", type=int, default=250, help="tamanho da amostra")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        dataset = [json.loads(linha) for linha in f]

    random.seed(args.seed)
    amostra = random.sample(dataset, min(args.n, len(dataset)))

    with open(args.output, "w", encoding="utf-8") as f:
        for item in amostra:
            f.write(json.dumps({
                "texto": item["texto"],
                "sintoma_automatico": item["sintoma"],
                "sintoma_manual": ""  # preencha com uma das categorias listadas abaixo
            }, ensure_ascii=False) + "\n")

    print(f"Amostra de {len(amostra)} exemplos salva em '{args.output}'.")
    print("\nPreencha o campo 'sintoma_manual' em cada linha com uma destas categorias:")
    for c in CATEGORIAS:
        print(f"  - {c}")
    print("\nDica: abra o arquivo em um editor de texto/JSON e edite linha por linha.")


if __name__ == "__main__":
    main()
