# -*- coding: utf-8 -*-
"""
Rotulação semiautomática para DepreRedditBR
Combina regras (léxicos) + zero-shot (XNLI) + heurísticas de sujeito.
Gera export para Label Studio/Doccano e para spaCy NER.

Uso:
  python rotulacao_semiautomatica_depreredditbr.py \
      --fonte csv --caminho_csv /caminho/depre_reddit.csv --coluna_texto text \
      --saida_base ./saida --max_linhas 5000

Ou, se já tiver o dataset no Hugging Face Datasets (exemplo fictício):
  python rotulacao_semiautomatica_depreredditbr.py \
      --fonte hf --dataset_nome nome/do/dataset --split train \
      --saida_base ./saida --max_linhas 5000
"""

import os
import re
import json
import argparse
import random
from typing import List, Dict, Tuple
from collections import defaultdict

import pandas as pd
from unidecode import unidecode
from tqdm import tqdm

from transformers import pipeline
from datasets import load_dataset

# ----------------------------
# 1) Configurações e léxicos
# ----------------------------
LABELS_NER = [
    "SintomaEmocional",
    "EmocaoNegativa",
    "IntencaoSuicida",
    "EstadoCritico",
    "SuporteSocial",
    "Recurso",
    "PTSD",
    "IntecaoAjuda",
    # Sujeito (modelamos como entidades para facilitar treino conjunto)
    "EU", "OUTRA_PESSOA", "GENERALIZADO"
]

# Léxico expandido para DepreRedditBR
LEXICON = {
    "SintomaEmocional": [
        # Ansiedade e derivados
        "ansiedade", "ansioso", "ansiosa", 
        "angustia", "angústia", "apreensao", "apreensão",
        "nervoso", "nervosa", "nervosismo", "irritado", "irritada", "irritabilidade",
        "insônia", "insonia", "sem dormir",
        "panico", "pânico", "ataque de panico", "ataque de pânico",
        "medo", "impaciencia", "impaciência",
        "desanimo", "desânimo", "apatico", "apática", "apatia",
        "desespero"
    ],

    "EmocaoNegativa": [
        "triste", "tristeza", "desanimo", "desânimo", 
        "culpa", "culpado", "culpada",
        "vazio", "sozinho", "sozinha", "solidão", "abandono",
        "me odeio", "ódio de mim", "odio de mim",
        "um lixo", "lixo", "inutil", "inútil", "fracasso", 
        "vergonha", "envergonhado", "envergonhada", 
        "fracassado", "fracassada"
    ],

    "IntencaoSuicida": [
        "quero morrer", "queria morrer", 
        "nao aguento mais", "não aguento mais",
        "não suporto mais", "nao suporto mais",
        "acabar com tudo", "chega acabou", "já era", "ja era",
        "me matar", "tirar a vida", 
        "suicidio", "suicídio",
        "acabou pra mim", "cansei de viver", "matar", "morrer"
    ],

    "IntencaoAjuda": [
        "preciso de ajuda", "quero ajuda", "me ajuda",
        "alguem me ouve", "alguém me ouve", 
        "quero conversar", "preciso conversar", "preciso desabafar",
        "nao sei o que fazer", "não sei o que fazer",
        "gostaria de falar", "quero desabafar"
    ],

    "EstadoCritico": [
        "esgotado", "esgotada", "exausto", "exausta",
        "esgotamento", "exaustão", 
        "sem esperança", "sem esperanca",
        "desesperanca", "desesperança", 
        "desesperado", "desesperada",
        "sobrecarregado", "sobrecarregada",
        "sem forças", "sem forcas",
        "cansei de tudo", "sem energia"
    ],

    "SuporteSocial": [
        "mae", "mãe", "pai", "papa",
        "irmao", "irmão", "irma", "irmã",
        "amigo", "amiga", "amigos",
        "familia", "família", 
        "terapeuta", "psicologo", "psicólogo",
        "psiquiatra", "namorado", "namorada",
        "marido", "esposa", "companheiro", "companheira",
        "filho", "filha", "filhos", "vizinhos", "colegas", "disse", "contou", "falou"
    ],

    "Recurso": [
        "terapia", "terapia online", "apoio psicologico", "apoio psicológico",
        "psicologo", "psicólogo", "psiquiatra", "consulta", "consultorio", "consultório",
        "tratamento", "tratamento psiquiatrico", "tratamento psicológico",
        "remedio", "remédio", "medicacao", "medicação",
        "antidepressivo", "ansiolitico", "ansiolítico",
        "centro de saude mental"
    ]
}


# Zero-shot: rótulos no nível de documento (multi-label via threshold)
LABELS_ZERO_SHOT = [
    "tristeza", "ansiedade", "depressao", "depressão",
    "ideacao suicida", "ideação suicida",
    "apoio social", "falta de apoio",
    "desesperanca", "desesperança", "esgotamento"
]

HYPOTHESIS_TEMPLATE = "Este texto expressa {}."

# Limiar de confiança zero-shot para aceitar um rótulo
ZS_THRESHOLD = 0.55

# Tamanhos/limites
MAX_ENTS_PER_TEXT = 40  # anti-explosão
MAX_TXTS = None         # limitado via CLI


# -----------------------------------
# 2) Utilidades de limpeza e busca
# -----------------------------------

def normalize_text(s: str) -> str:
    # normaliza sem acentos para facilitar match de léxicos
    return unidecode(s).lower()

def find_all_spans(text: str, needle: str) -> List[Tuple[int, int]]:
    """Encontra todas as ocorrências (case-insensitive, acento-insensitive) de needle em text.
       Retorna spans (start, end) em posições do texto original."""
    if not needle:
        return []
    # Versão sem acentos
    norm_text = normalize_text(text)
    norm_needle = normalize_text(needle)
    spans = []
    start = 0
    while True:
        idx = norm_text.find(norm_needle, start)
        if idx == -1:
            break
        # Mapear idx (sem acento) para índice aproximado no texto original
        # Heurística: usar slicing pela mesma quantidade de caracteres
        end = idx + len(norm_needle)
        # Aproximação: usar os índices diretamente (funciona bem para PT)
        spans.append((idx, end))
        start = idx + 1
    return spans


# -----------------------------------
# 3) Regras: pré-anotador por léxico
# -----------------------------------

def rule_based_annotate(text: str, lexicon: Dict[str, List[str]]) -> List[Tuple[int, int, str, float, str]]:
    """
    Retorna lista de entidades: (start, end, label, score, fonte)
    fonte: "rules"
    score: 1.0 por padrão nas regras
    """
    ents = []
    for label, kws in lexicon.items():
        for kw in kws:
            for (s, e) in find_all_spans(text, kw):
                ents.append((s, e, label, 1.0, "rules"))
                if len(ents) >= MAX_ENTS_PER_TEXT:
                    return ents
    # Heurísticas de sujeito (não por span preciso — aqui marcamos por presença local)
    lowered = normalize_text(text)
    if re.search(r"\beu\b|\bcomigo\b|\bme sinto\b|\bme sinto\b", lowered):
        ents.append((0, min(2, len(text)), "EU", 1.0, "rules"))
    # OUTRA_PESSOA: detecção simples de possessivos com parentes/familiares
    if re.search(r"\bminha mae\b|\bmeu pai\b|\bmeu irmao\b|\bminha irma\b|\bmeu amigo\b|\bminha amiga\b", lowered):
        ents.append((0, min(10, len(text)), "OUTRA_PESSOA", 1.0, "rules"))
    # GENERALIZADO
    if re.search(r"\bquando uma pessoa\b|\bas pessoas\b|\btodo mundo\b|\bqualquer um\b", lowered):
        ents.append((0, min(16, len(text)), "GENERALIZADO", 1.0, "rules"))

    return ents


# -----------------------------------
# 4) Zero-shot por documento
# -----------------------------------

def build_zero_shot_pipeline(device: int = -1):
    return pipeline(
        "zero-shot-classification",
        model="joeddav/xlm-roberta-large-xnli",
        device=device
    )

def zero_shot_labels(text: str, zspipe, labels: List[str], threshold: float = ZS_THRESHOLD):
    """
    Aplica zero-shot. Retorna dicionário {label: score} acima do limiar.
    """
    res = zspipe(text, candidate_labels=labels, hypothesis_template=HYPOTHESIS_TEMPLATE, multi_label=True)
    out = {}
    for lab, sc in zip(res["labels"], res["scores"]):
        if sc >= threshold:
            out[lab] = float(sc)
    return out


# -----------------------------------
# 5) Fusão de rótulos (regras + zero-shot)
# -----------------------------------

def fuse_annotations(text: str,
                     rule_ents: List[Tuple[int, int, str, float, str]],
                     zsl_dict: Dict[str, float]) -> Dict:
    """
    Combina spans de regras com rótulos do zero-shot (document-level).
    Estratégia:
      - Mantém spans de regras como estão.
      - Converte alguns rótulos de zero-shot em spans "amplos" (cobre o texto todo),
        apenas para marcar o documento com aquela categoria (útil em tarefas doc-level).
    """
    fused = list(rule_ents)

    # Mapeia rótulos doc-level para nossas labels NER quando fizer sentido
    map_zs_to_ner = {
        "tristeza": "EmocaoNegativa",
        "ansiedade": "SintomaEmocional",
        "depressao": "EmocaoNegativa",
        "depressão": "EmocaoNegativa",
        "ideacao suicida": "IntencaoSuicida",
        "ideação suicida": "IntencaoSuicida",
        "apoio social": "SuporteSocial",
        "falta de apoio": "SuporteSocial",  # você pode separar em outra label, se quiser
        "desesperanca": "EstadoCritico",
        "desesperança": "EstadoCritico",
        "esgotamento": "EstadoCritico"
    }

    for zs_lab, score in zsl_dict.items():
        if zs_lab in map_zs_to_ner:
            ner_lab = map_zs_to_ner[zs_lab]
            # Span amplo cobrindo todo o texto → indica que o doc expressa aquilo
            fused.append((0, len(text), ner_lab, float(score), "zero-shot"))
            if len(fused) >= MAX_ENTS_PER_TEXT:
                break

    # Deduplicação simples por (label, start, end, fonte)
    seen = set()
    dedup = []
    for s, e, lab, sc, src in fused:
        key = (s, e, lab, src)
        if key not in seen:
            dedup.append((s, e, lab, sc, src))
            seen.add(key)

    return {
        "text": text,
        "entities": [{"start": s, "end": e, "label": lab, "score": sc, "source": src}
                     for (s, e, lab, sc, src) in dedup]
    }


# -----------------------------------
# 6) Exportadores
# -----------------------------------

def export_label_studio(records: List[Dict], path_json: str):
    """
    Exporta em um JSON line-by-line aceitável pelo Label Studio (sequence labeling).
    Cada linha: {"text": ..., "entities": [{"start":..,"end":..,"label":..}]}
    """
    with open(path_json, "w", encoding="utf-8") as f:
        for r in records:
            ents = [{"start": e["start"], "end": e["end"], "label": e["label"]} for e in r["entities"]]
            out = {"text": r["text"], "entities": ents}
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

def export_doccano(records: List[Dict], path_jsonl: str):
    """
    Export JSONL simples (text + labels), compatível com Doccano (sequence labeling).
    """
    with open(path_jsonl, "w", encoding="utf-8") as f:
        for r in records:
            labels = [[e["start"], e["end"], e["label"]] for e in r["entities"]]
            out = {"text": r["text"], "labels": labels}
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

def export_spacy(records: List[Dict], path_json: str):
    """
    Exporta no formato esperado por scripts de treino spaCy (list of (text, {"entities":[(s,e,label),...]})).
    """
    spacy_data = []
    for r in records:
        ents = [(e["start"], e["end"], e["label"]) for e in r["entities"]]
        # Remover spans inválidos ou invertidos, se houver
        ents = [(s, e, lab) for (s, e, lab) in ents if 0 <= s < e <= len(r["text"])]
        spacy_data.append([r["text"], {"entities": ents}])
    with open(path_json, "w", encoding="utf-8") as f:
        json.dump(spacy_data, f, ensure_ascii=False, indent=2)


# -----------------------------------
# 7) Carregadores de dados
# -----------------------------------

def load_from_csv(path: str, text_col: str = None, max_rows: int = None):
    import pandas as pd
    try:
        # tenta ler como CSV com pandas
        df = pd.read_csv(path)
        if text_col is None:
            text_col = df.columns[0]  # pega a primeira coluna se não informado
        textos = [str(t) for t in df[text_col].fillna("").tolist()]
    except Exception:
        # fallback: ler como txt linha a linha
        with open(path, "r", encoding="utf-8") as f:
            textos = [linha.strip() for linha in f if linha.strip()]
    if max_rows:
        textos = textos[:max_rows]
    return textos



def load_from_hf(dataset_name: str, split: str = "train", text_col: str = "text", max_rows: int = None) -> List[str]:
    ds = load_dataset(dataset_name, split=split)
    if text_col not in ds.column_names:
        raise ValueError(f"Coluna {text_col} não encontrada no dataset {dataset_name}/{split}.")
    texts = [str(x) for x in ds[text_col]]
    if max_rows:
        texts = texts[:max_rows]
    texts = [t for t in texts if t.strip()]
    return texts


# -----------------------------------
# 8) Main
# -----------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fonte", choices=["csv", "hf"], required=True,
                        help="Origem dos dados: csv (local) ou hf (Hugging Face Datasets).")
    parser.add_argument("--caminho_csv", type=str, default=None, help="Caminho do CSV local.")
    parser.add_argument("--coluna_texto", type=str, default="text", help="Nome da coluna de texto.")
    parser.add_argument("--dataset_nome", type=str, default=None, help="Nome do dataset no HF.")
    parser.add_argument("--split", type=str, default="train", help="Split do dataset HF.")
    parser.add_argument("--saida_base", type=str, default="./saida", help="Pasta de saída.")
    parser.add_argument("--max_linhas", type=int, default=3000, help="Máximo de textos a processar.")
    parser.add_argument("--device", type=int, default=-1, help="CUDA id (>=0) ou CPU (-1).")
    parser.add_argument("--zs_threshold", type=float, default=ZS_THRESHOLD, help="Limiar do zero-shot.")
    args = parser.parse_args()

    os.makedirs(args.saida_base, exist_ok=True)

    # Carrega textos
    if args.fonte == "csv":
        if not args.caminho_csv:
            raise ValueError("Informe --caminho_csv quando fonte=csv.")
        textos = load_from_csv(args.caminho_csv, max_rows=args.max_linhas)
    else:
        if not args.dataset_nome:
            raise ValueError("Informe --dataset_nome quando fonte=hf.")
        textos = load_from_hf(args.dataset_nome, split=args.split, text_col=args.coluna_texto, max_rows=args.max_linhas)

    # Zero-shot pipeline
    zspipe = build_zero_shot_pipeline(device=args.device)

    # Processamento
    registros = []
    for t in tqdm(textos, desc="Processando"):
        rb = rule_based_annotate(t, LEXICON)
        zs = zero_shot_labels(t, zspipe, LABELS_ZERO_SHOT, threshold=args.zs_threshold)
        fused = fuse_annotations(t, rb, zs)
        registros.append(fused)

    # Filtrar textos sem nenhuma entidade (opcional)
    registros_filtrados = [r for r in registros if len(r["entities"]) > 0]

    # Exports
    path_ls = os.path.join(args.saida_base, "labelstudio.jsonl")
    path_dc = os.path.join(args.saida_base, "doccano.jsonl")
    path_spacy = os.path.join(args.saida_base, "spacy_train.json")

    export_label_studio(registros_filtrados, path_ls)
    export_doccano(registros_filtrados, path_dc)
    export_spacy(registros_filtrados, path_spacy)

    # Amostra de QA rápida
    amostra_path = os.path.join(args.saida_base, "amostra_visualizar.json")
    with open(amostra_path, "w", encoding="utf-8") as f:
        json.dump(registros_filtrados[:10], f, ensure_ascii=False, indent=2)

    print(f"[OK] Gerado:\n- {path_ls}\n- {path_dc}\n- {path_spacy}\n- {amostra_path}")
    print("Importe no Label Studio/Doccano, revise, exporte e treine no spaCy.")

if __name__ == "__main__":
    main()
