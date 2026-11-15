# -*- coding: utf-8 -*-
"""
Rotulação semiautomática para dados de saúde mental em português
Combina datasets: DepreRedditBR e dataset_gtell_psiq_pt
Gera dados de treino para NER no formato spaCy

Uso:
  python rotulacao_saude_mental.py \
      --reddit_path ./depre_reddit.csv \
      --hf_dataset drguilhermeapolinario/dataset_gtell_psiq_pt \
      --output_dir ./dados_treinamento \
      --max_samples 10000
"""

import os
import re
import json
import argparse
import random
from typing import List, Dict, Tuple, Any
from collections import defaultdict

import pandas as pd
from unidecode import unidecode
from tqdm import tqdm
import spacy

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
    "IntencaoAjuda",
    "EU", "OUTRA_PESSOA", "GENERALIZADO"
]

# Léxico expandido para saúde mental
LEXICON = {
    "SintomaEmocional": [
        "ansiedade", "ansioso", "ansiosa", "angustia", "angústia", "apreensao", "apreensão",
        "nervoso", "nervosa", "nervosismo", "irritado", "irritada", "irritabilidade",
        "insônia", "insonia", "sem dormir", "panico", "pânico", "ataque de panico", "ataque de pânico",
        "medo", "impaciencia", "impaciência", "desanimo", "desânimo", "apatico", "apática", "apatia",
        "desespero", "anedonia", "humor deprimido", "alteração do apetite", "dificuldade de concentração",
        "agitação", "retardo psicomotor", "hipersonia", "fadiga"
    ],

    "EmocaoNegativa": [
        "triste", "tristeza", "desanimo", "desânimo", "culpa", "culpado", "culpada",
        "vazio", "sozinho", "sozinha", "solidão", "abandono", "me odeio", "ódio de mim", "odio de mim",
        "um lixo", "lixo", "inutil", "inútil", "fracasso", "vergonha", "envergonhado", "envergonhada",
        "fracassado", "fracassada", "baixa autoestima", "sentimentos de inutilidade"
    ],

    "IntencaoSuicida": [
        "quero morrer", "queria morrer", "nao aguento mais", "não aguento mais",
        "não suporto mais", "nao suporto mais", "acabar com tudo", "chega acabou", "já era", "ja era",
        "me matar", "tirar a vida", "suicidio", "suicídio", "acabou pra mim", "cansei de viver", "matar", "morrer",
        "ideação suicida", "pensamentos suicidas"
    ],

    "IntencaoAjuda": [
        "preciso de ajuda", "quero ajuda", "me ajuda", "alguem me ouve", "alguém me ouve", 
        "quero conversar", "preciso conversar", "preciso desabafar", "nao sei o que fazer", "não sei o que fazer",
        "gostaria de falar", "quero desabafar", "preciso de apoio"
    ],

    "EstadoCritico": [
        "esgotado", "esgotada", "exausto", "exausta", "esgotamento", "exaustão", 
        "sem esperança", "sem esperanca", "desesperanca", "desesperança", "desesperado", "desesperada",
        "sobrecarregado", "sobrecarregada", "sem forças", "sem forcas", "cansei de tudo", "sem energia",
        "desesperança"
    ],

    "SuporteSocial": [
        "mae", "mãe", "pai", "papa", "irmao", "irmão", "irma", "irmã", "amigo", "amiga", "amigos",
        "familia", "família", "terapeuta", "psicologo", "psicólogo", "psiquiatra", "namorado", "namorada",
        "marido", "esposa", "companheiro", "companheira", "filho", "filha", "filhos", "vizinhos", "colegas",
        "suporte familiar", "rede de apoio"
    ],

    "Recurso": [
        "terapia", "terapia online", "apoio psicologico", "apoio psicológico", "psicologo", "psicólogo",
        "psiquiatra", "consulta", "consultorio", "consultório", "tratamento", "tratamento psiquiatrico",
        "tratamento psicológico", "remedio", "remédio", "medicacao", "medicação", "antidepressivo",
        "ansiolitico", "ansiolítico", "centro de saude mental", "psicoterapia", "fluoxetina", "sertralina",
        "internação"
    ]
}

# Mapeamento de palavras-chave clínicas para labels NER
CLINICAL_KEYWORD_MAP = {
    "ansiedade": "SintomaEmocional",
    "tristeza": "EmocaoNegativa", 
    "depressão": "EmocaoNegativa",
    "depressivo": "EmocaoNegativa",
    "anedonia": "SintomaEmocional",
    "apatia": "SintomaEmocional",
    "humor deprimido": "EmocaoNegativa",
    "irritabilidade": "SintomaEmocional",
    "culpa": "EmocaoNegativa",
    "baixa autoestima": "EmocaoNegativa",
    "insônia": "SintomaEmocional",
    "hipersonia": "SintomaEmocional",
    "fadiga": "EstadoCritico",
    "alteração do apetite": "SintomaEmocional",
    "dificuldade de concentração": "SintomaEmocional",
    "agitação": "SintomaEmocional",
    "retardo psicomotor": "SintomaEmocional",
    "desesperança": "EstadoCritico",
    "ideação suicida": "IntencaoSuicida",
    "suicídio": "IntencaoSuicida",
    "sentimentos de inutilidade": "EstadoCritico",
    "psicoterapia": "Recurso",
    "terapia": "Recurso",
    "antidepressivo": "Recurso",
    "fluoxetina": "Recurso",
    "sertralina": "Recurso",
    "internação": "Recurso",
    "suporte familiar": "SuporteSocial"
}

# Configurações do zero-shot
LABELS_ZERO_SHOT = [
    "tristeza", "ansiedade", "depressao", "depressão", "ideacao suicida", "ideação suicida",
    "apoio social", "falta de apoio", "desesperanca", "desesperança", "esgotamento"
]

HYPOTHESIS_TEMPLATE = "Este texto expressa {}."
ZS_THRESHOLD = 0.55
MAX_ENTS_PER_TEXT = 40

# -----------------------------------
# 2) Funções de utilidade
# -----------------------------------

def normalize_text(s: str) -> str:
    """Normaliza texto removendo acentos e convertendo para minúsculas"""
    return unidecode(s).lower()

def find_all_spans(text: str, needle: str) -> List[Tuple[int, int]]:
    """Encontra todas as ocorrências de needle em text (case-insensitive)"""
    if not needle:
        return []
    
    norm_text = normalize_text(text)
    norm_needle = normalize_text(needle)
    spans = []
    start = 0
    
    while True:
        idx = norm_text.find(norm_needle, start)
        if idx == -1:
            break
        end = idx + len(norm_needle)
        spans.append((idx, end))
        start = idx + 1
        
    return spans

def refine_entities(entities: List[Tuple[int, int, str]]) -> List[Tuple[int, int, str]]:
    """Remove entidades duplicadas e sobreposições problemáticas"""
    if not entities:
        return []
    
    # Ordena por posição de início
    entities.sort(key=lambda x: x[0])
    
    # Remove duplicatas exatas
    unique_entities = list(set(entities))
    
    # Filtra sobreposições (mantém a primeira ocorrência)
    refined = []
    for ent in unique_entities:
        start, end, label = ent
        overlap = False
        
        for ref_start, ref_end, ref_label in refined:
            if not (end <= ref_start or start >= ref_end):
                overlap = True
                break
                
        if not overlap:
            refined.append(ent)
    
    return refined

# -----------------------------------
# 3) Rotulação baseada em regras
# -----------------------------------

def rule_based_annotate(text: str, lexicon: Dict[str, List[str]]) -> List[Tuple[int, int, str, float, str]]:
    """Anotação baseada em léxicos e regras"""
    ents = []
    
    # Busca termos do léxico
    for label, kws in lexicon.items():
        for kw in kws:
            for (s, e) in find_all_spans(text, kw):
                ents.append((s, e, label, 1.0, "rules"))
                if len(ents) >= MAX_ENTS_PER_TEXT:
                    return ents
    
    # Heurísticas de sujeito melhoradas
    lowered = normalize_text(text)
    
    # Padrões para primeira pessoa (EU)
    eu_patterns = [
        r"\beu\b", r"\bme sinto\b", r"\bminha vida\b", r"\bto com\b", 
        r"\bestou com\b", r"\bpra mim\b", r"\bmim mesmo\b", r"\bminha mente\b",
        r"\bmeu coração\b", r"\bminha cabeça\b"
    ]
    
    # Padrões para terceira pessoa (OUTRA_PESSOA)
    outra_pessoa_patterns = [
        r"\b(minha|meu) (mae|mãe|pai|irmao|irmã|psicolog[oa]|terapeuta|espos[oa]|marido|namorad[oa])\b",
        r"\b(ele|ela)\b", r"\bdisse que\b", r"\b(filho|filha)\b", r"\b(amigo|amiga)\b"
    ]
    
    # Padrões para generalizado
    generalized_patterns = [
        r"\btodo mundo\b", r"\bas pessoas\b", r"\bqualquer um\b", 
        r"\ba gente\b", r"\bos jovens\b", r"\bas mulheres\b", r"\bos homens\b"
    ]
    
    # Verifica padrões de sujeito
    eu_count = sum(1 for pattern in eu_patterns if re.search(pattern, lowered))
    outra_count = sum(1 for pattern in outra_pessoa_patterns if re.search(pattern, lowered))
    generalized_count = sum(1 for pattern in generalized_patterns if re.search(pattern, lowered))
    
    # Determina o sujeito predominante
    if eu_count > outra_count and eu_count > generalized_count:
        ents.append((0, min(5, len(text)), "EU", 1.0, "rules"))
    elif outra_count > eu_count and outra_count > generalized_count:
        ents.append((0, min(10, len(text)), "OUTRA_PESSOA", 1.0, "rules"))
    elif generalized_count > 0:
        ents.append((0, min(15, len(text)), "GENERALIZADO", 1.0, "rules"))
    
    return ents

# -----------------------------------
# 4) Processamento do dataset clínico
# -----------------------------------

def process_clinical_dataset(dataset_name: str, split: str = "train", max_samples: int = None) -> List[Tuple[str, Dict[str, List]]]:
    """Processa dataset clínico para extrair entidades"""
    print(f"Carregando dataset clínico: {dataset_name}")
    dataset = load_dataset(dataset_name, split=split)
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    clinical_data = []
    
    for example in tqdm(dataset, desc="Processando dataset clínico"):
        text = example.get("text", "")
        summary = example.get("summary", "")
        keywords_str = example.get("palavras_chave", "")
        
        # Combina texto e resumo para análise
        full_text = f"{text} {summary}".strip()
        if not full_text:
            continue
            
        entities = []
        used_keywords = set()
        
        # Processa palavras-chave
        if keywords_str:
            keywords = [k.strip().lower() for k in keywords_str.split(";") if k.strip()]
            
            for keyword in keywords:
                if keyword in used_keywords:
                    continue
                    
                label = CLINICAL_KEYWORD_MAP.get(keyword)
                if not label:
                    continue
                    
                # Busca a palavra-chave no texto
                for match in re.finditer(re.escape(keyword), full_text.lower()):
                    start, end = match.span()
                    # Usa o texto original para capturar com case correta
                    entity_text = full_text[start:end]
                    entities.append((start, end, label))
                    used_keywords.add(keyword)
        
        # Aplica regras básicas também ao texto clínico
        rule_entities = rule_based_annotate(full_text, LEXICON)
        for start, end, label, score, source in rule_entities:
            entities.append((start, end, label))
        
        # Refina as entidades (remove duplicatas e sobreposições)
        if entities:
            unique_entities = refine_entities(entities)
            clinical_data.append((full_text, {"entities": unique_entities}))
    
    return clinical_data

# -----------------------------------
# 5) Processamento do dataset Reddit
# -----------------------------------

# Substitua a função load_reddit_data pela versão abaixo:

def load_reddit_data(csv_path: str, max_samples: int = None) -> List[str]:
    """Carrega dados do Reddit de um arquivo CSV onde cada linha é um JSON"""
    print(f"Carregando dados do Reddit: {csv_path}")
    texts = []
    
    try:
        with open(csv_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if max_samples and i >= max_samples:
                    break
                    
                line = line.strip()
                if not line:
                    continue
                
                try:
                    # Tenta parsear como JSON
                    data = json.loads(line)
                    
                    # Extrai o texto dependendo do formato
                    if isinstance(data, list) and len(data) >= 2:
                        # Formato: ["text", {"entities": [...]}]
                        text = data[0]
                    elif isinstance(data, dict):
                        # Formato: {"text": "...", "entities": [...]}
                        text = data.get("text", "")
                    else:
                        # Se for apenas string
                        text = data if isinstance(data, str) else str(data)
                    
                    if text and isinstance(text, str) and text.strip():
                        texts.append(text.strip())
                        
                except json.JSONDecodeError:
                    # Se não for JSON, trata como texto simples
                    if line.strip():
                        texts.append(line.strip())
    
    except Exception as e:
        print(f"Erro ao ler arquivo: {e}")
        # Fallback: ler como texto simples
        with open(csv_path, 'r', encoding='utf-8') as f:
            texts = [linha.strip() for linha in f if linha.strip()]
    
    if max_samples:
        texts = texts[:max_samples]
        
    print(f"Carregados {len(texts)} textos do Reddit")
    return texts

def build_zero_shot_pipeline(device: int = -1):
    """Constrói pipeline para classificação zero-shot"""
    return pipeline(
        "zero-shot-classification",
        model="joeddav/xlm-roberta-large-xnli",
        device=device,
        truncation=True
    )

def zero_shot_labels(text: str, zspipe, labels: List[str], threshold: float = ZS_THRESHOLD):
    """Aplica classificação zero-shot a um texto"""
    if len(text) > 1000:  # Trunca textos muito longos
        text = text[:1000]
    
    try:
        res = zspipe(text, candidate_labels=labels, 
                     hypothesis_template=HYPOTHESIS_TEMPLATE, multi_label=True)
        out = {}
        for lab, sc in zip(res["labels"], res["scores"]):
            if sc >= threshold:
                out[lab] = float(sc)
        return out
    except Exception as e:
        print(f"Erro no zero-shot: {e}")
        return {}

def fuse_annotations(text: str, rule_ents: List[Tuple[int, int, str, float, str]], 
                     zsl_dict: Dict[str, float]) -> Dict[str, Any]:
    """Combina anotações de regras e zero-shot"""
    fused = list(rule_ents)
    
    # Mapeia rótulos do zero-shot para labels NER
    map_zs_to_ner = {
        "tristeza": "EmocaoNegativa",
        "ansiedade": "SintomaEmocional",
        "depressao": "EmocaoNegativa",
        "depressão": "EmocaoNegativa",
        "ideacao suicida": "IntencaoSuicida",
        "ideação suicida": "IntencaoSuicida",
        "apoio social": "SuporteSocial",
        "falta de apoio": "SuporteSocial",
        "desesperanca": "EstadoCritico",
        "desesperança": "EstadoCritico",
        "esgotamento": "EstadoCritico"
    }
    
    for zs_lab, score in zsl_dict.items():
        if zs_lab in map_zs_to_ner:
            ner_lab = map_zs_to_ner[zs_lab]
            # Adiciona como entidade que cobre todo o texto
            fused.append((0, len(text), ner_lab, float(score), "zero-shot"))
    
    # Remove duplicatas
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

def process_reddit_data(texts: List[str], zspipe, max_texts: int = None) -> List[Dict[str, Any]]:
    """Processa textos do Reddit com regras + zero-shot"""
    if max_texts:
        texts = texts[:max_texts]
    
    registros = []
    
    for text in tqdm(texts, desc="Processando textos do Reddit"):
        # Aplica regras baseadas em léxicos
        rule_ents = rule_based_annotate(text, LEXICON)
        
        # Aplica classificação zero-shot para contexto global
        zs_labels = zero_shot_labels(text, zspipe, LABELS_ZERO_SHOT, ZS_THRESHOLD)
        
        # Combina os resultados
        fused = fuse_annotations(text, rule_ents, zs_labels)
        registros.append(fused)
    
    # Filtra textos sem entidades
    return [r for r in registros if r["entities"]]

# -----------------------------------
# 6) Funções de exportação
# -----------------------------------

def export_to_spacy_format(records: List, output_path: str):
    """Exporta dados no formato de treinamento do spaCy"""
    spacy_data = []
    
    for record in records:
        # Verifica o formato do registro
        if isinstance(record, tuple) and len(record) == 2:
            # Formato: (text, {"entities": [...]})
            text, annotations = record
            entities = annotations.get("entities", [])
        elif isinstance(record, dict):
            # Formato: {"text": text, "entities": [...]}
            text = record.get("text", "")
            entities = record.get("entities", [])
        else:
            continue
        
        if not text or not entities:
            continue
            
        processed_entities = []
        
        for ent in entities:
            # Diferentes formatos de entidades
            if isinstance(ent, tuple) and len(ent) >= 3:
                # Formato: (start, end, label)
                s, e, label = ent[0], ent[1], ent[2]
            elif isinstance(ent, dict):
                # Formato: {"start": s, "end": e, "label": label}
                s, e, label = ent.get("start", 0), ent.get("end", 0), ent.get("label", "")
            else:
                continue
            
            # Valida spans
            if 0 <= s < e <= len(text) and label:
                processed_entities.append((s, e, label))
        
        if processed_entities:
            # Remove duplicatas e sobreposições
            unique_entities = refine_entities(processed_entities)
            spacy_data.append((text, {"entities": unique_entities}))
    
    # Salva em formato JSON
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(spacy_data, f, ensure_ascii=False, indent=2)
    
    print(f"Dados exportados para {output_path}: {len(spacy_data)} exemplos")
    
    
def export_label_studio(records: List[Dict], output_path: str):
    """Exporta para formato do Label Studio (revisão manual)"""
    label_studio_data = []
    
    for record in records:
        text = record["text"]
        entities = []
        
        for ent in record["entities"]:
            s, e, label = ent["start"], ent["end"], ent["label"]
            if 0 <= s < e <= len(text):
                entities.append({"start": s, "end": e, "label": label})
        
        if entities:
            label_studio_data.append({"text": text, "entities": entities})
    
    # Salva em formato JSONL
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in label_studio_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"Dados exportados para Label Studio: {output_path}")

# -----------------------------------
# 7) Função principal
# -----------------------------------

def main():
    parser = argparse.ArgumentParser(description="Rotulação semiautomática para dados de saúde mental")
    parser.add_argument("--reddit_path", type=str, help="Caminho para arquivo CSV/TXT com dados do Reddit")
    parser.add_argument("--hf_dataset", type=str, default="drguilhermeapolinario/dataset_gtell_psiq_pt", 
                       help="Nome do dataset clínico no Hugging Face")
    parser.add_argument("--output_dir", type=str, default="./dados_treinamento", 
                       help="Diretório de saída para os dados rotulados")
    parser.add_argument("--max_samples", type=int, default=10000, 
                       help="Número máximo de amostras a processar de cada dataset")
    parser.add_argument("--device", type=int, default=-1, 
                       help="Device para o zero-shot (-1 para CPU, 0+ para GPU)")
    parser.add_argument("--zs_threshold", type=float, default=ZS_THRESHOLD, 
                       help="Limiar de confiança para o zero-shot")
    args = parser.parse_args()
    
    # Cria diretório de saída
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Inicializa pipeline zero-shot
    zspipe = build_zero_shot_pipeline(device=args.device)
    
    # Processa dataset clínico
    clinical_data = process_clinical_dataset(
        args.hf_dataset, 
        max_samples=args.max_samples
    )
    
    # Processa dados do Reddit (se fornecido)
    reddit_data = []
    if args.reddit_path and os.path.exists(args.reddit_path):
        reddit_texts = load_reddit_data(args.reddit_path, max_samples=args.max_samples)
        reddit_records = process_reddit_data(reddit_texts, zspipe, max_texts=args.max_samples)
        
        # Converte para o formato do spaCy (mesmo formato do dataset clínico)
        for record in reddit_records:
            text = record["text"]
            entities = []
            for ent in record["entities"]:
                # Converte para formato de tupla (start, end, label)
                entities.append((ent["start"], ent["end"], ent["label"]))
            reddit_data.append((text, {"entities": entities}))
    
    # Combina os dados
    all_data = clinical_data + reddit_data
    random.shuffle(all_data)
    
    # Divide em treino/validação (80/20)
    split_idx = int(0.8 * len(all_data))
    train_data = all_data[:split_idx]
    valid_data = all_data[split_idx:]
    
    # Exporta os dados
    export_to_spacy_format(train_data, os.path.join(args.output_dir, "train_data.json"))
    export_to_spacy_format(valid_data, os.path.join(args.output_dir, "valid_data.json"))
    
    # Também exporta uma versão para revisão no Label Studio
    if reddit_records:
        export_label_studio(reddit_records, os.path.join(args.output_dir, "label_studio_review.jsonl"))
    
    # Salva estatísticas
    stats = {
        "total_examples": len(all_data),
        "train_examples": len(train_data),
        "valid_examples": len(valid_data),
        "clinical_examples": len(clinical_data),
        "reddit_examples": len(reddit_data),
        "labels": LABELS_NER
    }
    
    with open(os.path.join(args.output_dir, "dataset_stats.json"), 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    
    print(f"Processamento concluído!")
    print(f" - Exemplos clínicos: {len(clinical_data)}")
    print(f" - Exemplos do Reddit: {len(reddit_data)}")
    print(f" - Total de exemplos: {len(all_data)}")
    print(f" - Dados de treino: {len(train_data)}")
    print(f" - Dados de validação: {len(valid_data)}")

if __name__ == "__main__":
    main()