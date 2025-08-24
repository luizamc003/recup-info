# -*- coding: utf-8 -*-
import json
import spacy
import numpy as np
from datasets import load_dataset
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer


print("Carregando modelos...")
nlp = spacy.load("pt_core_news_sm")  # para NER e sujeito

print("Carregando modelo de embeddings...")
embedding_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")


# dicionario com palavras chaves
LEXICON = {
    "SintomaEmocional": [
        "ansiedade", "ansioso", "ansiosa", "nervoso", "nervosa", "nervosismo", 
        "irritado", "irritada", "irritabilidade", "insônia", "insone", "dificuldade para dormir",
        "medo", "amedrontado", "amedrontada", "desânimo", "desanimado", "desanimada",
        "apatia", "apático", "apática", "desespero", "desesperado", "desesperada",
        "angústia", "angustiado", "angustiada", "pânico", "ataque de pânico", "crise de ansiedade",
        "preocupação", "preocupado", "preocupada", "tensão", "tenso", "tensa",
        "agitação", "agitado", "agitada", "inquietação", "inquieto", "inquieta",
        "estresse", "estressado", "estressada", "sofrimento emocional", "sofrimento psicológico"
    ],
    
    "EmocaoNegativa": [
        "triste", "tristeza", "deprimido", "deprimida", "depressão", "culpa", "culpado", "culpada",
        "vazio", "vazio existencial", "solidão", "sozinho", "sozinha", "solitário", "solitária",
        "ódio", "raiva", "nervoso", "nervosa", "fúria", "revolta", "revoltado", "revoltada",
        "fracasso", "fracassado", "fracassada", "vergonha", "envergonhado", "envergonhada",
        "decepção", "decepcionado", "decepcionada", "frustração", "frustrado", "frustrada",
        "inutilidade", "inútil", "desvalorização", "baixa autoestima", "autoestima baixa",
        "desesperança", "desalentado", "desalentada", "desencorajado", "desencorajada",
        "arrependimento", "arrependido", "arrependida", "remorso", "pesar"
    ],
    
    "IntencaoSuicida": [
        "quero morrer", "não aguento mais", "me matar", "suicídio", "acabar com tudo",
        "acabar com a vida", "não quero viver", "cansado de viver", "cansada de viver",
        "desejo de morrer", "pensamentos suicidas", "ideação suicida", "plano suicida",
        "tirar a própria vida", "autoeliminação", "autodestruição", "morte voluntária",
        "não vale a pena viver", "vida não tem sentido", "sem vontade de viver",
        "querer sumir", "desaparecer", "dormir e não acordar", "não suporto mais viver",
        "chega de sofrer", "fim do sofrimento", "acabar com a dor", "para de sofrer"
    ],
    
    "IntencaoAjuda": [
        "preciso de ajuda", "me ajuda", "quero conversar", "não sei o que fazer",
        "preciso conversar", "alguém para conversar", "busco ajuda", "procuro ajuda",
        "preciso de apoio", "necessito de ajuda", "quero ajuda", "estou pedindo ajuda",
        "socorro", "me socorre", "me oriente", "preciso de orientação",
        "não estou bem", "estou mal", "preciso falar", "quem pode me ajudar",
        "onde buscar ajuda", "procuro psicólogo", "preciso de terapia",
        "me aconselhe", "preciso de conselho", "estou perdido", "estou perdida",
        "não consigo lidar", "não dou conta", "estou sobrecarregado", "estou sobrecarregada"
    ],
    
    "EstadoCritico": [
        "esgotado", "esgotada", "esgotamento", "exausto", "exausta", "exaustão",
        "sem esperança", "desesperado", "desesperada", "sem forças", "cansado", "cansada",
        "cansei de tudo", "esgotamento mental", "esgotamento emocional", "burnout",
        "colapso nervoso", "crise nervosa", "surto", "surto emocional", "crise emocional",
        "à beira de um ataque", "no limite", "no meu limite", "no limite da paciência",
        "descontrole", "perdendo o controle", "perdendo a cabeça", "enlouquecendo",
        "perdendo a sanidade", "perdendo a razão", "desequilíbrio emocional"
    ],
    
    "SuporteSocial": [
        "mãe", "pai", "pais", "amigo", "amiga", "amigos", "familia", "família", "parentes",
        "terapeuta", "psicólogo", "psicóloga", "psiquiatra", "namorado", "namorada", "esposa", "esposo",
        "marido", "companheiro", "companheira", "irmão", "irmã", "irmãos", "avó", "avô", "avós",
        "primo", "prima", "tio", "tia", "colega", "colegas", "colegas de trabalho",
        "professor", "professora", "orientador", "orientadora", "conselheiro", "conselheira",
        "grupo de apoio", "rede de apoio", "pessoas próximas", "entes queridos"
    ],
    
    "Recurso": [
        "terapia", "psicoterapia", "psiquiatra", "tratamento", "tratamento psicológico",
        "remédio", "medicação", "antidepressivo", "ansiolítico", "tarja preta",
        "centro de saúde mental", "caps", "hospital psiquiátrico", "clínica psicológica",
        "atendimento psicológico", "consultório", "consultório psicológico",
        "terapia online", "psicólogo online", "atendimento online", "teleconsulta",
        "grupo de apoio", "aa", "alcoólicos anônimos", "cvv", "centro de valorização da vida",
        "emergência psiquiátrica", "upa", "pronto socorro", "samu", "192",
        "meditação", "yoga", "exercícios", "atividade física", "hobbies",
        "livros de autoajuda", "curso", "workshop", "palestra", "orientação profissional"
    ],
    
    "PTSD": [
        "trauma", "traumático", "traumática", "estresse pós-traumático", "transtorno de estresse pós-traumático",
        "flashback", "memórias traumáticas", "pesadelos", "revivência", "hipervigilância",
        "evitação", "evitar lembranças", "trauma de infância", "abuso", "violência",
        "assalto", "acidente", "catástrofe", "desastre natural", "sequestro",
        "assedio", "assedio sexual", "violência doméstica", "bullying", "humilhação",
        "perda traumática", "luto complicado", "transtorno de adaptação", "estresse agudo"
    ]
}

# embeddings
print("Gerando embeddings do léxico...")
lexicon_embeddings = {
    label: embedding_model.encode(phrases, convert_to_tensor=True)
    for label, phrases in LEXICON.items()
}

# classificando
def identificar_sintomas(texto, thresholds=None):
    if thresholds is None:
        thresholds = {label: 0.5 for label in LEXICON.keys()}

    doc = nlp(texto.lower())
    palavras = [token.lemma_ for token in doc 
                if token.pos_ in ['NOUN', 'ADJ', 'VERB'] and len(token.lemma_) > 2]

    if not palavras:
        return ["Desconhecido"]

    texto_embeddings = embedding_model.encode(palavras)
    categorias_detectadas = []

    for label, phrases_embeddings in lexicon_embeddings.items():
        scores = cosine_similarity(texto_embeddings, phrases_embeddings).max(axis=1)
        max_score = np.max(scores)

        if max_score >= thresholds.get(label, 0.5):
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


#preparando dataset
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

# escolhendo sintomas
def escolher_sintoma_predominante(item):
    sintomas = item.get("sintomas", [])
    if not sintomas or sintomas == ["Desconhecido"]:
        return "Desconhecido"
    
    # contar ocorrências de cada sintoma no texto
    contagem = {sintoma: 0 for sintoma in sintomas}
    texto_lower = item["texto"].lower()
    for sintoma in sintomas:
        for palavra in LEXICON[sintoma]:
            contagem[sintoma] += texto_lower.count(palavra.lower())

    # pegar o sintoma com maior contagem
    max_count = max(contagem.values())
    candidatos = [s for s, c in contagem.items() if c == max_count]

    # se empate, pegar o que aparece primeiro no texto
    if len(candidatos) > 1:
        for palavra in texto_lower.split():
            for s in candidatos:
                if palavra in [p.lower() for p in LEXICON[s]]:
                    return s

    return candidatos[0]



if __name__ == "__main__":
    output_file = "dataset_treino.jsonl"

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
