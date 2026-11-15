# -*- coding: utf-8 -*-
import json
import spacy
from datasets import load_dataset

#configuracao dos sintomas 
LABELS_NER = [
    "SintomaEmocional", "EmocaoNegativa", "IntencaoSuicida", "EstadoCritico",
    "SuporteSocial", "Recurso", "PTSD", "IntencaoAjuda"
]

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

# <<<<<<< funcoes auxiliares >>>>>>>>>>>>
nlp = spacy.load("pt_core_news_sm")

# identificando sintomas de acordo com o LEXICON (NER)
def identificar_sintoma(texto):
    texto_lower = texto.lower()
    for label, palavras in LEXICON.items():
        for palavra in palavras:
            if palavra in texto_lower:
                return label
    return "Desconhecido"

"""
Identificando os sujeitos (NER):
entrada: texto
saída: sujeito dominantes -> como há diversos sujeitos no texto, pegamos a maior ocorrência para fazer a classificação
"""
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

"""
(NER)
Rotulando dataset: filtrando as mensagens para que o assistente consiga gerar mensagens coerentes com a entrada
Entrada: texto
Saida: dataset rotulado com:
- texto (mensagem do usuário)
- resposta (mensagem do assistente)
- sintoma (de acordo com a mensagem do usuário)
- sujeito dominante (eu, outra pessoa, generalizado)
"""
def preparar_respostas_rotuladas(hf_dataset_name="orion-research/mental-health-pt_BR", limit=500):
    print("Carregando dataset Hugging Face...")
    hf_dataset = load_dataset(hf_dataset_name, split="train")
    
    # Limitar para apenas `limit` exemplos
    hf_dataset_list = [{"texto": x["input"], "resposta": x["output"]} for x in hf_dataset][:limit]
    
    rotulado = []
    for item in hf_dataset_list:
        sintoma = identificar_sintoma(item["texto"])
        sujeito = identificar_sujeito(item["texto"])
        rotulado.append({
            "texto": item["texto"],
            "resposta": item["resposta"],
            "sintoma": sintoma,
            "sujeito": sujeito
        })
    
    return rotulado

# filtrando sintoma classificado como "desconhecido" para que o dataset seja íntegro para o treino
def filtrar_sintomas_desconhecidos(dataset):
    filtrado = [item for item in dataset if item["sintoma"] != "Desconhecido"]
    return filtrado


if __name__ == "__main__":
    output_file = "dataset_treino.jsonl"
    
    # preparar dataset rotulado -> o dataset tem por volta de 11k linhas
    rotulado = preparar_respostas_rotuladas(limit=12000)
    print(f"Dataset original: {len(rotulado)} exemplos")
    
    # filtrar sintomas desconhecidos
    rotulado_filtrado = filtrar_sintomas_desconhecidos(rotulado)
    print(f"Dataset filtrado: {len(rotulado_filtrado)} exemplos")
    print(f"Removidos: {len(rotulado) - len(rotulado_filtrado)} exemplos com sintoma desconhecido")
    
    # log com estatísticas dos sintomas
    contagem_sintomas = {}
    for item in rotulado_filtrado:
        sintoma = item["sintoma"]
        contagem_sintomas[sintoma] = contagem_sintomas.get(sintoma, 0) + 1
    
    print("\nDistribuição dos sintomas:")
    for sintoma, quantidade in contagem_sintomas.items():
        print(f"   {sintoma}: {quantidade} exemplos")

    # salvar dataset filtrado
    print(f"\nSalvando {len(rotulado_filtrado)} exemplos em '{output_file}'...")
    with open(output_file, "w", encoding="utf-8") as f:
        for d in rotulado_filtrado:
            json.dump(d, f, ensure_ascii=False)
            f.write("\n")
    
    print("Pipeline de classificação e filtragem concluído!")
A