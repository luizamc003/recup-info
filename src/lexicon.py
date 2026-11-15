# -*- coding: utf-8 -*-
"""Léxico de categorias de saúde mental e a prioridade entre elas.

Módulo sem dependências pesadas (sem spaCy/torch/sentence-transformers),
para poder ser importado por testes e scripts rapidamente.
"""

LEXICON = {
    "SintomaEstadoEmocao": [
        "ansiedade", "ansioso", "ansiosa", "nervoso", "nervosa", "nervosismo",
        "irritado", "irritada", "irritabilidade", "insônia", "insone", "dificuldade para dormir",
        "medo", "amedrontado", "amedrontada", "desânimo", "desanimado", "desanimada",
        "apatia", "apático", "apática", "desespero", "desesperado", "desesperada",
        "angústia", "angustiado", "angustiada", "pânico", "ataque de pânico", "crise de ansiedade",
        "preocupação", "preocupado", "preocupada", "tensão", "tenso", "tensa",
        "agitação", "agitado", "agitada", "inquietação", "inquieto", "inquieta",
        "estresse", "estressado", "estressada", "sofrimento emocional", "sofrimento psicológico",
        "triste", "tristeza", "deprimido", "deprimida", "depressão", "culpa", "culpado", "culpada",
        "vazio", "vazio existencial", "solidão", "sozinho", "sozinha", "solitário", "solitária",
        "ódio", "raiva", "fúria", "revolta", "revoltado", "revoltada",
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
        "querer sumir", "desaparecer", "não suporto mais viver",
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

# prioridade quando mais de uma categoria é detectada: risco primeiro,
# depois quem está envolvido, depois o pedido, depois a descrição do estado.
PRIORIDADE_SINTOMAS = [
    "IntencaoSuicida",
    "PTSD",
    "EstadoCritico",
    "SuporteSocial",
    "IntencaoAjuda",
    "Recurso",
    "SintomaEstadoEmocao",
]
