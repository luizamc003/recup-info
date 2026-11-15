# Rotulagem e geração de apoio emocional em PT-BR

Pipeline de pesquisa que rotula automaticamente conversas de saúde mental em
português (sintoma predominante + sujeito do discurso) e usa esses rótulos
para treinar um modelo generativo (T5) que produz mensagens de apoio.

**Projeto de pesquisa, não uma ferramenta clínica.** Não serve para
diagnóstico, triagem ou avaliação de risco. Ver [Uso responsável](#uso-responsável-e-limitações).

## Visão geral do pipeline

```
Hugging Face dataset (orion-research/mental-health-pt_BR)
        │
        ▼
  src/rotulagem.py   — classifica sintoma (léxico + embeddings) e sujeito (spaCy)
        │
        ▼
  data/dataset_treino.jsonl   — {texto, resposta, sintoma, sujeito}
        │
        ▼
  src/treino.py   — fine-tuning do unicamp-dl/ptt5-base-portuguese-vocab
        │
        ▼
  scripts/testar_modelo.py   — avaliação com BLEU / ROUGE / METEOR
```

## O dataset (Hugging Face)

A fonte dos dados é o dataset
[`orion-research/mental-health-pt_BR`](https://huggingface.co/datasets/orion-research/mental-health-pt_BR)
do Hugging Face Hub, carregado via `datasets.load_dataset`. Cada exemplo é um
par `(input, output)` — uma fala da pessoa e uma resposta de apoio — sem
nenhum rótulo de categoria. O pipeline usa até 12.000 exemplos (`limit` em
`preparar_respostas_rotuladas`).

Como o dataset vem sem rótulos de sintoma/sujeito, a primeira etapa deste
projeto é **rotulagem automática**: não há anotação humana em escala, então
qualquer modelo treinado em cima disso herda o viés e os erros do rotulador
automático. Isso motivou a parte de avaliação descrita abaixo.

## Rotulagem automática (`src/lexicon.py` + `src/rotulagem.py`)

Duas camadas, independentes:

- **Sintoma**: um léxico de 7 categorias (`SintomaEstadoEmocao`,
  `IntencaoSuicida`, `IntencaoAjuda`, `EstadoCritico`, `SuporteSocial`,
  `Recurso`, `PTSD`), cada uma com uma lista de palavras/expressões em
  português. A comparação com o texto do usuário é feita por similaridade de
  cosseno de embeddings, não por correspondência exata de string.
- **Sujeito**: heurística baseada em morfologia do spaCy (`pt_core_news_sm`)
  — conta pronomes de 1ª/2ª/3ª pessoa e palavras indefinidas para decidir
  entre `EU`, `OUTRA_PESSOA` e `GENERALIZADO`.

Modelos usados:

- `spacy/pt_core_news_sm` — lematização e PoS tagging para sujeito e para
  extrair substantivos/adjetivos/verbos do texto.
- `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` — embeddings
  multilíngues para a similaridade de sintoma.

Quando mais de uma categoria bate o threshold, a escolha final usa uma
**hierarquia de prioridade** fixa (risco primeiro):

```
IntencaoSuicida > PTSD > EstadoCritico > SuporteSocial > IntencaoAjuda > Recurso > SintomaEstadoEmocao
```

## O que foi experimentado 

Esta seção documenta decisões de design testadas empiricamente contra uma
amostra rotulada manualmente (`data/amostra_para_rotular.jsonl`, 254
exemplos sorteados do dataset rotulado, com uma coluna `sintoma_manual`
preenchida à mão como referência).

### 1. Fusão de categorias

O léxico original tinha `SintomaEmocional` e `EmocaoNegativa` como categorias
separadas. Na prática elas se confundiam constantemente (a maior fonte de
erro na primeira rodada de avaliação). Foram fundidas em
`SintomaEstadoEmocao`, o que subiu a acurácia da amostra de ~57% para ~64%
*(número obtido antes da correção do item 3 abaixo — ver nota)*.

### 2. Escolha por prioridade em vez de contagem de palavras

A versão inicial do projeto escolhia a categoria "vencedora" pela contagem literal de
palavras do léxico encontradas no texto. Isso favorecia sistematicamente
categorias com léxicos maiores (`SintomaEstadoEmocao` tem ~85 palavras) e
ignorava qual categoria é mais importante de sinalizar (ex: um texto que
menciona tanto ansiedade quanto ideação suicida deveria sempre priorizar o
risco). Substituído pela hierarquia de prioridade fixa.

### 3. Bug grave: similaridade palavra-a-palavra gerava falsos positivos de risco suicida

**O achado mais importante desta sessão de trabalho.** O pipeline original
comparava cada **palavra isolada** (lema) do texto do usuário contra cada
frase do léxico. Isso quebra quando uma frase de uma categoria sensível
contém uma palavra comum: a frase `"dormir e não acordar"` (pensada para
capturar ideação suicida) tem similaridade de cosseno de **0.81** com a
palavra isolada `"dormir"` — porque elas compartilham a palavra "dormir".

Resultado prático: qualquer menção trivial a insônia (muito comum no
dataset) era classificada como `IntencaoSuicida`. Com o threshold padrão de
0.5 da versão original, **100% de uma amostra de 254 textos** acabava
classificada nessa categoria quando testado isoladamente — o problema ficava
mascarado na avaliação agregada porque a hierarquia de prioridade só
"vencia" visivelmente quando a amostra continha poucos exemplos reais de
risco suicida para contraste.

Correção aplicada em duas partes:

1. `identificar_sintomas` agora combina dois sinais — similaridade da
   **frase completa** do usuário (peso 0.7) com cada frase do léxico, mais a
   similaridade de **palavras isoladas** como sinal secundário (peso 0.3) —
   em vez de depender só do segundo.
2. A frase `"dormir e não acordar"` foi removida do léxico de
   `IntencaoSuicida` (ver `tests/test_lexicon.py::test_frase_dormir_e_nao_acordar_nao_esta_mais_no_lexico`,
   que trava caso ela volte).

Essa correção **reduziu a acurácia agregada reportada** (de ~64% para ~35%),
porque o número antigo estava inflado por um bug de segurança, não porque o
sistema piorou. O número atual é mais baixo e mais honesto.

### 4. Expansão do léxico com mais sinônimos — revertida

Tentativa de aumentar o recall de `IntencaoAjuda`/`SuporteSocial`/etc.
adicionando dezenas de frases novas a cada categoria. Resultado: a matriz de
similaridade ficou tão densa que **100% dos exemplos** passaram a ser
classificados como `IntencaoSuicida` (a categoria de maior prioridade),
porque frases genéricas adicionadas (ex: "sem energia para nada") têm
similaridade alta com praticamente qualquer texto emocional. Revertido
integralmente.

### 5. Teste com calibração de threshold por F1 binário 

Um script (`scripts/calibrar_thresholds.py`) varia o threshold de cada
categoria isoladamente, maximizando F1 binário (categoria vs. resto). Nos
testes, isso empurrou a maioria dos thresholds para o valor mais alto
testado (0.70), colapsando quase tudo em "Desconhecido" sem melhorar a
classificação real — sintoma de que o problema não é o valor do threshold,
mas a escala de similaridade do modelo de embeddings não ser estável entre
categorias com vocabulário muito diferente. Fica como script de diagnóstico,
não como parte do pipeline de produção.

## Avaliação (`src/avaliacao.py`)

Compara a rotulagem automática — reclassificada com a lógica **atual** do
código, não um valor congelado salvo em disco — contra `sintoma_manual` em
`data/amostra_para_rotular.jsonl`.

Reprodução (ver [Como reproduzir](#como-reproduzir)):

```
accuracy                           0.35       254

                     precision    recall  f1-score   support
EstadoCritico             0.29      1.00      0.44         6
IntencaoAjuda             0.48      0.22      0.30        60
IntencaoSuicida           0.33      0.33      0.33         3
PTSD                      0.16      0.80      0.27         5
Recurso                   1.00      0.50      0.67         2
SintomaEstadoEmocao       0.72      0.39      0.51       137
SuporteSocial             1.00      0.27      0.42        41
```

Erros mais frequentes: a maior parte dos erros é texto caindo em
"Desconhecido" (nenhuma categoria bate o threshold de 0.65) — o sistema erra
mais por excesso de cautela do que por classificar errado com confiança.
`IntencaoAjuda` tem o recall mais baixo entre as categorias com suporte
razoável: pedidos de ajuda formulados como pergunta estrutural ("o que posso
fazer?") têm baixa similaridade semântica com as frases do léxico, porque o
sinal de frase completa pondera mais o conteúdo emocional da frase do que
sua função pragmática (pedir algo).

## Treino do modelo generativo (`src/treino.py`)

- **Modelo base**: [`unicamp-dl/ptt5-base-portuguese-vocab`](https://huggingface.co/unicamp-dl/ptt5-base-portuguese-vocab)
  (T5 pré-treinado em português, Hugging Face Hub).
- **Formato de entrada**: `"sintoma: {sintoma}. sujeito: {sujeito}. texto: {texto}"` → `resposta`.
- **Treino**: `Seq2SeqTrainer` do `transformers`, 3 épocas, batch size 2,
  learning rate 5e-5, `fp16=True`, split treino/avaliação 90/10 com seed
  fixa (reprodutível entre execuções).
- **Avaliação**: BLEU, ROUGE e METEOR (`scripts/testar_modelo.py`) contra
  `data/dataset_teste.jsonl`, usando exatamente o mesmo template de prompt
  do treino — uma inconsistência de maiúsculas/minúsculas entre o prompt de
  treino e o de avaliação foi encontrada e corrigida (ver histórico de
  commits), já que ela fazia a avaliação rodar fora da distribuição vista
  pelo modelo.

## Estrutura do repositório

```
src/            código importável (lexicon, rotulagem, avaliação, treino)
scripts/        scripts de linha de comando (amostragem, calibração, testes)
data/           datasets em .jsonl
tests/          pytest — estrutura do léxico + exemplos por categoria
archive/        código exploratório anterior, fora do pipeline atual
```

## Como reproduzir

```bash
pip install -r requirements.txt
python -m spacy download pt_core_news_sm   # se não vier com o pacote do HF

python scripts/reproduzir_resultados.py
```

Isso roda os testes (`tests/`) e a avaliação do léxico contra a amostra
rotulada manualmente, reproduzindo os números desta página. Não re-roda a
rotulagem dos 12.000 exemplos nem o treino do T5 (caros e não determinísticos
o bastante para "reprodução" no sentido estrito) — para isso:

```bash
python -m src.rotulagem            # gera data/dataset_treino.jsonl
python -m src.treino --train       # treina o T5
python scripts/testar_modelo.py    # avalia com BLEU/ROUGE/METEOR
```

## Uso responsável e limitações

- **Não é uma ferramenta de triagem ou diagnóstico.** A categoria
  `IntencaoSuicida` tem apenas 3 exemplos na amostra de avaliação — não há
  base estatística para confiar nela em produção.
- **O léxico tem viés de recall baixo para `IntencaoAjuda`**: pedidos de
  ajuda formulados como pergunta aberta são sistematicamente mal
  classificados (ver seção de avaliação). Isso significa que o sistema pode
  deixar de sinalizar corretamente quando alguém está pedindo ajuda.
- **O dataset de origem não é anotado por humanos** nem validado
  clinicamente — a rotulagem é inteiramente automática e carrega os erros
  documentados acima.
- **Se alguém que usar este projeto estiver em crise**: no Brasil, o CVV
  (Centro de Valorização da Vida) atende por telefone no número **188**,
  gratuito e 24h.
