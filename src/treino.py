# -*- coding: utf-8 -*-
import json
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq
)

#configurações
MODEL_NAME = "unicamp-dl/ptt5-base-portuguese-vocab"
MAX_INPUT_LENGTH = 512
MAX_TARGET_LENGTH = 128
OUTPUT_DIR = "./t5-apoio-emocional"
NUM_EPOCHS = 3
BATCH_SIZE = 2
LEARNING_RATE = 5e-5
DATA_PATH = "data/dataset_treino.jsonl"


def carregar_dataset(path):
    dataset_list = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            dataset_list.append(json.loads(line))
    hf_dataset = Dataset.from_list(dataset_list)
    # Filtra exemplos sem resposta
    hf_dataset = hf_dataset.filter(lambda x: x["resposta"].strip() != "")
    return hf_dataset

def preprocess_function(examples, tokenizer):
    sujeitos = examples.get("sujeito") or examples.get("sujeito_predominante") or ["EU"]*len(examples["texto"])
    inputs = [
        f"sintoma: {s}. sujeito: {u}. texto: {t}"
        for s, u, t in zip(examples["sintoma"], sujeitos, examples["texto"])
    ]
    targets = examples["resposta"]

    model_inputs = tokenizer(
        inputs, max_length=MAX_INPUT_LENGTH, truncation=True, padding="max_length"
    )
    labels = tokenizer(
        targets, max_length=MAX_TARGET_LENGTH, truncation=True, padding="max_length"
    )
    # padding -> -100
    labels_ids = [
        [(id if id != tokenizer.pad_token_id else -100) for id in label]
        for label in labels["input_ids"]
    ]
    model_inputs["labels"] = labels_ids
    return model_inputs

def treinar_modelo():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    hf_dataset = carregar_dataset(DATA_PATH)
    tokenized_dataset = hf_dataset.map(
        lambda examples: preprocess_function(examples, tokenizer),
        batched=True,
        remove_columns=hf_dataset.column_names
    )

    split_dataset = tokenized_dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="steps",
        eval_steps=50,
        save_steps=100,
        save_total_limit=2,
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        weight_decay=0.01,
        num_train_epochs=NUM_EPOCHS,
        predict_with_generate=True,
        logging_steps=20,
        logging_dir="./logs",
        fp16=True,
        remove_unused_columns=False
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator
    )

    print("Iniciando treinamento...")
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    print(f"Modelo salvo em {OUTPUT_DIR}")

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_tokenizer_inferencia = None
_modelo_inferencia = None


def _carregar_modelo_inferencia():
    global _tokenizer_inferencia, _modelo_inferencia
    if _modelo_inferencia is None:
        _tokenizer_inferencia = AutoTokenizer.from_pretrained(OUTPUT_DIR)
        _modelo_inferencia = AutoModelForSeq2SeqLM.from_pretrained(OUTPUT_DIR).eval().to(_device)
    return _tokenizer_inferencia, _modelo_inferencia


def gerar_apoio(texto, sintoma="Desconhecido", sujeito="EU", max_length=128):
    tokenizer, modelo_treinado = _carregar_modelo_inferencia()

    input_text = f"sintoma: {sintoma}. sujeito: {sujeito}. texto: {texto}"
    inputs = tokenizer(
        input_text, return_tensors="pt", truncation=True, padding=True, max_length=MAX_INPUT_LENGTH
    ).to(_device)

    with torch.no_grad():
        outputs = modelo_treinado.generate(
            **inputs,
            max_length=max_length,
            num_beams=5,
            early_stopping=True
        )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Treinar ou gerar mensagens de apoio com T5.")
    parser.add_argument("--train", action="store_true", help="Treinar o modelo")
    parser.add_argument("--gerar", type=str, help="Texto para gerar mensagem de apoio")
    parser.add_argument("--sintoma", type=str, default="Desconhecido", help="Sintoma do sujeito")
    parser.add_argument("--sujeito", type=str, default="EU", help="Sujeito da mensagem")
    args = parser.parse_args()

    if args.train:
        treinar_modelo()
    elif args.gerar:
        resposta = gerar_apoio(args.gerar, sintoma=args.sintoma, sujeito=args.sujeito)
        print("Mensagem de apoio gerada:", resposta)
    else:
        print("Use --train para treinar ou --gerar 'seu texto' para gerar mensagem.")
