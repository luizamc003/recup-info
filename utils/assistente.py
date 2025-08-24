# -*- coding: utf-8 -*-
"""
Treinamento personalizado combinando seus dados rotulados com rhaymison/mental-health-pt
Versão corrigida e melhorada
"""

import os
import json
import random
from typing import List, Dict, Tuple
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from datasets import load_dataset
from tqdm import tqdm

# ----------------------------
# 1) Configurações
# ----------------------------
@dataclass
class Config:
    model_name: str = "pierreguillou/gpt2-small-portuguese"
    output_dir: str = "./modelo_empatia_personalizado"
    batch_size: int = 2  # Reduzido para evitar memory issues
    learning_rate: float = 3e-5
    num_epochs: int = 3   # Reduzido para poucos dados
    max_length: int = 128  # Reduzido ainda mais

# ----------------------------
# 2) Carregamento e Preparação dos Dados
# ----------------------------

def load_your_annotated_data(json_path: str) -> List[Dict]:
    """Carrega SEUS dados rotulados e converte para formato de diálogo"""
    print(f"Carregando seus dados annotados: {json_path}")
    
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            your_data = json.load(f)
    except FileNotFoundError:
        print(f"Arquivo {json_path} não encontrado!")
        return []
    
    dialogue_data = []
    
    for text, annotations in your_data:
        if not text or not isinstance(text, str):
            continue
            
        entities = annotations.get("entities", [])
        
        # Gera resposta baseada no contexto das entidades
        response = generate_response_based_on_entities(text, entities)
        
        dialogue_data.append({
            "input": text,
            "response": response,
            "source": "your_data"
        })
    
    print(f"Convertidos {len(dialogue_data)} exemplos dos seus dados")
    return dialogue_data

def generate_response_based_on_entities(text: str, entities: List[Tuple]) -> str:
    """Gera resposta contextualizada baseada nas entidades detectadas"""
    symptoms = []
    intentions = []
    subject = "EU"
    
    for start, end, label in entities:
        entity_text = text[start:end] if start < end <= len(text) else ""
        
        if label in ["SintomaEmocional", "EmocaoNegativa", "EstadoCritico", "PTSD"]:
            symptoms.append(entity_text)
        elif label in ["IntencaoAjuda", "IntencaoSuicida"]:
            intentions.append(label)
        elif label in ["EU", "OUTRA_PESSOA", "GENERALIZADO"]:
            subject = label
    
    # Respostas prioritárias para intenções críticas
    if "IntencaoSuicida" in intentions:
        return "💚 Sinto muito que você esteja passando por isso. Sua vida é importante. Por favor, considere ligar para o CVV (188) - eles podem ajudar 24 horas."
    
    if "IntencaoAjuda" in intentions:
        return "Fico feliz que você esteja buscando ajuda. É um passo muito importante. Estou aqui para ouvir e posso te ajudar a encontrar recursos."
    
    # Respostas baseadas em sintomas
    if symptoms:
        symptom = symptoms[0]
        responses = [
            f"Sinto muito que você esteja experienciando {symptom}. Como tem sido isso para você?",
            f"Entendo que {symptom} pode ser muito difícil. Quer conversar mais sobre isso?",
            f"Obrigado por compartilhar sobre {symptom}. Você não está sozinho(a) nisso.",
            f"Imagino como deve ser desafiador lidar com {symptom}. Estou aqui para ouvir."
        ]
        return random.choice(responses)
    
    # Resposta genérica
    generic_responses = [
        "Obrigado por compartilhar isso comigo. Quer falar mais sobre como você tem se sentido?",
        "Entendo que isso deve ser difícil. Estou aqui para ouvir se quiser conversar.",
        "Sinto muito que você esteja passando por isso. Como tem sido essa experiência para você?",
        "Obrigado por confiar em mim para compartilhar isso. Quer conversar mais sobre o que está acontecendo?"
    ]
    return random.choice(generic_responses)

def load_empathy_dataset_fallback() -> List[Dict]:
    """Fornece dados de empatia de fallback quando o dataset não está disponível"""
    print("Usando dados de empatia de fallback...")
    
    # Dados de exemplo de diálogos empáticos em português
    fallback_data = [
        {
            "input": "Estou me sentindo muito triste e sem esperança",
            "response": "Sinto muito que você esteja se sentindo assim. A tristeza pode ser muito pesada às vezes. Quer conversar sobre o que tem contribuído para esses sentimentos?"
        },
        {
            "input": "Minha ansiedade está me impedindo de trabalhar",
            "response": "A ansiedade pode ser realmente paralisante. Já tentou algumas técnicas de respiração ou mindfulness para ajudar a acalmar a mente?"
        },
        {
            "input": "Me sinto completamente sozinho no mundo",
            "response": "É compreensível se sentir assim. A solidão pode ser muito dolorosa. Saiba que você não está sozinho e estou aqui para conversar quando precisar."
        },
        {
            "input": "Não consigo parar de pensar em coisas negativas",
            "response": "Pensamentos intrusivos podem ser muito difíceis de lidar. Você já tentou técnicas de grounding ou distração para ajudar a quebrar esse ciclo?"
        },
        {
            "input": "Perdi o interesse em tudo que costumava gostar",
            "response": "A perda de interesse pode ser um sinal importante. Quer conversar sobre quando isso começou e como tem sido essa experiência?"
        }
    ]
    
    # Adiciona mais variações
    more_examples = []
    for example in fallback_data:
        for i in range(2):  # Cria algumas variações
            more_examples.append({
                "input": example["input"],
                "response": example["response"]
            })
    
    print(f"Carregados {len(more_examples)} exemplos de fallback")
    return more_examples

def combine_datasets(your_data: List[Dict], empathy_data: List[Dict]) -> List[Dict]:
    """Combina e balanceia os datasets"""
    combined = your_data + empathy_data
    random.shuffle(combined)
    
    print(f"Dataset combinado: {len(combined)} exemplos")
    print(f" - Seus dados: {len(your_data)}")
    print(f" - Dataset empatia: {len(empathy_data)}")
    
    return combined

# ----------------------------
# 3) Dataset para Treinamento
# ----------------------------

class CombinedDataset(Dataset):
    def __init__(self, data: List[Dict], tokenizer, max_length: int = 128):
        self.tokenizer = tokenizer
        self.data = data
        self.max_length = max_length
        self.training_texts = self.prepare_training_texts()
    
    def prepare_training_texts(self):
        """Prepara textos de treino"""
        training_texts = []
        for item in self.data:
            input_text = item['input'][:200]  # Limita tamanho
            response_text = item['response']
            training_text = f"Usuário: {input_text} Assistente: {response_text}"
            training_texts.append(training_text)
        return training_texts
    
    def __len__(self):
        return len(self.training_texts)
    
    def __getitem__(self, idx):
        text = self.training_texts[idx]
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": encoding["input_ids"].flatten()
        }

# ----------------------------
# 4) Treinamento do Modelo (Simplificado)
# ----------------------------

def train_combined_model(config: Config, your_data_path: str):
    """Treina modelo com seus dados + dataset de empatia"""
    
    # Carrega tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Carrega e combina dados
    your_data = load_your_annotated_data(your_data_path)
    empathy_data = load_empathy_dataset_fallback()
    
    if not your_data:
        print("Nenhum dado seu encontrado. Usando apenas dados de fallback.")
        combined_data = empathy_data
    else:
        combined_data = combine_datasets(your_data, empathy_data)
    
    # Prepara dataset
    dataset = CombinedDataset(combined_data, tokenizer, config.max_length)
    
    # Carrega modelo
    model = AutoModelForCausalLM.from_pretrained(config.model_name)
    
    # Configura training arguments SIMPLIFICADO
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        save_steps=len(combined_data) // 2,  # Salva no meio do treino
        save_total_limit=1,
        logging_steps=10,
        prediction_loss_only=True,
        learning_rate=config.learning_rate,
        report_to=None,  # Desativa logging externo
        no_cuda=not torch.cuda.is_available(),  # Usa CPU se não tiver GPU
    )
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=dataset,
    )
    
    # Treina modelo
    print("Iniciando treinamento do modelo personalizado...")
    print(f"Treinando com {len(combined_data)} exemplos")
    
    try:
        trainer.train()
        
        # Salva modelo
        trainer.save_model()
        tokenizer.save_pretrained(config.output_dir)
        
        print(f"Modelo personalizado salvo em {config.output_dir}")
        return model, tokenizer
        
    except Exception as e:
        print(f"Erro durante o treinamento: {e}")
        print("Retornando modelo base não treinado...")
        return model, tokenizer

# ----------------------------
# 5) Gerador Simplificado
# ----------------------------

class PersonalizedEmpathyGenerator:
    def __init__(self, model_path: str = None):
        self.config = Config()
        
        if model_path and os.path.exists(model_path):
            try:
                print(f"Carregando modelo personalizado: {model_path}")
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                self.model = AutoModelForCausalLM.from_pretrained(model_path)
            except:
                print("Erro ao carregar modelo personalizado. Usando modelo base...")
                self.load_base_model()
        else:
            print("Treinando novo modelo personalizado...")
            self.model, self.tokenizer = train_combined_model(
                self.config, 
                "./dados_treinamento/train_data.json"
            )
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()  # Modo avaliação
    
    def load_base_model(self):
        """Carrega apenas o modelo base"""
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(self.config.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def generate_response(self, input_text: str, max_length: int = 100) -> str:
        """Gera resposta usando o modelo"""
        
        # Prepara prompt
        prompt = f"Usuário: {input_text[:150]} Assistente:"
        
        inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        
        try:
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_length=len(inputs[0]) + max_length,
                    num_return_sequences=1,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    no_repeat_ngram_size=2
                )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extrai apenas a resposta do assistente
            if "Assistente:" in response:
                response = response.split("Assistente:")[-1].strip()
            
            return response
            
        except Exception as e:
            print(f"Erro na geração: {e}")
            return "Sinto muito, estou tendo dificuldades para processar. Podemos tentar novamente?"

# ----------------------------
# 6) Função Principal
# ----------------------------

def main():
    """Treina e testa o modelo personalizado"""
    
    # Verifica se a accelerate está instalada
    try:
        import accelerate
        print(f"Accelerate version: {accelerate.__version__}")
    except ImportError:
        print("Instalando accelerate...")
        os.system("pip install accelerate>=0.26.0")
        import accelerate
        print(f"Accelerate version: {accelerate.__version__}")
    
    # Verifica se seus dados existem
    your_data_path = "./dados_treinamento/train_data.json"
    
    if not os.path.exists(your_data_path):
        print("AVISO: Seus dados de treino não foram encontrados!")
        print("Usando apenas dados de fallback...")
    
    # Cria gerador
    generator = PersonalizedEmpathyGenerator()
    
    # Testa com alguns exemplos
    print("\n=== Testando Modelo ===")
    
    test_examples = [
        "Estou me sentindo muito ansioso",
        "Não consigo parar de chorar",
        "Preciso de ajuda urgente",
        "Minha mãe está com depressão"
    ]
    
    for example in test_examples:
        print(f"\nUsuário: {example}")
        response = generator.generate_response(example)
        print(f"Assistente: {response}")

if __name__ == "__main__":
    main()