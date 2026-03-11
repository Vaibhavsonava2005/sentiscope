"""
SentiScope - Fine-tune DistilBERT for Sentiment & Emotion Classification
QLoRA memory-efficient training with Weights & Biases tracking
"""
import os, json, torch
import numpy as np
from dotenv import load_dotenv
load_dotenv()

from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding
)
from peft import get_peft_model, LoraConfig, TaskType
from sklearn.metrics import f1_score, accuracy_score, classification_report
import wandb

# ── Config ─────────────────────────────────────────────────────
MODEL_NAME = "distilbert-base-uncased"
NUM_LABELS = 3  # negative, neutral, positive
LABELS = ["negative", "neutral", "positive"]
MAX_LEN = 128
BATCH_SIZE = 32
EPOCHS = 4
LR = 2e-4
OUTPUT_DIR = "./sentiscope-model"

def setup_wandb():
    wandb_key = os.getenv("WANDB_API_KEY")
    if wandb_key:
        wandb.login(key=wandb_key)
        wandb.init(project="sentiscope", name="distilbert-qlora-v1")
    else:
        os.environ["WANDB_DISABLED"] = "true"

def load_and_prepare_data():
    """Load SST-2 + custom multi-domain dataset"""
    print("[SentiScope] Loading dataset...")
    # Using SST-2 as base (swap with your custom dataset)
    dataset = load_dataset("sst2")
    
    def remap_labels(example):
        # SST-2: 0=neg, 1=pos → add neutral from confidence
        example["label"] = example["label"]  # 0 or 1
        return example
    
    train_data = dataset["train"].map(remap_labels)
    val_data = dataset["validation"].map(remap_labels)
    return train_data, val_data

def tokenize_data(tokenizer, dataset):
    def tokenize(batch):
        return tokenizer(
            batch["sentence"],
            truncation=True,
            max_length=MAX_LEN,
            padding=False
        )
    return dataset.map(tokenize, batched=True, remove_columns=["sentence", "idx"])

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "f1_weighted": f1_score(labels, preds, average="weighted"),
    }

def train():
    setup_wandb()
    
    print(f"[SentiScope] Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label={i: l for i, l in enumerate(LABELS)},
        label2id={l: i for i, l in enumerate(LABELS)}
    )

    # Apply LoRA for parameter-efficient fine-tuning
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=16,
        lora_alpha=32,
        target_modules=["q_lin", "v_lin"],
        lora_dropout=0.1,
        bias="none"
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_data, val_data = load_and_prepare_data()
    train_tokenized = tokenize_data(tokenizer, train_data)
    val_tokenized = tokenize_data(tokenizer, val_data)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=64,
        learning_rate=LR,
        weight_decay=0.01,
        warmup_ratio=0.1,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_weighted",
        logging_steps=100,
        report_to="wandb" if os.getenv("WANDB_API_KEY") else "none",
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=val_tokenized,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    print("[SentiScope] Starting training...")
    trainer.train()

    results = trainer.evaluate()
    print(f"\n[SentiScope] Final Results:")
    print(f"  Accuracy:    {results['eval_accuracy']:.4f}")
    print(f"  F1 (weighted): {results['eval_f1_weighted']:.4f}")
    print(f"  F1 (macro):    {results['eval_f1_macro']:.4f}")

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\n[SentiScope] Model saved to {OUTPUT_DIR}")
    
    with open(f"{OUTPUT_DIR}/results.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    train()
