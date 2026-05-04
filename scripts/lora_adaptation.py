# lora_adaptation.py

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt

MODEL_NAME = "distilbert-base-uncased" #as specified in assignment, the model to be used for LoRA Experiments is	distilbert-base-uncased

# Metric computation function
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=1)
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    return {"accuracy": acc, "f1": f1, "precision": precision, "recall": recall}


# Main training function
def main():
    # Load dataset
    dataset = load_dataset("imdb")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Tokenization
    def tokenize(example):
        return tokenizer(example["text"], truncation=True, padding="max_length", max_length=256)

    dataset = dataset.map(tokenize, batched=True)
    dataset = dataset.rename_column("label", "labels")
    dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    # Load model
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    # LoRA config
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["q_lin", "v_lin"] #target_modules=["query", "value"] matches **BERT / **RoBERTa architectures not the distilbert-base-uncased
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Training arguments
    training_args = TrainingArguments(
        output_dir="./lora_results",
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=2,
        eval_strategy="epoch",
        fp16=torch.cuda.is_available(),
        report_to="none"
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"].select(range(5000)),
        eval_dataset=dataset["test"].select(range(1000)),
        compute_metrics=compute_metrics
    )

    # Train
    trainer.train()
    print("Training completed.")

    # Predictions
    predictions = trainer.predict(dataset["test"].select(range(1000)))
    preds = predictions.predictions.argmax(axis=1)
    labels = predictions.label_ids

    # LoRA accuracy
    lora_acc = accuracy_score(labels, preds)
    print(f"LoRA Adaptation Accuracy: {lora_acc:.3f}")

if __name__ == "__main__":
    main()