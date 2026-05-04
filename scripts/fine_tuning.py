# fine_tuning.py

import numpy as np
import torch
from datasets import load_dataset
from transformers import (AutoTokenizer,
                          AutoModelForSequenceClassification,
                          Trainer,
                          TrainingArguments)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
from prompt_engineering import evaluate_zero_shot
from prompt_engineering import evaluate_few_shot
from evaluation_utils import (
    print_accuracy,
    plot_confusion_matrix,
    print_classification_metrics
)

MODEL_NAME = "distilbert-base-uncased"

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)

    acc = accuracy_score(labels, preds)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        average="binary",
        zero_division=0
    )

    return {
        "accuracy": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall
    }

def main():

    # Load dataset
    dataset = load_dataset("imdb")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Tokenization
    def tokenize(example):
        return tokenizer(example["text"], truncation=True, padding="max_length", max_length=256)

    encoded = dataset.map(tokenize, batched=True)
    encoded = encoded.rename_column("label", "labels")
    encoded.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    # Load model
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    # Training arguments
    training_args = TrainingArguments(
        output_dir="./ft_results",
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=2,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_dir="./logs",
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        report_to="none"
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=encoded["train"].shuffle(seed=42).select(range(5000)),
        eval_dataset=encoded["test"].select(range(1000)),
        compute_metrics=compute_metrics
    )

    # Train
    trainer.train()
    print("Training completed.")

    # Predictions
    predictions = trainer.predict(encoded["test"].select(range(1000)))

    preds = np.argmax(predictions.predictions, axis=1)
    labels = predictions.label_ids

    print("\n Fine-tuned Model Evaluation ")

    print_accuracy(labels, preds)
    print_classification_metrics(labels, preds)
    plot_confusion_matrix(labels, preds)

    # Fine-tuned accuracy
    fine_tune_acc = accuracy_score(labels, preds)
    print(f"Fine-tuning accuracy: {fine_tune_acc:.3f}")

    # Compare with baselines
    zero_shot_acc = evaluate_zero_shot()
    few_shot_acc = evaluate_few_shot()

    # Performance visualization
    methods = ["Zero-shot", "Few-shot", "Fine-tuned"]
    accuracy = [zero_shot_acc, few_shot_acc, fine_tune_acc]

    plt.bar(methods, accuracy, color=["gray", "orange", "green"])
    plt.ylabel("Accuracy")
    plt.title("Model Performance Comparison")
    plt.ylim(0, 1.05)
    plt.savefig("model_performance.png")
    plt.show()

    return labels, preds


if __name__ == "__main__":
    main()

"""
DistilBertForSequenceClassification LOAD REPORT from: distilbert-base-uncased

Epoch	Training Loss	Validation Loss	Accuracy	F1	Precision	Recall
1	No log	0.787346	0.668000	0.000000	0.000000	0.000000
2	0.328961	0.362912	0.860000	0.000000	0.000000	0.000000

"""