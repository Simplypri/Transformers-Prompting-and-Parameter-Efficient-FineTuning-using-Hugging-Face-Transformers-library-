# evaluation_utils.py

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

## Accuracy Metric
def print_accuracy(labels, preds):
    labels = np.array(labels)
    preds = np.array(preds)
    acc = np.mean(labels == preds)
    print("Accuracy:", round(acc, 4))

## Confusion Matrix
def plot_confusion_matrix(labels, preds):
    cm = confusion_matrix(labels, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.title("Confusion Matrix")
    plt.show()

## Classification Report
def print_classification_metrics(labels, preds):
    report = classification_report(labels, preds)
    print("\nClassification Report")
    print(report)

## Generation Length Analysis
def analyze_generation_lengths(texts):
    lengths = [len(t.split()) for t in texts]
    print("\n Generation Length Stats")
    print("Average length:", round(np.mean(lengths), 2))
    print("Min length:", np.min(lengths))
    print("Max length:", np.max(lengths))

## Scaling Visualization
def plot_model_speed(models, times):
    plt.figure()
    plt.bar(models, times)
    plt.title("Model Inference Speed Comparison")
    plt.ylabel("Time (seconds)")
    plt.xlabel("Model")
    plt.show()

def plot_memory_usage(models, memory):
    plt.figure()
    plt.bar(models, memory)
    plt.title("GPU Memory Usage by Model")
    plt.ylabel("Memory (MB)")
    plt.xlabel("Model")
    plt.show()