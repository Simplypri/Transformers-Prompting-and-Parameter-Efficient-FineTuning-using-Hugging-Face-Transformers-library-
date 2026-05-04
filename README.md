Large Language Model Exploration with Hugging Face

Project Overview

This project explores the capabilities, limitations, and practical behavior of Large Language Models (LLMs) using the Hugging Face ecosystem. The experiments include model comparison, prompt engineering, fine-tuning, parameter-efficient adaptation using LoRA, and analysis of text generation strategies. The goal of this project is to understand how different transformer models behave under various prompting techniques, how fine-tuning affects performance, and how model size influences computational efficiency.
The project also evaluates generation quality, bias behavior, hallucination in edge cases, and decoding strategies used during text generation.

File Descriptions

1. demo_notebook.ipynb
Interactive notebook demonstrating the full workflow of the project including loading models, prompt experiments, fine-tuning, and generation analysis.

2. model_exploration.py
Loads and compares different language models available in Hugging Face. Demonstrates how model size influences inference behavior and output quality.

3. prompt_engineering.py
Implements prompting strategies including:
a. Zero-shot prompting
b. Few-shot prompting
c. Chain-of-thought prompting

4. fine_tuning.py
Demonstrates full model fine-tuning using Hugging Face Trainer API on benchmark datasets.

5. lora_adaptation.py
Implements parameter-efficient fine-tuning using LoRA to reduce memory and compute requirements.

6. generation_analysis.py
Runs advanced text generation experiments including:
a. Decoding strategy comparison
b. Bias testing
c. Edge case hallucination testing
d. Model scaling analysis

7. evaluation_utils.py
Contains utility functions for evaluation and visualization including:
a. generation length analysis
b. inference speed plots
c. GPU memory usage plots

Environment Setup

Used a Python virtual environment.

Step 1: Create Virtual Environment
python -m venv hf_llm_env

Activate environment:
Windows
hf_llm_env\Scripts\activate

Step 2: Install Dependencies
Install required libraries:

pip install transformers
pip install datasets
pip install torch torchvision
pip install accelerate
pip install bitsandbytes
pip install matplotlib seaborn
pip install pandas numpy
pip install scikit-learn
pip install nltk
pip install peft

Running the Project

1 Model Exploration

Run the script to compare different pretrained language models. python model_exploration.py. This script loads several transformer models and compares their responses on test prompts.

2 Prompt Engineering Experiments

python prompt_engineering.py This module evaluates multiple prompting strategies including Zero-shot prompting, Few-shot prompting and Chain-of-thought prompting
The results illustrate how structured prompts influence model reasoning.

3 Fine-Tuning a Model

python fine_tuning.py. This script demonstrates supervised fine-tuning using Hugging Face Trainer. Datasets used include IMDB sentiment dataset
Fine-tuning improves task-specific performance by adapting the model weights to the training data.

4 LoRA Parameter-Efficient Fine-Tuning

python lora_adaptation.py This module applies Low-Rank Adaptation (LoRA) using the PEFT library. LoRA significantly reduces training cost by updating only a small number of parameters instead of the full model. Benefits include Lower GPU memory usage, Faster training and Efficient experimentation

5 Text Generation Analysis

python generation_analysis.py. This script runs several generation experiments including Decoding Strategy Comparison and Tests different generation strategies includinh Greedy decoding, Beam search, Nucleus sampling, High temperature sampling, Repetition penalty, Bias Analysis. Prompts are used to evaluate potential social biases learned during training. Edge Case Testing Tests nonsensical prompts to observe hallucination behavior. Scaling Analysis Compares model sizes: distilgpt2, gpt2,  gpt2-medium
Metrics analyzed: Inference latency and GPU memory usage

Example Outputs
Greedy decoding
Often produces repetitive deterministic outputs.

Nucleus sampling
Produces more diverse and creative text by sampling from high probability tokens.

High temperature sampling
Increases randomness but may reduce coherence.

Key Observations

Model Size vs Performance: Larger models typically generate more coherent responses but require significantly more computational resources.
Prompt Engineering Impact: Few-shot prompts significantly improve task accuracy compared to zero-shot prompts.
Chain-of-Thought Limitations: Some base models struggle to produce logically consistent reasoning because they were not instruction-tuned for reasoning tasks.
Decoding Strategy Tradeoffs: Greedy and beam search maximize likelihood but may produce repetitive text, while sampling-based methods improve diversity.