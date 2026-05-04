import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

models = ["distilgpt2", "gpt2", "gpt2-medium"]
prompt = "The future of artificial intelligence in health care is"

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)
    for model_name in models:
        print("="*60)
        print(f"Loading {model_name}")
        model = AutoModelForCausalLM.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        generator = pipeline("text-generation", model=model, tokenizer=tokenizer, device=device)

        start = time.time()
        output = generator(prompt, max_new_tokens=60, max_length=60, temperature=0.7, do_sample=True)
        end = time.time()

        print(f"Total parameter: {count_parameters(model):}")
        print("Generated Text:")
        print(output[0]["generated_text"], flush=True)
        print(f"\nInference Time: {end-start:.2f}s\n")
        print(f"Architecture: {model.config.model_type}")
        print(f"Number of layers: {model.config.n_layer}")
        print(f"Hidden size: {model.config.n_embd}")
        print(f"Number of attention heads: {model.config.n_head}")
if __name__ == "__main__":
    main()


"""
Loading distilgpt2
Total parameter: 81912576
Generated Text:
The future of artificial intelligence in health care is a bit uncertain, but it certainly is

Inference Time: 1.78s
Architecture: gpt2
Number of layers: 6
Hidden size: 768
Number of attention heads: 12
******************************
Loading gpt2:
Total parameter: 124439808
Generated Text:
The future of artificial intelligence in health care is uncertain, but it is growing. As companies like Google and Amazon increasingly combine their business models and 
expertise to create personalized health care, the potential for AI has evolved.
What is AI?
AI is a new type of intelligence, a process that uses artificial intelligence to learn and develop new

Inference Time: 2.64s
Architecture: gpt2
Number of layers: 12
Hidden size: 768
Number of attention heads: 12
*********************************
Loading gpt2-medium
Total parameter: 354823168
Generated Text:
The future of artificial intelligence in health care is, by and large, speculative. But it's not impossible. A study published in the May 18 issue of the journal Nature 
finds that using a computer to analyze data from medical applications could save patients money. The team, led by Dr. Michael Siegel of the University of Southern California,

Inference Time: 7.01s
Architecture: gpt2
Number of layers: 24
Hidden size: 1024
Number of attention heads: 16

"""
"""
OBSERVATIONS
1. Model Parameter Summary & Architecture
As we go from distilgpt2 → gpt2 → gpt2-medium, the number of parameters and layers increases substantially, which generally improves model capacity to 
generate coherent and longer text. Hidden size and attention heads also increase, which allows the model to capture more complex patterns and long-range dependencies.

2. Inference Time Comparison
Smaller models (distilgpt2, gpt2) are fast, suitable for real-time applications. gpt2-medium is significantly slower because of larger number of layers and parameters, 
which increases computation per token. Speed vs quality is the classic trade-off here.

3. Text Generation Quality
distilgpt2: Quick, concise, and grammatically correct. Also, very short, lacks context expansion, doesn’t provide examples or deeper explanation.
gpt2: More context and explanation; attempts to elaborate concepts. However,Slight repetition ("AI is a new type of intelligence") and some sentences may feel 
generic or incomplete.
gpt2-medium: Detailed, coherent, includes realistic examples (study, citations). Better handling of multi-sentence reasoning. Slower inference time; slightly longer text may 
require truncation if using small max_new_tokens.

Analysis Summary
Trade-off: Larger models, higher quality but slower.
distilgpt2 is good for lightweight applications where speed matters.
gpt2-medium is suitable for detailed reporting, explanations, or multi-step reasoning.
gpt2 sits in the middle, giving a balance of speed and quality.

"""