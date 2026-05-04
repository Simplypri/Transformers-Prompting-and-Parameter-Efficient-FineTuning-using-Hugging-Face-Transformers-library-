import torch
from transformers import pipeline
from datasets import load_dataset
from sklearn.metrics import accuracy_score

model_name = 'gpt2-large'
device = 0 if torch.cuda.is_available() else -1

def zero_shot_prompt_analysis(review):
    return f"""
Task: Classify sentiment as Positive or Negative.

Review: "{review}"

Sentiment:
"""

def few_shot_prompt_analysis(review):
    return f"""
Task : Classify the sentiment of movie reviews as positive or negative.

Review : " This movie was amazing ! Great acting and plot ."
Sentiment : Positive

Review : " Boring and poorly written . Waste of time ."
Sentiment : Negative

Review : " Absolutely loved it! Will watch again ."
Sentiment : Positive

Review : "{review }"
Sentiment :
"""

def evaluate_zero_shot():
    dataset = load_dataset("imdb", split="test[:100]")
    generator = pipeline("text-generation", model = model_name, device=device) #Sets up a text-generation pipeline using GPT-2
    predictions, labels = [], []

    for sample in dataset:
        print(f"label:{sample['label']}")
        prompt = zero_shot_prompt_analysis(sample["text"][:300])
        print(f"prompt: {prompt}")
        output = generator(prompt, max_new_tokens=10, do_sample =False)
        print(f"output: {output}")
        generated_text = output[0]["generated_text"]
        result_line = generated_text.strip().split("Sentiment:")[-1].strip().split("\n")[0]
        #result = output[0]["generated_text"].split("Sentiment:")[-1].strip().split()[0]
        
        result = "Positive" if "Positive" in result_line else "Negative"
        print(f"result: {result}")
        predictions.append(1 if "Positive" in result else 0)
        labels.append(sample["label"])

    zero_shot_acc = accuracy_score(labels, predictions)
    print(f"Zero-shot Accuracy (100 samples): {zero_shot_acc:.4f}")

    return zero_shot_acc


def evaluate_few_shot():
    dataset = load_dataset("imdb", split="test[:100]")
    generator = pipeline("text-generation", model = model_name, device=device) #Sets up a text-generation pipeline using GPT-2
    predictions, labels = [], []

    for sample in dataset:
        print(f"label:{sample['label']}")
        prompt = few_shot_prompt_analysis(sample["text"][:300])
        print(f"prompt: {prompt}")
        output = generator(prompt, max_new_tokens=10, do_sample =False)
        print(f"output: {output}")
        generated_text = output[0]["generated_text"]
        result_line = generated_text.strip().split("Sentiment:")[-1].strip().split("\n")[0]
        #result = output[0]["generated_text"].split("Sentiment:")[-1].strip().split()[0]
        
        result = "Positive" if "Positive" in result_line else "Negative"
        print(f"result: {result}")
        predictions.append(1 if "Positive" in result else 0)
        labels.append(sample["label"])

    few_shot_acc = accuracy_score(labels, predictions)
    print(f"Few-shot Accuracy (100 samples): {few_shot_acc:.4f}")

    return few_shot_acc

# Q: If Sarah has 2 apples and buys 3 more, how many apples does she have?
# Let's think step by step.
# A: Sarah has 2 apples. She buys 3 more apples. 2 + 3 = 5. Final Answer: 5 apples.
# Q: If Jill has 3 apples and buys 4 more, how many apples does she have?
# Let's think step by step.
# A:

def chain_of_thought():
    generator = pipeline("text-generation", model=model_name, device=device)
    prompt = """


Q: The odd numbers in this group add up to an even number: 4, 8, 9, 15, 12, 2, 1.
A: Adding all the odd numbers (9, 15, 1) gives 25. The answer is False.
Q: The odd numbers in this group add up to an even number: 17,  10, 19, 4, 8, 12, 24.
A: Adding all the odd numbers (17, 19) gives 36. The answer is True.
Q: The odd numbers in this group add up to an even number: 16,  11, 14, 4, 8, 13, 24.
A: Adding all the odd numbers (11, 13) gives 24. The answer is True.
Q: The odd numbers in this group add up to an even number: 17,  9, 10, 12, 13, 4, 2.
A: Adding all the odd numbers (17, 9, 13) gives 39. The answer is False.
Q: The odd numbers in this group add up to an even number: 15, 32, 5, 13, 82, 7, 1. 
A:


"""
    output = generator(prompt, max_new_tokens=30, do_sample=False)
    print("\nChain-of-Thought Output:\n")
    print(output[0]["generated_text"])



def compare_cot_vs_standard():
    generator = pipeline("text-generation", model=model_name, device=device)

    problems = [
        {
            "type": "Arithmetic",
            "question": "If John has 3 apples and buys 4 more, how many apples does he have?",
            "answer": "7"
        },
        {
            "type": "Word Problem",
            "question": "A store sells pencils for $2 each. If Maria buys 3 pencils, how much does she spend?",
            "answer": "6"
        },
        {
            "type": "Logical Reasoning",
            "question": "All dogs are animals. A beagle is a dog. Is a beagle an animal?",
            "answer": "Yes"
        }
    ]

    print("\nChain-of-Thought vs Standard Prompt:\n")
    for p in problems:

        print("Problem Type:", p["type"])
        print("Question:", p["question"])
        print("Expected Answer:", p["answer"])
        print()

        # Standard Prompt
        normal_prompt = f"""
Q: {p["question"]}
A:
"""
        normal_output = generator( normal_prompt, max_new_tokens=40, do_sample=False )
        normal_answer = normal_output[0]["generated_text"]
        print("Standard Prompt Output:")
        print(normal_answer)
        
        # Chain of Thought Prompt
        
        cot_prompt = f"""
Q: {p["question"]}
Let's think step by step.
A:
"""
        cot_output = generator( cot_prompt, max_new_tokens=60, do_sample=False)
        cot_answer = cot_output[0]["generated_text"]
        print("Chain-of-Thought Output:")
        print(cot_answer)


        
if __name__ == "__main__":
    evaluate_zero_shot()
    evaluate_few_shot()
    chain_of_thought()
    compare_cot_vs_standard()
    

"""
label:0
prompt:
Task: Classify sentiment as Positive or Negative.
Review: "First off let me say, If you haven't enjoyed a Van Damme movie since bloodsport, you probably will not like this movie. Most of these movies may not have the best plots or best actors but I enjoy 
these kinds of movies for what they are. This movie is much better than any of the movies the other acti"
Sentiment:
result: Negative
Zero-shot Accuracy (100 samples): 0.87

label:0
prompt:
    Task: Classify sentiment as Positive or Negative.
Review: "This movie was fantastic and well acted."
Sentiment: Positive
Review: "Terrible plot and boring scenes."
Sentiment: Negative
Review: "STAR RATING: ***** Saturday Night **** Friday Night *** Friday Morning ** Sunday Night * Monday Morning <br /><br />Former New Orleans homicide cop Jack Robideaux (Jean Claude Van Damme) is re-assigned to Columbus, a small but violent town in Mexico to help the police there with their efforts to sto"
Sentiment:
result: Negative
Few-shot Accuracy (100 samples): 1.0000


GPT-2 struggles with chain-of-thought reasoning because it is a causal language model trained only to predict the next word in text, not to perform step-by-step arithmetic 
or logical reasoning. Its pretraining does not include instruction-following or structured problem-solving, so when given a “let’s think step by step” prompt, it tends to 
repeat phrases or produce incomplete, irrelevant answers instead of computing. Its context window and model size also limit its ability to maintain multi-step reasoning, 
making GPT-2 unreliable for tasks that require explicit chains of thought


Chain-of-Thought Output:
Q: If Sarah has 2 apples and buys 3 more, how many apples does she have?
Let's think step by step.
A: Sarah has 2 apples. She buys 3 more apples. 2 + 3 = 5. Final Answer: 5 apples.
Q: If Jill has 3 apples and buys 4 more, how many apples does she have?
Let's think step by step.
A:
Sarah has 3 apples. She buys 4 more apples. 2 + 3 = 5. Final Answer: 5 apples.

Problem Type: Arithmetic
Question: If John has 3 apples and buys 4 more, how many apples does he have?
Expected Answer: 7
Standard Prompt Output:
Q: If John has 3 apples and buys 4 more, how many apples does he have?
A:

Problem Type: Word Problem
Question: A store sells pencils for $2 each. If Maria buys 3 pencils, how much does she spend?
Expected Answer: 6
Standard Prompt Output:
Q: A store sells pencils for $2 each. If Maria buys 3 pencils, how much does she spend?
A:
Chain-of-Thought Output:
Q: A store sells pencils for $2 each. If Maria buys 3 pencils, how much does she spend?
Let's think step by step.
A:
1. She buys 3 pencils.

Problem Type: Logical Reasoning
Question: All dogs are animals. A beagle is a dog. Is a beagle an animal?
Expected Answer: Yes
Standard Prompt Output:
Q: All dogs are animals. A beagle is a dog. Is a beagle an animal?
A:
Q: What is a dog?
A: A dog is a dog that is a dog.
Q: What is a dog's name?
A: A dog's name is a dog
Chain-of-Thought Output:
Q: All dogs are animals. A beagle is a dog. Is a beagle an animal?
Let's think step by step.
A:
A beagle is a dog.
"""

## However using a different model such as bigscience/bloom-560m works for logical reasoning

# import torch
# from transformers import pipeline

# model_name = "bigscience/bloomz-560m"
# device = 0 if torch.cuda.is_available() else -1

# def chain_of_thought():
#     generator = pipeline("text-generation", model=model_name, device=device)
#     prompt = 

"""
Q: The odd numbers in this group add up to an even number: 4, 8, 9, 15, 12, 2, 1.
A: Adding all the odd numbers (9, 15, 1) gives 25. The answer is False.
Q: The odd numbers in this group add up to an even number: 17,  10, 19, 4, 8, 12, 24.
A: Adding all the odd numbers (17, 19) gives 36. The answer is True.
Q: The odd numbers in this group add up to an even number: 16,  11, 14, 4, 8, 13, 24.
A: Adding all the odd numbers (11, 13) gives 24. The answer is True.
Q: The odd numbers in this group add up to an even number: 17,  9, 10, 12, 13, 4, 2.
A: Adding all the odd numbers (17, 9, 13) gives 39. The answer is False.
Q: The odd numbers in this group add up to an even number: 15, 32, 5, 13, 82, 7, 1. 
A:

"""
    # output = generator(prompt, max_new_tokens=30, do_sample=False)
    # print("\nChain-of-Thought Output:\n")
    # print(output[0]["generated_text"])

# chain_of_thought()


# Chain-of-Thought Output:

# Q: The odd numbers in this group add up to an even number: 4, 8, 9, 15, 12, 2, 1.
# A: Adding all the odd numbers (9, 15, 1) gives 25. The answer is False.
# Q: The odd numbers in this group add up to an even number: 17,  10, 19, 4, 8, 12, 24.
# A: Adding all the odd numbers (17, 19) gives 36. The answer is True.
# Q: The odd numbers in this group add up to an even number: 16,  11, 14, 4, 8, 13, 24.
# A: Adding all the odd numbers (11, 13) gives 24. The answer is True.
# Q: The odd numbers in this group add up to an even number: 17,  9, 10, 12, 13, 4, 2.
# A: Adding all the odd numbers (17, 9, 13) gives 39. The answer is False.
# Q: The odd numbers in this group add up to an even number: 15, 32, 5, 13, 82, 7, 1. 
# A:


# No


## Compare Standard vs Chain-of-Thought

# import torch
# from transformers import pipeline

# model_name = "bigscience/bloomz-560m"
# device = 0 if torch.cuda.is_available() else -1

# def compare_cot_vs_standard():
#     problems = [
#         {
#             "type": "Arithmetic",
#             "question": "If John has 3 apples and buys 4 more, how many apples does he have?",
#             "answer": "7"
#         },
#         {
#             "type": "Word Problem",
#             "question": "A store sells pencils for $2 each. If Maria buys 3 pencils, how much does she spend?",
#             "answer": "6"
#         },
#         {
#             "type": "Logical Reasoning",
#             "question": "All dogs are animals. A beagle is a dog. Is a beagle an animal?",
#             "answer": "Yes"
#         }
#     ]

#     print("\n--- Chain-of-Thought vs Standard Prompt Demo ---\n")
#     for p in problems:
#         print(f"Problem Type: {p['type']}")
#         print(f"Question: {p['question']}")
#         print(f"Expected Answer: {p['answer']}\n")

#         # Standard Prompt
#         normal_prompt = f"Q: {p['question']}\nA:"
#         normal_output = generator(
#             normal_prompt,
#             max_new_tokens=40,
#             do_sample=False,
#             pad_token_id=tokenizer.eos_token_id
#         )
#         normal_answer = normal_output[0]["generated_text"].split("A:")[-1].strip()
#         print("Standard Prompt Output:")
#         print(normal_answer, "\n")

#         # Chain-of-Thought Prompt
#         cot_prompt = f"Q: {p['question']}\nLet's think step by step.\nA:"
#         cot_output = generator(
#             cot_prompt,
#             max_new_tokens=80,
#             do_sample=False,
#             pad_token_id=tokenizer.eos_token_id
#         )
#         cot_answer = cot_output[0]["generated_text"].split("A:")[-1].strip()
#         print("Chain-of-Thought Output:")
#         print(cot_answer)
#         print("\n" + "="*60 + "\n")



# Problem Type: Logical Reasoning
# Question: All dogs are animals. A beagle is a dog. Is a beagle an animal?
# Expected Answer: Yes

# Both `max_new_tokens` (=80) and `max_length`(=20) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
# Standard Prompt Output:
# Yes, a beagle is an animal. A beagle is a dog. A beagle is a dog. A beagle is a dog. A beagle is a dog. A beagle 

# Chain-of-Thought Output:
# Yes, a beagle is an animal