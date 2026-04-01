from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import evaluate
import time

# ----------------------------
# TIMER START
# ----------------------------
start_time = time.time()

print("⏳ Loading ROUGE metric...")
rouge = evaluate.load("rouge")

# ----------------------------
# MODEL NAMES (FIXED)
# ----------------------------
base_model_name = "gpt2-medium"
finetuned_model_path = "./results/final_model"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"⚙️ Using device: {device}")

# ----------------------------
# LOAD BASE MODEL
# ----------------------------
print("⏳ Loading base model...")
base_tokenizer = AutoTokenizer.from_pretrained(base_model_name)
base_model = AutoModelForCausalLM.from_pretrained(base_model_name).to(device)

# ----------------------------
# LOAD FINE-TUNED MODEL
# ----------------------------
print("⏳ Loading fine-tuned model...")
ft_tokenizer = AutoTokenizer.from_pretrained(finetuned_model_path)
ft_model = AutoModelForCausalLM.from_pretrained(finetuned_model_path).to(device)

# ----------------------------
# GENERATION FUNCTION
# ----------------------------
def generate(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    outputs = model.generate(
    **inputs,
    max_new_tokens=120,
    repetition_penalty=1.2,
    no_repeat_ngram_size=2,
    temperature=0.7,
    top_p=0.9
)

    return tokenizer.decode(outputs[0], skip_special_tokens=True)


# ----------------------------
# TEST QUESTIONS
# ----------------------------
test_questions = [
    "Explain overfitting in machine learning",
    "What is normalization in databases?",
    "Explain operating system scheduling",
    "What is Python list comprehension?"
]

references = [
    "Overfitting occurs when a model learns noise instead of patterns.",
    "Normalization organizes database tables to reduce redundancy.",
    "OS scheduling decides which process runs at what time.",
    "List comprehension is a concise way to create lists in Python."
]

base_outputs = []
ft_outputs = []

print("\n🔍 COMPARISON STARTED...\n")

# ----------------------------
# EVALUATION LOOP
# ----------------------------
for i, question in enumerate(test_questions):
    step_start = time.time()

    prompt = f"Question: {question}\nAnswer:"

    base_resp = generate(base_model, base_tokenizer, prompt)
    ft_resp = generate(ft_model, ft_tokenizer, prompt)

    base_outputs.append(base_resp)
    ft_outputs.append(ft_resp)

    print(f"\n🧪 Question {i+1}: {question}\n")
    print("🔹 Base Model:\n", base_resp)
    print("\n🔹 Fine-tuned Model:\n", ft_resp)

    step_time = time.time() - step_start
    print(f"\n⏱️ Time for this question: {step_time:.2f} sec")
    print("\n" + "="*60)


# ----------------------------
# ROUGE SCORE
# ----------------------------
print("\n📊 Calculating ROUGE scores...")
results = rouge.compute(predictions=ft_outputs, references=references)

print("\n📊 ROUGE SCORES:\n")
for key, value in results.items():
    print(f"{key}: {value:.4f}")


# ----------------------------
# TOTAL TIME
# ----------------------------
total_time = time.time() - start_time
print(f"\n⏳ Total evaluation time: {total_time/60:.2f} minutes")