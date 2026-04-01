from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model
import torch

# ✅ Lightweight model
model_name = "gpt2-medium"

# ----------------------------
# TOKENIZER
# ----------------------------
tokenizer = AutoTokenizer.from_pretrained(model_name)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ----------------------------
# DATASET
# ----------------------------
dataset = load_dataset("json", data_files="processed_dataset.json")

def tokenize(example):
    tokens = tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )

    tokens["labels"] = tokens["input_ids"].copy()

# ignore padding tokens in loss
    tokens["labels"] = [
       (-100 if token == tokenizer.pad_token_id else token)
       for token in tokens["labels"]
]
    return tokens

tokenized_dataset = dataset.map(
    tokenize,
    batched=True,
    remove_columns=dataset["train"].column_names
)

tokenized_dataset.set_format(type="torch")

# ----------------------------
# MODEL LOADING (LIGHT MODE)
# ----------------------------
model = AutoModelForCausalLM.from_pretrained(model_name)
model.config.pad_token_id = tokenizer.eos_token_id

# ----------------------------
# LoRA CONFIG (PEFT)
# ----------------------------
lora_config = LoraConfig(
    r=4,                     # smaller rank → less memory
    lora_alpha=8,
    target_modules=["c_attn"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)

# ----------------------------
# TRAINING CONFIG
# ----------------------------
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_train_epochs=1,
    logging_dir="./logs",
    logging_steps=20,
    logging_strategy="steps",
    save_steps=200,
    save_total_limit=2,
    learning_rate=2e-4,
    report_to="none"
)

# ----------------------------
# TRAINER
# ----------------------------
trainer = Trainer(
    model=model,
    train_dataset=tokenized_dataset["train"],
    args=training_args,
    tokenizer=tokenizer
)

# ----------------------------
# TRAIN
# ----------------------------
print("🚀 Training started...\n")
trainer.train()

# ----------------------------
# SAVE MODEL
# ----------------------------
model.save_pretrained("./results/final_model")
tokenizer.save_pretrained("./results/final_model")

print("\n✅ Training complete! Model saved in ./results/final_model")