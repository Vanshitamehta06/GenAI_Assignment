from datasets import load_dataset
import json

def load_and_save_dataset(sample_size=1500):
    dataset = load_dataset("databricks/databricks-dolly-15k")

    data = dataset["train"].select(range(sample_size * 2))  
    # take extra → we'll filter later

    cleaned_data = []

    for item in data:
        instruction = item["instruction"].strip()
        response = item["response"].strip()

        # ❌ REMOVE BAD SAMPLES
        if len(response) < 20:
            continue
        if "I don't know" in response:
            continue
        if "I'm not sure" in response:
            continue
        if len(response) > 400:
            continue
        if instruction == "" or response == "":
            continue

        cleaned_data.append({
            "input": instruction,
            "output": response
        })

        if len(cleaned_data) >= sample_size:
            break

    with open("raw_dataset.json", "w") as f:
        json.dump(cleaned_data, f, indent=4)

    print(f"✅ Cleaned and saved {len(cleaned_data)} samples")

if __name__ == "__main__":
    load_and_save_dataset(1500)