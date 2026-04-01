from datasets import load_dataset
import json

def load_and_save_dataset(sample_size=2000):
    dataset = load_dataset("databricks/databricks-dolly-15k")

    data = dataset["train"].select(range(sample_size))

    formatted_data = []

    for item in data:
        formatted_data.append({
            "input": item["instruction"],
            "output": item["response"]
        })

    with open("../data/raw_dataset.json", "w") as f:
        json.dump(formatted_data, f, indent=4)

    print(f"Saved {len(formatted_data)} samples")


if __name__ == "__main__":
    load_and_save_dataset(2000)