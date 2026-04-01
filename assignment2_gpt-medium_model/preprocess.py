import json
from prompt_template import format_prompt

input_path = "raw_dataset.json"
output_path = "processed_dataset.json"

with open(input_path, "r") as f:
    data = json.load(f)

processed = []

for item in data:
    formatted = format_prompt(item["input"], item["output"])
    processed.append({"text": formatted})

with open(output_path, "w") as f:
    json.dump(processed, f, indent=4)

print(f"✅ Processed {len(processed)} samples!")