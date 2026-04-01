def format_prompt(input_text, output_text):
    return f"""You are a helpful college assistant.

### Instruction:
{input_text}

### Response:
{output_text}"""