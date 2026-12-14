from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")

def count_tokens(text):
    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False
    )
    return len(token_ids)


text = "I am building an AI assistant using Python."

print("Total Tokens:", count_tokens(text))