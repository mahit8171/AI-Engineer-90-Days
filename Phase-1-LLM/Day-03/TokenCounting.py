from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")

text = """
Large Language Models are trained
on massive amounts of text data.
"""

tokens = tokenizer.encode(text)

print("Token Count:", len(tokens))
print("Tokens:", tokenizer.convert_ids_to_tokens(tokens))