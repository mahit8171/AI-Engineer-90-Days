from transformers import AutoTokenizer


tokenizer = AutoTokenizer.from_pretrained("gpt2")

text = "I am learning Generative AI with Python."


tokens = tokenizer.tokenize(text)


token_ids = tokenizer.convert_tokens_to_ids(tokens)

print("Original Text:", text)
print("Tokens:", tokens)
print("Token IDs:", token_ids)