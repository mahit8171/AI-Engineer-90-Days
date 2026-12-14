from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")

text = "Artificial Intelligence is changing the world."

# Encode
encoded = tokenizer.encode(text)

print("Encoded IDs:", encoded)

# Decode
decoded = tokenizer.decode(encoded)

print("Decoded Text:", decoded)