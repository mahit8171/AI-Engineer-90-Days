from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")

text = "I am learning AI Engineering."

result = tokenizer(text)

print(result)