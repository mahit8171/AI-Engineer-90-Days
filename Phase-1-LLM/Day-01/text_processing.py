import re

text = """
Artificial Intelligence is transforming the world.
Machine Learning is a part of Artificial Intelligence.
Generative AI can generate text and images.
"""

# Convert text to lowercase
text = text.lower()

# Remove punctuation
text = re.sub(r'[^\w\s]', '', text)

# Tokenize text
tokens = text.split()

# Count words
word_count = len(tokens)

# Unique words
unique_words = set(tokens)

print("Processed Text:", text)

print("\nTokens:")
print(tokens)

print("\nTotal Words:", word_count)

print("Unique Words:", len(unique_words))

