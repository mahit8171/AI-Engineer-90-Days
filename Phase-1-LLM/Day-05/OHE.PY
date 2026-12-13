import numpy as np

words = ["cat", "dog", "king", "queen"]

vocab_size = len(words)

for index, word in enumerate(words):
    vector = np.zeros(vocab_size)
    vector[index] = 1

    print(word, vector)