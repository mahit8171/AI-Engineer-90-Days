from gensim.models import Word2Vec

sentences = [
    ["python", "programming", "language"],
    ["java", "programming", "language"],
    ["machine", "learning", "ai"],
    ["deep", "learning", "neural", "network"],
    ["python", "machine", "learning"],
    ["ai", "machine", "intelligence"],
]

model = Word2Vec(
    sentences=sentences,
    vector_size=50,
    window=3,
    min_count=1,
    workers=1,
    epochs=100
)

while True:
    word1 = input("Enter first word (or exit): ").lower()

    if word1 == "exit":
        break

    word2 = input("Enter second word: ").lower()

    if word1 in model.wv and word2 in model.wv:
        score = model.wv.similarity(word1, word2)
        print("Similarity:", round(score, 4))
    else:
        print("Word not found in vocabulary!")