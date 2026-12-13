from gensim.models import Word2Vec

# 1. Training data
sentences = [
    ["machine", "learning", "is", "interesting"],
    ["deep", "learning", "is", "powerful"],
    ["machine", "learning", "uses", "data"],
    ["deep", "learning", "uses", "neural", "networks"],
    ["artificial", "intelligence", "is", "powerful"],
    ["data", "science", "uses", "machine", "learning"]
]

# 2. Train Word2Vec
model = Word2Vec(
    sentences=sentences,
    vector_size=50,
    window=3,
    min_count=1,
    workers=1,
    sg=1,
    epochs=100
)

'''
Word2Vec model trained on the provided sentences.

'''


# 3. Get embedding of a word
vector = model.wv["learning"]

print("Embedding:")
print(vector)

# 4. Find similar words
similar_words = model.wv.most_similar(
    "learning",
    topn=3
)

print("Similar Words:")
print(similar_words)

# 5. Calculate similarity
score = model.wv.similarity(
    "machine",
    "learning"
)

print("Similarity:", score)