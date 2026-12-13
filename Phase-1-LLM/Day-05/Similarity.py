import numpy as np

A = np.array([1, 2, 3])
B = np.array([2, 4, 6])

dot_product = np.dot(A, B)

magnitude_A = np.linalg.norm(A)
magnitude_B = np.linalg.norm(B)

similarity = dot_product / (
    magnitude_A * magnitude_B
)

print("Cosine Similarity:", similarity)


from sklearn.metrics.pairwise import cosine_similarity

A = [[1, 2, 3]]
B = [[2, 4, 6]]

score = cosine_similarity(A, B)

print(score)