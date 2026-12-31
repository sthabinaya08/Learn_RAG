import numpy as np

sentence_a = np.array([0.8, 0.6, 0.1])
sentence_b = np.array([0.7, 0.7, 0.2])
sentence_c = np.array([-0.5, 0.1, 0.9])

def cosine_similarity(a, b):
    dot_product = np.dot(a, b)

    magnitude_a = np.linalg.norm(a)
    magnitude_b = np.linalg.norm(b)

    return dot_product / (magnitude_a * magnitude_b)


print("A vs B:", cosine_similarity(sentence_a, sentence_b))
print("A vs C:", cosine_similarity(sentence_a, sentence_c))