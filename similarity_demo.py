from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

sentences = [
    "I love programming.",
    "I enjoy writing code.",
    "I like eating pizza."
]

embeddings = model.encode(sentences)

similarity = cosine_similarity(embeddings)

print(similarity)