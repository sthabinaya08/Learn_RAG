import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Load embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 2. Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(
    name="rag_chunked_knowledge_base"
)

# 3. Get user's question
question = input("\nAsk a question: ")

# 4. Convert question into embedding
question_embedding = model.encode(question)

# 5. Retrieve candidate chunks
results = collection.query(
    query_embeddings=[question_embedding.tolist()],
    n_results=10,
    include=["documents", "metadatas", "embeddings", "distances"]
)

documents = results["documents"][0]
metadatas = results["metadatas"][0]
embeddings = np.array(results["embeddings"][0])

# 6. Configure MMR
LAMBDA = 0.3
K = 3

# 7. Calculate cosine similarity
def cosine_similarity(a, b):
    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

# 8. Select first chunk (most relevant)
selected_indices = []

query_similarities = [
    cosine_similarity(question_embedding, embedding)
    for embedding in embeddings
]

first_index = int(np.argmax(query_similarities))
selected_indices.append(first_index)

# 9. Select remaining chunks using MMR
while len(selected_indices) < min(K, len(documents)):

    best_score = float("-inf")
    best_index = None

    for i in range(len(documents)):

        if i in selected_indices:
            continue

        relevance = query_similarities[i]

        redundancy = max(
            cosine_similarity(embeddings[i], embeddings[j])
            for j in selected_indices
        )

        mmr_score = (
            LAMBDA * relevance
            - (1 - LAMBDA) * redundancy
        )

        print(
            f"Candidate: {documents[i][:50]} | "
            f"Relevance: {relevance:.4f} | "
            f"Redundancy: {redundancy:.4f} | "
            f"MMR: {mmr_score:.4f}"
        )

        if mmr_score > best_score:
            best_score = mmr_score
            best_index = i

    selected_indices.append(best_index)

# 10. Display selected chunks
print("\n========== MMR RESULTS ==========")

for rank, index in enumerate(selected_indices, start=1):
    print(f"\nResult {rank}")
    print("Source:", metadatas[index]["source"])
    print("Content:", documents[index])
    print("Relevance:", round(query_similarities[index], 4))