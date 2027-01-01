import chromadb
from sentence_transformers import SentenceTransformer

# 1. Load embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 2. Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

# 3. Get collection
collection = client.get_collection(
    name="rag_chunked_knowledge_base"
)

# 4. Ask question
question = input("\nAsk a question: ")

# 5. Convert question into embedding
question_embedding = model.encode(question).tolist()

# 6. Search without filtering
normal_results = collection.query(
    query_embeddings=[question_embedding],
    n_results=3,
    include=["documents", "metadatas", "distances"]
)

# 7. Search with metadata filtering
filtered_results = collection.query(
    query_embeddings=[question_embedding],
    n_results=3,
    where={"source": "postgresql.txt"},
    include=["documents", "metadatas", "distances"]
)

# 8. Display normal search results
print("\n========== NORMAL SEARCH ==========")

for i in range(len(normal_results["documents"][0])):
    print(f"\nResult {i + 1}")
    print("Source:", normal_results["metadatas"][0][i]["source"])
    print("Content:", normal_results["documents"][0][i])
    print("Distance:", round(normal_results["distances"][0][i], 4))

# 9. Display filtered search results
print("\n========== ELIXIR-ONLY SEARCH ==========")

for i in range(len(filtered_results["documents"][0])):
    print(f"\nResult {i + 1}")
    print("Source:", filtered_results["metadatas"][0][i]["source"])
    print("Content:", filtered_results["documents"][0][i])
    print("Distance:", round(filtered_results["distances"][0][i], 4))