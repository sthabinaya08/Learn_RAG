import chromadb
from sentence_transformers import SentenceTransformer

# 1. Load embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 2. Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

# 3. Load both collections
small_collection = client.get_collection(
    name="rag_chunked_knowledge_base"
)

large_collection = client.get_collection(
    name="rag_chunked_knowledge_base_v2"
)

# 4. Ask a question
question = input("\nAsk a question: ")

# 5. Convert question into embedding
question_embedding = model.encode(question).tolist()

# 6. Search the small-chunk collection
small_results = small_collection.query(
    query_embeddings=[question_embedding],
    n_results=3,
    include=["documents", "metadatas", "distances"]
)

# 7. Search the large-chunk collection
large_results = large_collection.query(
    query_embeddings=[question_embedding],
    n_results=3,
    include=["documents", "metadatas", "distances"]
)

# 8. Display small-chunk results
print("\n========== SMALL CHUNKS (100/20) ==========")

for i in range(len(small_results["documents"][0])):
    print(f"\nResult {i + 1}")
    print("Source:", small_results["metadatas"][0][i]["source"])
    print("Content:", small_results["documents"][0][i])
    print("Distance:", round(small_results["distances"][0][i], 4))

# 9. Display large-chunk results
print("\n========== LARGE CHUNKS (300/60) ==========")

for i in range(len(large_results["documents"][0])):
    print(f"\nResult {i + 1}")
    print("Source:", large_results["metadatas"][0][i]["source"])
    print("Content:", large_results["documents"][0][i])
    print("Distance:", round(large_results["distances"][0][i], 4))