import chromadb
from sentence_transformers import SentenceTransformer

# 1. Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 2. Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

# 3. Get our chunked collection
collection = client.get_collection(
    name="rag_chunked_knowledge_base"
)

# 4. Get the user's question
question = input("\nAsk a question: ")

# 5. Convert question into an embedding
question_embedding = model.encode(question).tolist()

# 6. Search ChromaDB
results = collection.query(
    query_embeddings=[question_embedding],
    n_results=3,
    include=["documents", "metadatas", "distances"]
)

# 7. Display retrieved chunks
MAX_DISTANCE = 0.50

print("\nRetrieved relevant chunks:")

relevant_chunks = []

for i in range(len(results["documents"][0])):

    document = results["documents"][0][i]
    metadata = results["metadatas"][0][i]
    distance = results["distances"][0][i]

    if distance <= MAX_DISTANCE:

        relevant_chunks.append(document)

        print(f"\nResult {len(relevant_chunks)}")
        print("Document:", document)
        print("Metadata:", metadata)
        print("Distance:", round(distance, 4))

if not relevant_chunks:
    print("No sufficiently relevant information found.")