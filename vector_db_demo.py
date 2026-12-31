import chromadb
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Create ChromaDB client
client = chromadb.PersistentClient(
    path="./chroma_db"
)

# Create collection
collection = client.get_or_create_collection(
    name="programming"
)

# Our sample documents
documents = [
    "Python is a programming language.",
    "Elixir is used for concurrent applications.",
    "I enjoy writing software.",
    "Football is a popular sport."
]

# Generate embeddings
embeddings = model.encode(documents).tolist()

# Store documents and embeddings
collection.add(
    ids=["1", "2", "3", "4"],
    documents=documents,
    embeddings=embeddings
)

print("Documents stored successfully!")

# User question
question = "Tell me about software development"

# Convert question into embedding
question_embedding = model.encode(question).tolist()

# Search vector database
results = collection.query(
    query_embeddings=[question_embedding],
    n_results=2
)

print("\nSearch results:")

for i, document in enumerate(results["documents"][0]):
    print(f"\nResult {i + 1}")
    print("Document:", document)
    print("ID:", results["ids"][0][i])
    print("Distance:", results["distances"][0][i])
