#basic_rag.py
import chromadb
from langchain_ollama import ChatOllama
from sentence_transformers import SentenceTransformer

# STEP 1: Load the embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

llm = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0
)

# STEP 2: Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

# Create or access our RAG collection
collection = client.get_or_create_collection(
    name="rag_knowledge_base",
    metadata={"hnsw:space": "cosine"}
)

# STEP 3: Prepare our knowledge documents
documents = [
    "Python is a high-level programming language used for web development, automation, and data science.",

    "Elixir is a functional programming language built on the Erlang VM. It is designed for concurrent and fault-tolerant applications.",

    "Phoenix is a web framework written in Elixir. It is used to build scalable web applications and APIs.",

    "PostgreSQL is a relational database management system. It stores data in tables and supports SQL queries.",

    "RAG stands for Retrieval-Augmented Generation. It retrieves relevant external information and provides it to a language model to help generate answers."
]

# STEP 4: Generate embeddings for our documents
embeddings = model.encode(documents).tolist()

# STEP 5: Store documents and embeddings in ChromaDB
collection.upsert(
    ids=["1", "2", "3", "4", "5"],
    documents=documents,
    embeddings=embeddings
)

print("Knowledge base is ready!")

# STEP 6: Get a question from the user
question = input("\nAsk a question: ")

# STEP 7: Convert the question into an embedding
question_embedding = model.encode(question).tolist()

# STEP 8: Retrieve the most relevant documents
results = collection.query(
    query_embeddings=[question_embedding],
    n_results=2,
    include=["documents", "distances"]
)   

retrieved_documents = results["documents"][0]
distances = results["distances"][0]

# Maximum acceptable cosine distance
MAX_DISTANCE = 0.50

relevant_documents = []

for document, distance in zip(retrieved_documents, distances):

    print(f"\nDistance: {distance:.4f}")
    print(f"Document: {document}")

    if distance <= MAX_DISTANCE:
        relevant_documents.append(document)

print("\nRelevant documents:")

for document in relevant_documents:
    print("-", document)

if not relevant_documents:
    print("No sufficiently relevant documents found.")

print("\nRetrieval scores:")

if not relevant_documents:

    print("\nFinal Answer:")
    print("I don't know based on the provided information.")

else:

    context = "\n\n".join(relevant_documents)

    prompt = f"""
You are a question-answering assistant.

Answer using ONLY the information explicitly
provided in the context.

Do not use external knowledge.
Do not guess or make unsupported conclusions.

If the context does not contain enough information,
say:
"I don't know based on the provided information."

Context:
{context}

Question:
{question}

Answer:
"""

    print("\nGenerating answer...")

    response = llm.invoke(prompt)

    print("\nFinal Answer:")
    print(response.content)
