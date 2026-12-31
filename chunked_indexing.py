import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 2. Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

# Use a new collection for chunk-based indexing
collection = client.get_or_create_collection(
    name="rag_chunked_knowledge_base",
    metadata={"hnsw:space": "cosine"}
)

# 3. Original documents
documents = [
    {
        "id": "doc_1",
        "source": "python.txt",
        "content": "Python is a high-level programming language. It is widely used for web development, automation, artificial intelligence, and data science. Python has a simple syntax and supports multiple programming paradigms."
    },
    {
        "id": "doc_2",
        "source": "elixir.txt",
        "content": "Elixir is a functional programming language built on the Erlang VM. It is designed for concurrent and fault-tolerant applications. Elixir uses lightweight processes and the Actor model for concurrency."
    },
    {
        "id": "doc_3",
        "source": "phoenix.txt",
        "content": "Phoenix is a web framework written in Elixir. It is used to build scalable web applications and APIs. Phoenix provides features such as routing, controllers, channels, and real-time communication."
    },
    {
        "id": "doc_4",
        "source": "postgresql.txt",
        "content": "PostgreSQL is a relational database management system. It stores information in tables consisting of rows and columns. PostgreSQL supports SQL queries, indexes, and transactions to maintain data consistency and improve query performance."
    },
    {
        "id": "doc_5",
        "source": "rag.txt",
        "content": "RAG stands for Retrieval-Augmented Generation. It retrieves relevant external information and provides it to a language model to help generate answers. RAG combines information retrieval with language model generation."
    }
]

# 4. Create text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

# 5. Split documents and collect metadata
all_chunks = []
all_ids = []
all_metadatas = []

for document in documents:

    chunks = text_splitter.split_text(document["content"])

    for index, chunk in enumerate(chunks):

        all_chunks.append(chunk)

        all_ids.append(
            f'{document["id"]}_chunk_{index + 1}'
        )

        all_metadatas.append({
            "source": document["source"],
            "document_id": document["id"],
            "chunk_number": index + 1
        })

# 6. Generate embeddings for all chunks
embeddings = model.encode(all_chunks).tolist()

# 7. Store everything in ChromaDB
collection.upsert(
    ids=all_ids,
    documents=all_chunks,
    embeddings=embeddings,
    metadatas=all_metadatas
)

# 8. Display results
print("Original documents:", len(documents))
print("Total chunks:", len(all_chunks))
print("Chunks stored successfully!")

for i, chunk in enumerate(all_chunks):

    print(f"\nChunk ID: {all_ids[i]}")
    print(f"Source: {all_metadatas[i]['source']}")
    print(f"Chunk number: {all_metadatas[i]['chunk_number']}")
    print(f"Content: {chunk}")