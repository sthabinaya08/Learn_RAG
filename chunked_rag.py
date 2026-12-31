
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_ollama import ChatOllama

# 1. Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 2. Load the LLM
llm = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0
)

# 3. Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(
    name="rag_chunked_knowledge_base"
)

# 4. Get the user's question
question = input("\nAsk a question: ")

# 5. Convert the question into an embedding
question_embedding = model.encode(question).tolist()

# 6. Retrieve relevant chunks
results = collection.query(
    query_embeddings=[question_embedding],
    n_results=3,
    include=["documents", "metadatas", "distances"]
)

# 7. Filter retrieved chunks
MAX_DISTANCE = 0.50

relevant_chunks = []

print("\nRetrieved chunks:")

for i in range(len(results["documents"][0])):

    document = results["documents"][0][i]
    metadata = results["metadatas"][0][i]
    distance = results["distances"][0][i]

    print(f"\nResult {i + 1}")
    print("Document:", document)
    print("Source:", metadata["source"])
    print("Distance:", round(distance, 4))

    if distance <= MAX_DISTANCE:
        relevant_chunks.append(document)

# 8. Check whether relevant information was found
if not relevant_chunks:

    print("\nI don't know based on the provided information.")

else:

    # 9. Combine retrieved chunks into context
    context = "\n\n".join(relevant_chunks)

    # 10. Construct the prompt
    prompt = f"""
You are a question-answering assistant.

Answer the question using ONLY the information
provided in the context.

Rules:
1. Do not use your own knowledge.
2. Do not make assumptions or guesses.
3. Do not add information that is not supported
   by the context.
4. If the context does not contain enough information,
   say: "I don't know based on the provided information."

Context:
{context}

Question:
{question}

Answer:
"""

    # 11. Send the prompt to the LLM
    response = llm.invoke(prompt)

    # 12. Display the answer
    print("\nGenerated Answer:")
    print(response.content)
