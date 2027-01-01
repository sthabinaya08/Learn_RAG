
import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_ollama import ChatOllama


# 1. LOAD MODELS
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)
llm = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0
)

# 2. CONNECT TO CHROMADB
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(
    name="rag_chunked_knowledge_base"
)

# 3. GET USER QUESTION
question = input("\nAsk a question: ")

# 4. GENERATE MULTIPLE SEARCH QUERIES
multi_query_prompt = f"""
Generate 3 different search queries for the user's question.

Rules:
- Preserve the original meaning.
- Preserve technical names and terminology.
- Use different wording for each query.
- Do not answer the question.
- Return exactly 3 queries.
- Return one query per line without numbering or quotation marks.

Original question:
{question}
"""

multi_query_response = llm.invoke(multi_query_prompt)

generated_queries = [
    line.strip()
    for line in multi_query_response.content.splitlines()
    if line.strip()
]
# Keep at most 3 generated queries
generated_queries = generated_queries[:3]

print("\n========== MULTI-QUERY GENERATION ==========")
print("Original question:", question)

for index, query in enumerate(generated_queries, start=1):
    print(f"Query {index}: {query}")

# 5. SEARCH USING ALL QUERIES
all_queries = [question] + generated_queries
all_results = []

for query in all_queries:
    query_embedding = model.encode(query)
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=5,
        include=["documents", "metadatas", "embeddings", "distances"]
    )
    all_results.append(results)

    print(f"\nSearching with: {query}")
    print("Retrieved chunks:")

    for i, document in enumerate(results["documents"][0]):
        print(
            f"Distance: {results['distances'][0][i]:.4f}"
        )
        print(f"Content: {document}")

# 6. MERGE ALL RETRIEVED RESULTS
merged_results = []

for results in all_results:
    for i, document in enumerate(results["documents"][0]):
        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]
        embedding = results["embeddings"][0][i]

        merged_results.append({
            "document": document,
            "metadata": metadata,
            "distance": distance,
            "embedding": embedding
        })

# 7. REMOVE DUPLICATE CHUNKS
unique_results = {}
for result in merged_results:
    key = (
        result["metadata"]["source"],
        result["metadata"]["chunk_number"]
    )
    if key not in unique_results:
        unique_results[key] = result
    elif result["distance"] < unique_results[key]["distance"]:
        unique_results[key] = result

unique_results = list(unique_results.values())

print("\n========== MERGED RESULTS ==========")
print("Total retrieved:", len(merged_results))
print("Unique chunks:", len(unique_results))

for result in unique_results:
    print("\nSource:", result["metadata"]["source"])
    print("Chunk:", result["metadata"]["chunk_number"])
    print("Distance:", round(result["distance"], 4))
    print("Content:", result["document"])

# 8. FILTER RESULTS USING DISTANCE
MAX_DISTANCE = 0.40
filtered_results = [
    result
    for result in unique_results
    if result["distance"] <= MAX_DISTANCE
]

print("\n========== DISTANCE FILTERING ==========")
print("Chunks before filtering:", len(unique_results))
print("Chunks after filtering:", len(filtered_results))

if not filtered_results:
    print("\nI don't know based on the provided information.")
    exit()

# 9. PREPARE DATA FOR MMR
documents = [
    result["document"]
    for result in filtered_results
]
metadatas = [
    result["metadata"]
    for result in filtered_results
]
embeddings = np.array([
    result["embedding"]
    for result in filtered_results
])

# Use the ORIGINAL question embedding for relevance
question_embedding = model.encode(question)

# 10. DEFINE COSINE SIMILARITY
def cosine_similarity(a, b):
    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

# 11. CALCULATE RELEVANCE
relevance_scores = [
    cosine_similarity(question_embedding, embedding)
    for embedding in embeddings
]

# 12. CONFIGURE MMR
LAMBDA = 0.7
K = 2
selected_indices = []

# 13. SELECT MOST RELEVANT CHUNK FIRST
first_index = int(np.argmax(relevance_scores))

selected_indices.append(first_index)

# 14. SELECT REMAINING CHUNKS USING MMR
while len(selected_indices) < min(K, len(documents)):

    best_score = float("-inf")
    best_index = None

    for i in range(len(documents)):

        if i in selected_indices:
            continue

        relevance = relevance_scores[i]

        redundancy = max(
            cosine_similarity(embeddings[i],embeddings[j])
            for j in selected_indices
        )
        mmr_score = ( LAMBDA * relevance - (1 - LAMBDA) * redundancy)
        if mmr_score > best_score:
            best_score = mmr_score
            best_index = i

    selected_indices.append(best_index)

# 15. DISPLAY FINAL RETRIEVAL RESULTS
print("\n========== ADVANCED RETRIEVAL RESULTS ==========")
for rank, index in enumerate(selected_indices, start=1):
    print(f"\nResult {rank}")
    print("Source:", metadatas[index]["source"])
    print("Chunk:", metadatas[index]["chunk_number"])
    print("Content:", documents[index])
    print("Relevance:", round(relevance_scores[index], 4))

# 16. CONSTRUCT CONTEXT
context_parts = []
for index in selected_indices:
    source = metadatas[index]["source"]
    content = documents[index]

    context_parts.append(
        f"""
Source: {source}
Content: {content}
"""
    )

context = "\n".join(context_parts)

print("\n========== CONSTRUCTED CONTEXT ==========")
print(context)

# 17. CREATE FINAL PROMPT

prompt = f"""
Answer the question using only the provided context.

Do not make assumptions or add unsupported information.

If the answer is not available, say:
"I don't know based on the provided information."

Context:
{context}

Question:
{question}

Answer:
"""

# 18. GENERATE ANSWER
response = llm.invoke(prompt)
print("\n========== GENERATED ANSWER ==========")
print(response.content)
