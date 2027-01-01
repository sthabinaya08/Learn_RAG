# Relevant chunks that exist in our knowledge base
total_relevant = 12

# Chunks retrieved by our RAG system
retrieved_chunks = 10

# How many retrieved chunks are actually relevant?
relevant_retrieved = 6

# 1. Precision
precision = relevant_retrieved / retrieved_chunks

# 2. Recall
recall = relevant_retrieved / total_relevant

# 3. F1 Score
f1_score = 2 * (precision * recall) / (precision + recall)

print("========== RETRIEVAL EVALUATION ==========")
print(f"Precision: {precision:.2%}")
print(f"Recall:    {recall:.2%}")
print(f"F1 Score:  {f1_score:.2%}")