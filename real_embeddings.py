from sentence_transformers import SentenceTransformer

# Load the pretrained embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Our sentences
sentences = [
    "I love programming.",
    "I enjoy writing code.",
    "I like eating pizza."
]

# Convert sentences into embeddings
embeddings = model.encode(sentences)

# Display results
for sentence, embedding in zip(sentences, embeddings):
    print("\nSentence:", sentence)
    print("Vector:", embedding)
    print("Dimensions:", len(embedding))