import tiktoken

encoding = tiktoken.get_encoding("cl100k_base")

texts = [
    "Hello",
    "Hello world",
    "I love programming",
    "I love programming with Python"
]

for text in texts:
    tokens = encoding.encode(text)

    print(f"\nText: {text}")
    print(f"Token IDs: {tokens}")
    print(f"Token count: {len(tokens)}")