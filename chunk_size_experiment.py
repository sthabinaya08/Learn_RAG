
from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """
Elixir is a functional programming language built on the Erlang VM.
It is designed for concurrent and fault-tolerant applications.
Elixir uses lightweight processes and the Actor model for concurrency.

Phoenix is a web framework written in Elixir.
It is used to build scalable web applications and APIs.
Phoenix provides features such as routing, controllers, channels,
and real-time communication.

PostgreSQL is a relational database management system.
It stores information in tables consisting of rows and columns.
PostgreSQL supports SQL queries, indexes, and transactions
to maintain data consistency and improve query performance.
"""

configurations = [
    {"chunk_size": 100, "chunk_overlap": 20},
    {"chunk_size": 200, "chunk_overlap": 40},
    {"chunk_size": 300, "chunk_overlap": 60}
]

for config in configurations:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config["chunk_size"],
        chunk_overlap=config["chunk_overlap"]
    )

    chunks = splitter.split_text(text)

    print("\n================================")
    print("Chunk size:", config["chunk_size"])
    print("Chunk overlap:", config["chunk_overlap"])
    print("Total chunks:", len(chunks))
    print("================================")

    for i, chunk in enumerate(chunks):

        print(f"\nChunk {i + 1}:")
        print(chunk)
        print("Characters:", len(chunk))
