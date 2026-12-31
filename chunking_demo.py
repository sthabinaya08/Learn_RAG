from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """
PostgreSQL is a powerful relational database management system. It is widely used in web applications and enterprise systems. It stores information in tables consisting of rows and columns. Users can retrieve information using SQL queries. PostgreSQL also supports indexes to improve query performance. Transactions help maintain data consistency and reliability.
"""

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks = text_splitter.split_text(text)

print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i + 1}:")
    print(chunk)
    print("Characters:", len(chunk))