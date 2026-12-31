from langchain_ollama import ChatOllama

# Connect Python to our local Qwen model
llm = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0
)

# Send a question to the model
response = llm.invoke(
    "What is RAG? Explain in simple terms."
)

# Display the response
print(response.content)