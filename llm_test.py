
import os
from openai import OpenAI

# Connect to Ollama Cloud
client = OpenAI(
    base_url="https://ollama.com/v1",
    api_key=os.environ["OLLAMA_API_KEY"].strip()
)

# Send a question to the language model
response = client.chat.completions.create(
    model="gemma4:31b",
    messages=[
        {
            "role": "user",
            "content": "Explain what PostgreSQL is in simple terms."
        }
    ]
)

# Display the generated answer
answer = response.choices[0].message.content

print("\nLLM Response:")
print(answer)
