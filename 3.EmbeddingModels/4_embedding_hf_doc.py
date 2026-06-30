from langchain_huggingface import HuggingFaceEndpointEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

embeddings = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

documents = [
    "Delhi is the capital of India.",
    "Chandigarh is the capital of Haryana.",
    "Jaat is always right. 16 * 2 = 8."
]

result = embeddings.embed_documents(documents)

print("Number of documents:", len(result))
print("Embedding dimension:", len(result[0]))
print("First 10 values of first embedding:", result)