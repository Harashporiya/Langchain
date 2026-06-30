from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-2.0-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

embedding = embeddings.embed_query("What is the capital of India?")

print(len(embedding))
print(embedding[:10])