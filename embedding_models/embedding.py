from dotenv import load_dotenv
import os

#load api
load_dotenv()

#import google embedding
from langchain_google_genai import GoogleGenerativeAIEmbeddings

#create embedding model
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview",
                                          google_api_key=os.getenv("GOOGLE_API_KEY"))

text = [
    "I love dogs."
    "I like puppies."
]

# convert text into numerical vector
vector = embeddings.embed_query("text")

# print output
print(vector)
