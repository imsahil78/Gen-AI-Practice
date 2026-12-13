from dotenv import load_dotenv
import os
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

load_dotenv()

token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

llm = HuggingFaceEndpoint(
        repo_id = "Qwen/Qwen2.5-1.5B-Instruct",
        huggingfacehub_api_token=token,
        max_new_tokens=100

)

model = ChatHuggingFace(llm = llm)

response = model.invoke("Who are you?")

print(response.content)
