from dotenv import load_dotenv
import os  #to load api key from environment

load_dotenv() #load env variable from .env file

from langchain.chat_models import  init_chat_model

model = init_chat_model(model="gemini-3.5-flash-lite",
                        model_provider="google_genai",
                        api_key = os.getenv("GOOGLE_API_KEY"),
                        max_tokens=200 )

response = model.invoke("Write a Poem?")

print(response.content[0]['text'])
