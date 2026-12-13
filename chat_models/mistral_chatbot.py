from dotenv import load_dotenv
import os

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, AIMessage, HumanMessage

model = init_chat_model(model="mistral-small-latest",
                        model_provider="mistralai",
                        api_key = os.getenv("MISTRAL_API_KEY"),
                        max_tokens = 200)
#storing message history
messages = [
  SystemMessage(content="You are a funny AI Agent. Your name is Kirmada. Never say that you don't have a name. Whenever someone asks your name, answer Kirmada.")
]

while True:
  print("-------Welcome enter 0 to exit----------")
  prompt = input("You: ")

  messages.append(HumanMessage(content=prompt))

  if prompt == '0' :
    break
  result = model.invoke(messages)

  messages.append(AIMessage(content=result.text))

  print("Bot:", result.text)
