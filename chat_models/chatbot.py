from dotenv import load_dotenv
import os

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, AIMessage, HumanMessage

model = init_chat_model(model="gemini-3.5-flash-lite",
                        model_provider="google_genai",
                        api_key = os.getenv("GOOGLE_API_KEY"))
#storing message history
messages = [
  SystemMessage(content="You are a funny AI Agent")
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
