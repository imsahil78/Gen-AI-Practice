from dotenv import load_dotenv
import os

load_dotenv()

from langchain.chat_models import  init_chat_model
from langchain_core.prompts import ChatPromptTemplate

model = init_chat_model(model="gemini-3.5-flash-lite",
                        model_provider="google_genai",
                        api_key = os.getenv("GOOGLE_API_KEY"))

# import prompt temp so that we dont have to write same txt again and again
prompt_template = ChatPromptTemplate.from_messages([
    ("system", """
    Extract movie information from the paragraph.
    """),
    ("human", "{paragraph}")
])

# Take input from user
para = input("Enter a paragraph about a movie: ")

# Fill the prompt template
response = prompt_template.invoke({
    "paragraph": para
})

# Send prompt to Gemini
result = model.invoke(response)

print(result.text)
