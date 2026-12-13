from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

load_dotenv()

prompt = ChatPromptTemplate.from_template(
  "Explain {topic} in simple words"
)

model = init_chat_model(model="gemini-3.5-flash-lite",
                        model_provider="google_genai",
                        api_key = os.getenv("GOOGLE_API_KEY"))

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({'topic': "Machine Learning? "})

print(result)
