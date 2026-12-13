from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

load_dotenv()

#prompt
prompt = ChatPromptTemplate.from_template("""
  you are a assistant which summarize the news in simple bullet points
  {news}

""")


#search tool
search_model = TavilySearchResults(
    max_results=5,
)

#model
model = init_chat_model(model="gemini-3.5-flash-lite",
                        model_provider="google_genai",
                        api_key = os.getenv("GOOGLE_API_KEY"))

#structured output
parser = StrOutputParser()

#chain
chain = prompt | model | parser

#send prompt
news = search_model.run("Explain the latest USA news?")

result = chain.invoke({'news': news})

print(result)
