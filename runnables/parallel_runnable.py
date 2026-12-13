# prompt run parallel

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda
import os

load_dotenv()

#make 2 prompt template for short and long
short_prompt = ChatPromptTemplate.from_template("Explain {text} in short ")
long_prompt = ChatPromptTemplate.from_template("Explain {text} in detail ")

model = init_chat_model(model="gemini-3.5-flash-lite",
                        model_provider="google_genai",
                        api_key = os.getenv("GOOGLE_API_KEY"))

parser = StrOutputParser()


# conv the dict into parallel runnables

#***imp*** = when we do chain.revoke it send the dict to the short and long prompt but it expeact a txt so use lambda function, lambda = pure x(dict) maise short lo {'text' : What is...}, this we send normaly

chain = RunnableParallel({
  'short': RunnableLambda( lambda x: x['short']) | short_prompt | model | parser,
  'long' : RunnableLambda( lambda x: x['long']) | long_prompt | model | parser,
})

#if we have to send diff prompt to short and long but it send ***dict***now text
result = chain.invoke({'short': {'text': "Explain about machine learning?"},
                       'long': {'text': "Explain about Cloud Computing"}})

print(result["short"])
