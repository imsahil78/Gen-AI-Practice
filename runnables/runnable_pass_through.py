from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
import os

load_dotenv()

# make prompt template = one for code and 2nd for explanation
code_prompt = ChatPromptTemplate.from_messages(
  [('system', "You are a AI which generte just  the code"),
   ('human', "{topic}")]
)

explain_prompt = ChatPromptTemplate.from_messages(
  [('system', "You are a AI which explain the code in short "),
   ('human', "{code}")]
)

#model
model = init_chat_model(model="gemini-3.5-flash-lite",
                        model_provider="google_genai",
                        api_key = os.getenv("GOOGLE_API_KEY"))

#create a parser
parser = StrOutputParser()

#create a seq

#seq1 generate the code
seq1 = code_prompt | model | parser

#seq2 take the seq1 output(code) and store it in 'code' using the RunnablePassthrough and again pass output to expanation where we send output to explin prompt
seq2 = RunnableParallel({
  'code': RunnablePassthrough(),
  'explanation': explain_prompt | model | parser
})

#chain seq1 and seq2
chain = seq1 | seq2

result = chain.invoke({"topic": "Write code about adding 2 numbers in cpp"})
print(result['code'])
print("........the explanantion is.........")
print(result['explanation'])
