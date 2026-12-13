from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()  # reads GOOGLE_API_KEY from the project's .env

BASE_DIR = Path(__file__).resolve().parent

#load the data
data = TextLoader(str(BASE_DIR / "doc_loader" / "notes.txt"))
doc = data.load()

#spit the data into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size = 100, chunk_overlap = 0)
chunks = text_splitter.split_documents(doc)

#create embedding
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

#create vector db = it take input as doc
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
)

#rectrive the doc
retrive = vector_store.as_retriever(
     search_type="mmr",
     search_kwargs={"k":3}
)

#create a llm model
model = init_chat_model(model= "models/gemini-3.5-flash-lite",
                        model_provider="google_genai",
                        api_key = os.getenv("GOOGLE_API_KEY"))

#create prompt template
prompt = ChatPromptTemplate(
  [
    ("system", "You are a AI which summarise the text given by the user: \n{context}"),
     MessagesPlaceholder(variable_name="chat_history"),
     ("human", "{question}")
  ]
)

#create history
chat_history = []

while True :

    #user send the input
    question = input("Enter the Question ")

    if question == '0' :
        break

    #create a context for the llm( retrive the info from the doc) join add all the txt together
    retrive_doc = retrive.invoke(question)
    context = "\n\n".join(
        d.page_content for d in retrive_doc
    )

    #create a prompt to send a llm
    formated_prompt = prompt.invoke({
                "context": context,
                "chat_history": chat_history,
                "question": question
    })

    result = model.invoke(formated_prompt)

    print(result.text)

    #store the history
    chat_history.append(HumanMessage(content=question))
    chat_history.append(AIMessage(content=result.text))
