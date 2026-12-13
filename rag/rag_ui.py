import streamlit as st
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
import os
import tempfile
import uuid
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()  # reads GOOGLE_API_KEY from the project's .env

def get_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            item["text"] if isinstance(item, dict) and "text" in item else str(item)
            for item in content
        )
    return str(content)

st.title("AI Document Assistant")

if not os.getenv("GOOGLE_API_KEY"):
    st.error(
        "GOOGLE_API_KEY is missing. Copy `.env.example` to `.env` "
        "in the project root, add your key, then restart the app."
    )
    st.stop()

uploaded_file = st.file_uploader("Upload file", type=["txt", "pdf"])

if uploaded_file is not None:
    file_key = f"{uploaded_file.name}-{uploaded_file.size}"

    # build the vector store only once per uploaded file (not on every chat message)
    if st.session_state.get("file_key") != file_key:
        # save the upload to a temporary file (never inside the project folder)
        suffix = Path(uploaded_file.name).suffix.lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getbuffer())
            tmp_path = tmp.name

        try:
            with st.spinner("Reading and indexing your document..."):
                #load the data
                if suffix == ".pdf":
                    data = PyPDFLoader(tmp_path)
                else:
                    data = TextLoader(tmp_path)
                doc = data.load()

                #spit the data into chunks
                text_splitter = RecursiveCharacterTextSplitter(chunk_size = 100, chunk_overlap = 0)
                chunks = text_splitter.split_documents(doc)

                #create embedding
                embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

                #create vector db = it take input as doc (own collection per file)
                vector_store = Chroma.from_documents(
                    documents=chunks,
                    embedding=embeddings,
                    collection_name=f"doc_{uuid.uuid4().hex[:16]}",
                )
        except Exception as exc:
            # Only the exception type is shown, never details that could leak secrets.
            st.error(
                f"Could not process the file ({type(exc).__name__}). "
                "Check your API key, quota and internet connection, then try again."
            )
            st.stop()
        finally:
            os.remove(tmp_path)

        #rectrive the doc
        st.session_state.retrive = vector_store.as_retriever(
             search_type="mmr",
             search_kwargs={"k":3}
        )
        st.session_state.file_key = file_key
        st.session_state.chat_history = []  # new file = fresh conversation

    retrive = st.session_state.retrive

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
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        if isinstance(msg, HumanMessage):
            st.chat_message("user").write(msg.content)
        elif isinstance(msg, AIMessage):
            st.chat_message("assistant").write(msg.content)

    question = st.chat_input("Enter the Question ")

    if question:
        st.chat_message("user").write(question)

        #create a context for the llm( retrive the info from the doc) join add all the txt together
        retrive_doc = retrive.invoke(question)
        context = "\n\n".join(
            d.page_content for d in retrive_doc
        )

        #create a prompt to send a llm
        formated_prompt = prompt.invoke({
                    "context": context,
                    "chat_history": st.session_state.chat_history,
                    "question": question
        })

        try:
            with st.spinner("Thinking..."):
                result = model.invoke(formated_prompt)
        except Exception as exc:
            st.error(
                f"Could not get a response ({type(exc).__name__}). "
                "Check your API key, quota and internet connection, then try again."
            )
            st.stop()
        answer = get_text(result.content)

        st.chat_message("assistant").write(answer)

        #store the history
        st.session_state.chat_history.append(HumanMessage(content=question))
        st.session_state.chat_history.append(AIMessage(content=answer))
