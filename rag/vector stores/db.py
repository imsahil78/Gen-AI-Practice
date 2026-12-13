from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()  # reads GOOGLE_API_KEY from the project's .env

RAG_DIR = Path(__file__).resolve().parent.parent

data = TextLoader(str(RAG_DIR / "doc_loader" / "notes.txt"))
doc = data.load()

# embedding
embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

# vector db
db = Chroma.from_documents(
  documents=doc,
  embedding=embedding_model,
  persist_directory=str(RAG_DIR / "chroma-db")
)

# retrive data
results = db.similarity_search("Why is RAG useful?", k = 2)

for r in results :
  print(r.page_content)
  print(" ")
