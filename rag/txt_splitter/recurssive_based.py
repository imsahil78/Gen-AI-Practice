from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader

split = RecursiveCharacterTextSplitter(chunk_size=10, chunk_overlap=0)

data = TextLoader(str(Path(__file__).resolve().parent.parent / "doc_loader" / "notes.txt"))
doc = data.load()

chunks = split.split_documents(doc)

print(chunks[0].page_content)
