from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import TokenTextSplitter

split = TokenTextSplitter(chunk_size=10, chunk_overlap=0)

data = TextLoader(str(Path(__file__).resolve().parent.parent / "doc_loader" / "notes.txt"))  #txt is conv into document page_content and metadata
doc = data.load()

#split document into chunks
chunks = split.split_documents(doc)

print(chunks[4].page_content)
