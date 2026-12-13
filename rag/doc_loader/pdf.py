#while loading the pdf, the pdf have conv into multple document each doc = page_content, metadata

from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

data = PyPDFLoader(str(Path(__file__).resolve().parent / "GRU.pdf"))

#15 page pdf conv into 15 doc each one have page_content and metadata
docs = data.load()

print(docs[14].page_content)
