from pathlib import Path
from langchain_community.document_loaders import TextLoader

data = TextLoader(str(Path(__file__).resolve().parent / "notes.txt"))  #txt is conv into document page_content and metadata

doc = data.load()

print(doc[0].page_content)
