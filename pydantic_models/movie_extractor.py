from dotenv import load_dotenv
import os

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser

model = init_chat_model(model= "gemini-3.5-flash-lite",
                        model_provider="google_genai",
                        api_key = os.getenv("GOOGLE_API_KEY"))

# what the result should contain
class Movie(BaseModel) :
  title: str
  release_date: Optional[int] #if not present then also find and if avail should be in int
  director:  Optional[str]
  genre: List[str]
  cast: List[str]
  rating: Optional[float]
  summary: str

#check the ai result is correct or not
parser = PydanticOutputParser(pydantic_object=Movie)

prompt_temp = ChatPromptTemplate(
  [
    ("system",
     """
  Extract the information from the Paragraph
  {formated_instruction}
"""),
  ("human", "{paragraph}")

  ]
)

para = input("Enter the paragraph: ")

response = prompt_temp.invoke({
          "paragraph": para,
          "formated_instruction": parser.get_format_instructions()
})

# Get AI response
result = model.invoke(response)


# Parse and validate output
final_result = parser.parse(result.text)

print(final_result)
