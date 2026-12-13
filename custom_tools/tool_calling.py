from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain.tools import tool
import os

load_dotenv()

#create a tool
@tool
def get_txt_length(txt: str) -> int :
  """It returns no of character in a given text"""
  return len(txt)

#model
model = init_chat_model(model="gemini-3.5-flash-lite",
                        model_provider="google_genai",
                        api_key = os.getenv("GOOGLE_API_KEY"))

#tool bindining(send all of tools to the llm)
model_with_tool = model.bind_tools([get_txt_length])

#tool calling(decide which tool to use out of many)
result = model_with_tool.invoke("returns no of character in a given text: Hii how are you")

#now the llm send 2 respnse one normal without the tool and '2nd' with tool, it tell us that use this tool it just suggest the list so we check result.tool_calls is true means it llm return which tool we should use so extract the tool info tool name and tool args(what to pass)
if result.tool_calls :
  tool_call = result.tool_calls[0]

tool_name = tool_call['name']
tool_args = tool_call['args']

#use the tool and get the result
tool_result = get_txt_length.invoke(tool_args)

#tool is a function it just send result so for natural language again send it to llm
final_response = model_with_tool.invoke(f"the length of text is {tool_result}")

print(final_response.content)
