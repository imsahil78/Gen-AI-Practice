from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage
from langchain.tools import tool
import os

load_dotenv()

#create a tool
@tool
def Get_Txt_Count(txt : str) -> int :
  """It returns the length of the text"""

  return len(txt)

@tool
def Add_number(num1 : int, num2 : int) -> int :
  """It add the two number"""

  return num1 + num2


#make dict where you can store multiple tool
tools = {
  'Get_Txt_Count' : Get_Txt_Count,
  'Add_number' : Add_number
}


#model
model = init_chat_model(model="gemini-3.5-flash-lite",
                        model_provider="google_genai",
                        api_key = os.getenv("GOOGLE_API_KEY"))


#bind tools with agent
model_with_tool = model.bind_tools([Get_Txt_Count, Add_number])

#create history
history = []

#user prompt
prompt = input("Enter the txt: ")

#store prompt in history
query = HumanMessage(content = prompt)
history.append(query)

#1st call to llm prompt calling = contain multiple list contain dict which has "name", "arg"
result = model_with_tool.invoke(history)
history.append(result)

if result.tool_calls :

  #get tool name
  for tool_call in result.tool_calls :
    tool_name = tool_call['name'] #return a string as result 'Get_Txt_Count'

    #call to function, tool_name.invoke is WRONG because invoke dont work with string so we we alredy created dic so tool[Get_Txt_Count'] = Get_Txt_Count.invoke a function
    tool_result = tools[tool_name].invoke(tool_call)

    # Store tool result
    history.append(tool_result)

  # Second LLM call
  result = model_with_tool.invoke(history)

print(result)
