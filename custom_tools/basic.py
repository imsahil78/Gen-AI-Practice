from langchain.tools import tool


@tool
def Greeting(name : str) -> str :     #result type
  """Generate a greeting msg"""       #description
  return f"hello {name}, how are U !"

result = Greeting.invoke("Jack")  #it become a runnable

print(result)

print(Greeting.name)
print(Greeting.description)
print(Greeting.args)
