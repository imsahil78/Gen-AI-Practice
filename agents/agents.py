from dotenv import load_dotenv
import os
import requests

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from tavily import TavilyClient

load_dotenv()

#create a weather tool
@tool
def get_weather(city: str) -> str:
    """Get current weather of a city"""

    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        return "Error: OPENWEATHER_API_KEY is not set. Add it to your .env file."

    # HTTPS only, and the key is passed through `params` instead of being
    # written into the URL text, so it is never part of a string we build or print.
    try:
        response = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"q": f"{city},IN", "appid": api_key, "units": "metric"},
            timeout=10,
        )
    except requests.exceptions.RequestException as exc:
        # Report only the exception TYPE. The exception text contains the full
        # request URL (including the API key), so it must never be shown or logged.
        return f"Error: could not reach the weather service ({type(exc).__name__})."

    try:
        data = response.json()
    except ValueError:
        return "Error: the weather service returned an unreadable response."

    if str(data.get("cod")) != "200":
        return f"Error: {data.get('message', 'Could not fetch weather')}"

    temp = data["main"]["temp"]
    desc = data["weather"][0]["description"]

    return f"Weather in {city}: {desc}, {temp}°C"


tavily = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)

#create news tool
@tool
def get_news(topic: str) -> str:
    """Get latest news about a topic"""

    response = tavily.search(
        query=topic,
        topic="news",
        max_results=5
    )

    if not response["results"]:
        return "No news found"

    news = ""

    for result in response["results"]:
        title = result["title"]
        content = result["content"]
        url = result["url"]

        news += f"\nTitle: {title}\nContent: {content}\nURL: {url}\n"

    return news

#create dict
tools = {
    'get_weather': get_weather,
    'get_news': get_news
}



#model
model = init_chat_model(model="gemini-3.5-flash-lite",
                        model_provider="google_genai",
                        api_key = os.getenv("GOOGLE_API_KEY"))

#model bind
model_with_tool = model.bind_tools([get_weather, get_news ])

#agent loop

history = []

print("Welcome to City Intelligence System")
print("Enter exit to quit")

#take input from user
while True :
    user_input = input("You: ")
    if user_input.lower() == 'exit' :
        break

    history.append(HumanMessage(content=user_input))

    #send input to model
    while True :
        result = model_with_tool.invoke(history)
        history.append(result)

        #if tool req get tool name
        if result.tool_calls :

            for tool_call in result.tool_calls :
                tool_name = tool_call['name']

                #human in the loop = ask human should we use this tool

                confirm = input(f"confirm to use the {tool_name} write yes or no: ")
                if confirm.lower() == 'no' :
                    # tell the model the call was denied so the conversation stays valid
                    history.append(ToolMessage(
                        content="Tool call denied by user.",
                        tool_call_id = tool_call['id']
                    ))
                    continue

                #execute tool
                tool_result = tools[tool_name].invoke(tool_call)

                history.append(ToolMessage(
                    content=tool_result,
                    tool_call_id = tool_call['id']
                ))

            continue

        #if no tools used
        else :
            #access list 0, 1 and acess dict [""], eg = [{'abc' : '.......}] = name[0][''abc] == .....
            print(result.text)   #
            break
