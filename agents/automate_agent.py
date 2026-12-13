from dotenv import load_dotenv
import os
import requests

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from tavily import TavilyClient
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call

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


#model
model = init_chat_model(model="gemini-3.5-flash-lite",
                        model_provider="google_genai",
                        api_key = os.getenv("GOOGLE_API_KEY"))

@wrap_tool_call
def human_approval(request, handler):
    """Ask for human approval before every tool call."""
    tool_name = request.tool_call["name"]
    confirm = input(f"Agent wants to call '{tool_name}'. Approve? (yes/no): ")

    if confirm.lower() != "yes":
        return ToolMessage(
            content="Tool call denied by user.",
            tool_call_id=request.tool_call["id"]
        )

    return handler(request)

#create agent
agent = create_agent(
    model,
    tools=[get_weather,get_news],
    system_prompt="you are a city intelligence agent which give information about city, give real-time news and weather update",
    middleware= [human_approval]
)

print("Welcome to City Agent")
print("Enter exit to quit")

while True:
    print("")
    user_prompt = input("You: ")

    if user_prompt.lower() == 'exit' :
        break

    result = agent.invoke({
        "messages": [
        {
            "role": "user",
            "content": user_prompt,
        }
    ]
})
  #access list 0, 1 and acess dict [""], eg = [{'abc' : '.......}] = name[0][''abc] == .....
    print(result['messages'][-1].text)
