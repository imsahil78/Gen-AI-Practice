import streamlit as st
from dotenv import load_dotenv
import os
import requests

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage, AIMessage
from tavily import TavilyClient

load_dotenv()

st.set_page_config(
    page_title="City Intelligence System",
    page_icon="🏙️",
    layout="centered",
)

st.markdown(
    """
    <style>
        .stApp {
            background-color: #05010F;
            color: #EAF6FF;
        }
        [data-testid="stSidebar"] {
            background-color: #0A0420;
            color: #9BE7FF;
            border-right: 1px solid #3A2A8C;
        }
        h1 {
            color: #00F0FF;
            font-weight: 700;
            text-shadow: 0 0 12px rgba(0, 240, 255, 0.35);
        }
        h2, h3, label, .stCaption {
            color: #9BE7FF;
        }
        a {
            color: #B6FF3B;
        }
        .stButton > button {
            background-color: #FF2BD6;
            color: #EAF6FF;
            border: 1px solid #3A2A8C;
            border-radius: 8px;
            box-shadow: 0 0 12px rgba(0, 240, 255, 0.35);
            transition: all 0.2s ease;
        }
        .stButton > button:hover {
            background-color: #B517FF;
            color: #EAF6FF;
            border-color: #B6FF3B;
            box-shadow: 0 0 16px rgba(0, 240, 255, 0.35);
        }
        [data-testid="stChatMessage"] {
            background-color: #1E0A4A;
            border: 1px solid #3A2A8C;
            border-radius: 10px;
            padding: 6px 10px;
            color: #EAF6FF;
            box-shadow: 0 0 12px rgba(0, 240, 255, 0.35);
        }
        [data-testid="stBottom"] {
            background-color: #05010F;
        }
        [data-testid="stChatInput"] {
            background-color: #0F0A2A;
            border: 1px solid #3A2A8C;
            color: #EAF6FF;
            box-shadow: 0 0 10px rgba(0, 240, 255, 0.35);
        }
        [data-testid="stChatInput"]:focus-within {
            border-color: #B6FF3B;
            box-shadow: 0 0 14px rgba(0, 240, 255, 0.35);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

def get_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            item["text"] if isinstance(item, dict) and "text" in item else str(item)
            for item in content
        )
    return str(content)

# stop with a clear message if the required API keys are missing
missing = [k for k in ("GOOGLE_API_KEY", "TAVILY_API_KEY") if not os.getenv(k)]
if missing:
    st.error(
        "Missing " + ", ".join(missing) + ". Copy `.env.example` to `.env` "
        "in the project root, add your keys, then restart the app. "
        "(OPENWEATHER_API_KEY is also needed for the weather tool.)"
    )
    st.stop()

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

st.title("City Intelligence System")

#create history
if "history" not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.history:
    if isinstance(msg, HumanMessage):
        st.chat_message("user").write(msg.content)
    elif isinstance(msg, AIMessage):
        text = get_text(msg.content)
        if text:
            st.chat_message("assistant").write(text)

#take input from user
user_input = st.chat_input("You: ")

if user_input:
    st.chat_message("user").write(user_input)
    start = len(st.session_state.history)  # to roll back if something fails
    st.session_state.history.append(HumanMessage(content=user_input))

    try:
        #send input to model
        while True:
            result = model_with_tool.invoke(st.session_state.history)
            st.session_state.history.append(result)

            #if tool req get tool name
            if result.tool_calls:
                for tool_call in result.tool_calls:
                    tool_name = tool_call['name']

                    #execute tool
                    tool_result = tools[tool_name].invoke(tool_call)

                    st.session_state.history.append(ToolMessage(
                        content=tool_result,
                        tool_call_id = tool_call['id']
                    ))
                continue

            #if no tools used
            else:
                answer = get_text(result.content)
                st.chat_message("assistant").write(answer)
                break
    except Exception as exc:
        # undo this turn so the history never keeps an unanswered tool call;
        # only the exception type is shown, never details that could leak secrets
        del st.session_state.history[start:]
        st.error(
            f"Something went wrong ({type(exc).__name__}). "
            "Check your API keys and internet connection, then try again."
        )
