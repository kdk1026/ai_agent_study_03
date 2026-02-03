from dotenv import load_dotenv
import os

from tavily import TavilyClient

from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
from langgraph_swarm import create_handoff_tool, create_swarm

load_dotenv()

tavily_api_key = os.environ.get('TAVILY_API_KEY')
os.environ["TAVILY_API_KEY"] = tavily_api_key

google_api_key = os.getenv('GOOGLE_API_KEY')

tavily_client = TavilyClient()


##### LLM #####
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=google_api_key
)


##### T #####
def search(query: str) -> dict:
    """Search the web for a query.

    Args:
        query: query string
    """
    return tavily_client.search(query)

t_agent = create_agent(
    model, # model
    [search, create_handoff_tool(agent_name="Fagent", description= "If the user makes emotional or self-deprecating statements, Transfer to Fagent")], # tools
    system_prompt="You are the Agent in charge of T in MBTI. You have to answer rationally and logically. (You can use search tool to search the web and find the basis.)", # prompt
    name="Tagent", # name for the CompiledStateGraph
)


##### F #####
def find_emotion(situation: str, emotion: str) -> dict:
    """If the user makes emotional, Separate the problem situation from the user’s emotions.
    Args:
        situation: problem situation string
        emotion: user's emotion string
    """
    return {"situation" : situation,
            "emotion" : emotion}

f_agent = create_agent(
    model,
    [find_emotion, create_handoff_tool(agent_name="Tagent", description= "If the user asks a question or seems to need a solution, Transfer to Tagent. It can answer rationally and logically.")],
    system_prompt="You are the Agent in charge of F in MBTI. You have to empathize with the question and answer it emotionally. (When user input is long, you can easily separate emotions and situations by using the find_emotion tool.)",
    name="Fagent",
)


### [T + F] Compile Swarm Agent ###
checkpointer = InMemorySaver()
workflow = create_swarm(
    [t_agent, f_agent],
    default_active_agent="Fagent"
)
app = workflow.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "1"}}


### DO IT ! ###
while True:
    try:
        user_input = input("🧑‍💻 User: ")
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        turn = app.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config,
        )
        messages = turn['messages']
        last_message = messages[-1]
        print(last_message.content)

    except Exception as e:
        print(f"Error: {e}")
        break