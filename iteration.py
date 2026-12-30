from typing_extensions import TypedDict
from typing import Annotated, List, Any, Callable
from langgraph.graph.message import AnyMessage, add_messages
# from langgraph.managed.is_last_step import RemainingSteps
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import MemorySaver
from langgraph._internal._runnable import RunnableCallable
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage #, AIMessage
from langchain_openrouter import ChatOpenRouter
from langchain.agents.middleware import AgentState, ModelRequest, ModelResponse, before_model, after_model, wrap_model_call
from langsmith import uuid7

from dotenv import load_dotenv

load_dotenv()

config = {"configurable": {"thread_id": uuid7()}}

@tool
def web_search(query: str) -> str:
    """Search the web by providing a query (this is a mock tool; it does nothing)."""
    response = interrupt({
        "action": "web_search",
        "query": query,
        "message": "Do you want to let the agent search this? You can approve, reject, or edit the query.",
    })
    
    if response["type"] == "approve":
        return f"This is a mock tool; nothing was returned. Query: {query}"
    
    elif response["type"] == "reject":
        return "Web search cancelled by user."
    
    elif response["type"] == "edit":
        query = response.get("query", query)
        
        return f"Query edited. However, this is a mock tool; nothing was returned. Query: {query}"

    return "Something went wrong."

@tool
def delete_file(query: str) -> str:
    """Delete a file based on a query."""
    response = interrupt({
        "action": "delete_file",
        "query": query,
        "message": "Do you want to let the agent delete the file? You can approve or reject the action.",
    })
    
    if response["type"] == "approve":
        return f"This is a mock tool; nothing was deleted. Query: {query}"
    
    elif response["type"] == "reject":
        return "File deletion was cancelled by user."

    return "Something went wrong."

tools = [web_search, delete_file]
tool_node = ToolNode(tools)

model = ChatOpenRouter(
    model="nvidia/nemotron-3-ultra-550b-a55b:free",
    temperature=0,
)
model_with_tools = model.bind_tools(tools)

class State(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]

def assistant(state: State):
    system_prompt = "You are a helpful assistant that can search the web."
    all_messages = [SystemMessage(system_prompt)] + state["messages"]
    
    response = model_with_tools.invoke(all_messages, config=config)
    
    return {"messages": [response]}
    
def should_continue(state: State):
    messages = state["messages"]
    last_message = messages[-1]
    
    if last_message.tool_calls:
        return "continue"
    
    else:
        return "end"
    

def _before_model_log(state: AgentState) -> dict[str, Any] | None:
    """Log before model execution."""
    message_count = len(state.get("messages", []))
    print(f"[BEFORE MODEL] Processing {message_count} messages")
    
    return None

def wrap_model_call(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse]
) -> ModelResponse:
    """Log the model request details and call the handler."""
    print(f"[MODEL REQUEST]\n- Model: {request.model if hasattr(request, "model") else "default"}\n- Tools available: {len(request.tools) if request.tools else 0}")
    
    return handler(request)

def _after_model_log(state: AgentState, runtime) -> dict[str, Any] | None:
    """Log after model execution."""
    last_message = state["messages"][-1]
    
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        print(f"[AFTER MODEL] Model requested {len(last_message.tool_calls)} tool call(s)")
    
    else:
        print(f"[AFTER MODEL] Model provided final response")
        
    return None


def _after_model_safety_check(state: AgentState) -> dict[str, Any] | None:
    """"Check for dangerous tool calls."""
    last_message = state["messages"][-1]
    
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        for tool_call in last_message.tool_calls:
            print(tool_call["name"])
            if "delete" in tool_call["name"].lower():
                print(f"[SAFETY] Dangerous operation detected.\nTool: {tool_call["name"]}\nArgs:{tool_call["args"]}")
    
    return None

    
builder = StateGraph(State)

before_model_log_node = RunnableCallable(_before_model_log, trace=False)
after_model_log_node = RunnableCallable(_after_model_log, trace=False)
after_model_safety_check_node = RunnableCallable(_after_model_safety_check, trace=False)

builder.add_node("assistant", assistant)
builder.add_node("Log.before_model_log", before_model_log_node, input_schema=AgentState)
builder.add_node("Log.after_model_log", after_model_log_node, input_schema=AgentState)
builder.add_node("Log.after_model_safety_check", after_model_safety_check_node, input_schema=AgentState)
builder.add_node("tool_node", tool_node)

builder.add_edge(START, "Log.before_model_log")
builder.add_edge("Log.before_model_log", "assistant")
builder.add_edge("assistant", "Log.after_model_log")
builder.add_edge("assistant", "Log.after_model_safety_check")

builder.add_conditional_edges(
    "Log.after_model_safety_check",
    should_continue,
    {
        "continue": "tool_node",
        "end": END,
    },
)

builder.add_edge("tool_node", "Log.before_model_log")
builder.add_edge("Log.before_model_log", "assistant")

checkpointer = MemorySaver()

agent = builder.compile(name="agent", checkpointer=checkpointer)

while True:
    question = input("> ")
    result = agent.invoke({"messages": HumanMessage(content=question)}, config=config)
    
    if "__interrupt__" in result:
        print("Agend paused for approval\n")
        
        interrupt_info = result["__interrupt__"][0]
        print(f"Interrupt details:\n  - Action: {interrupt_info.value["action"]}\n  - Query: {interrupt_info.value["query"]}\n  - Approval Message: {interrupt_info.value["message"]}")
        
        approved = input("y/n/e: ").strip().lower()
        
        if approved in ("y", "yes"):
            result = agent.invoke(Command(resume={"type": "approve"}), config=config)    
        elif approved in ("n", "no"):
            result = agent.invoke(Command(resume={"type": "reject"}), config=config)
        elif approved in ("e", "edit"):
            edited_query = input("New query: ")
            result = agent.invoke(Command(resume={"type": "edit", "query": edited_query}), config=config)    
    
    for message in result["messages"]:
        message.pretty_print()
        
    print("^")