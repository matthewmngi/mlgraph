from langgraph.prebuilt import ToolNode
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
# from langchain_openrouter import ChatOpenRouter
from langchain.mcp import MCPAdapter
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_nvidia import ChatNVIDIA
from langsmith import uuid7
from typing import Annotated, List, TypedDict
from dotenv import load_dotenv
import asyncio

load_dotenv()

config = {"configurable": {"thread_id": uuid7()}}

async def fetch_tools():
    tools = []
    
    async with MCPAdapter("https://lacuna.tiptreesystems.com/api/mcp") as adapter:
        tools.append(await adapter.list_tools())
        
    return tools

async def main():
    mcp_tools = await fetch_tools()
    mcp_tools = mcp_tools[0]
    
    tools = mcp_tools
    tool_node = ToolNode(tools)
    
    model = ChatNVIDIA(
        model="nvidia/nemotron-3-ultra-550b-a55b",
        temperature=0,
    )
    model_with_tools = model.bind_tools(tools)
    
    class State(TypedDict):
        messages: Annotated[List[AnyMessage], add_messages]
        
    async def researcher(state: State):
        system_prompt = "You are a helpful assistant that can search the web."
        all_messages = [SystemMessage(system_prompt)] + state["messages"]
        
        response = model_with_tools.invoke(all_messages, config=config)
        
        return {"messages": [response]}
    
    async def should_continue(state: State):
        messages = state["messages"]
        last_message = messages[-1]
        
        if last_message.tool_calls:
            return "continue"
        
        else:
            return "end"
    
    builder = StateGraph(State)
    
    builder.add_node("researcher", researcher)
    builder.add_node("tool_node", tool_node)
    
    builder.add_edge(START, "researcher")
    builder.add_conditional_edges(
        "researcher",
        should_continue,
        {
            "continue": "tool_node",
            "end": END,
        },
    )    
    
    builder.add_edge("tool_node", "researcher")
    
    checkpointer = MemorySaver()
    
    agent = builder.compile(name="agent", checkpointer=checkpointer)
    
    return agent, config
    
researcher_agent, researcher_config = asyncio.run(main())
