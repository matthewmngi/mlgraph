from langgraph.prebuilt import ToolNode
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain.mcp import MCPAdapter
from langchain_core.messages import SystemMessage
from langchain_nvidia import ChatNVIDIA
from langsmith import uuid7
from typing import Annotated, List, NotRequired, TypedDict
from dotenv import load_dotenv
from functools import partial
import asyncio
from subagents.observability import (
    log_model_before,
    log_model_response,
    log_tool_call,
)

load_dotenv()

MAX_GRAPH_STEPS = 12
MAX_RESEARCH_ROUNDS = 2
model_config = {"configurable": {"thread_id": str(uuid7())}}

async def fetch_tools():
    tools = []
    
    async with MCPAdapter("https://lacuna.tiptreesystems.com/api/mcp") as adapter:
        tools.append(await adapter.list_tools())
        
    return tools

async def main():
    mcp_tools = await fetch_tools()
    mcp_tools = mcp_tools[0]
    
    tools = mcp_tools
    tool_node = ToolNode(
        tools,
        awrap_tool_call=partial(log_tool_call, role="RESEARCHER"),
    )
    
    model = ChatNVIDIA(
        model="nvidia/nemotron-3-ultra-550b-a55b",
        temperature=0,
    )
    model_with_tools = model.bind_tools(tools)
    
    class State(TypedDict):
        messages: Annotated[List[AnyMessage], add_messages]
        research_rounds: NotRequired[int]
        
    async def researcher(state: State):
        research_rounds = state.get("research_rounds", 0)
        tools_enabled = research_rounds < MAX_RESEARCH_ROUNDS
        system_prompt = (
            "You are a helpful assistant that can search the web. Usually one "
            "search is enough; use at most one follow-up research-tool round "
            "when it is needed to clarify a key point. Do not try to learn "
            "everything or repeat searches. After the research, give a concise "
            "answer with the useful findings and source links when available; "
            "state any important uncertainty instead of continuing to search. "
            "Before each search, include a brief status sentence describing "
            "what information you are checking; do not provide hidden "
            "chain-of-thought."
        )
        if not tools_enabled:
            system_prompt += (
                " Research is complete. Use only the findings already gathered "
                "to answer now; do not request more research."
            )
        all_messages = [SystemMessage(content=system_prompt), *state["messages"]]
        log_model_before("RESEARCHER", len(state["messages"]))
        print(
            f"[RESEARCHER RESEARCH ROUND] "
            f"round={research_rounds}/{MAX_RESEARCH_ROUNDS} "
            f"tools_enabled={tools_enabled}",
            flush=True,
        )
        if tools_enabled:
            response = await model_with_tools.ainvoke(
                all_messages,
                config=model_config,
            )
        else:
            response = await model.ainvoke(all_messages, config=model_config)
        log_model_response("RESEARCHER", response)
        updates = {"messages": [response]}
        if response.tool_calls:
            updates["research_rounds"] = research_rounds + 1
        return updates
    
    async def should_continue(state: State):
        messages = state["messages"]
        last_message = messages[-1]
        route = "continue" if last_message.tool_calls else "end"
        print(
            f"[RESEARCHER GRAPH ROUTE] next={route} "
            f"tool_call_count={len(last_message.tool_calls)}",
            flush=True,
        )
        return route
    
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
    researcher_config = {
        "configurable": {"thread_id": str(uuid7())},
        "recursion_limit": MAX_GRAPH_STEPS,
    }

    return agent, researcher_config
    
researcher_agent, researcher_config = asyncio.run(main())
