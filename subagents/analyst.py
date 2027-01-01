from dotenv import load_dotenv
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_nvidia import ChatNVIDIA
from langsmith import uuid7
from typing import TypedDict, Annotated, List
from functools import partial
import asyncio

from subagents.builder import read_experiment
from subagents.observability import (
    log_model_before,
    log_model_response,
    log_tool_call,
)

load_dotenv()

config = {"configurable": {"thread_id": uuid7()}}

@tool
async def read_experiment_source(experiment_id: str) -> str:
    """Read the current source for the experiment under analysis."""
    return await read_experiment.ainvoke({"experiment_id": experiment_id})

async def fetch_tools():
    return [read_experiment_source]

async def main():
    tools = await fetch_tools()
    tool_node = ToolNode(
        tools,
        awrap_tool_call=partial(log_tool_call, role="ANALYST"),
    )

    model = ChatNVIDIA(
        model="nvidia/nemotron-3-ultra-550b-a55b",
        temperature=0,
    )
    model_with_tools = model.bind_tools(tools)

    class State(TypedDict):
        messages: Annotated[List[AnyMessage], add_messages]

    async def analyst(state: State):
        system_prompt = (
            "You are an ML experiment analyst. Evaluate what happened using "
            "the supplied research goal, builder report, and current experiment "
            "source. First call read_experiment_source for the experiment ID in "
            "the request. Separate observations from hypotheses. Read run "
            "status, parameters, and per-epoch metrics from the builder report; "
            "compare train and validation trends, and compare against a baseline "
            "only if one is supplied. Do not claim the goal was achieved unless "
            "the report includes evidence and a success criterion. If the run "
            "failed or has no metrics, say there is no interpretable result and "
            "identify the next diagnostic step. Recommend the smallest concrete "
            "next change supported by the evidence and tied to the research "
            "goal, explain why, and state what metric or comparison would test "
            "it. Do not edit files or claim a proposed change has been tested. "
            "Before calling a tool, include a brief status sentence describing "
            "what you are checking; provide concise evidence-based explanations, "
            "not hidden chain-of-thought. "
            "Use concise headings: Outcome, Interpretation, Recommended next "
            "change, and Caveats."
        )
        all_messages = [SystemMessage(system_prompt)] + state["messages"]
        log_model_before("ANALYST", len(state["messages"]))
        response = await model_with_tools.ainvoke(all_messages, config=config)
        log_model_response("ANALYST", response)
        return {"messages": [response]}

    async def should_continue(state: State):
        messages = state["messages"]
        last_message = messages[-1]
        route = "continue" if last_message.tool_calls else "end"
        print(
            f"[ANALYST GRAPH ROUTE] next={route} "
            f"tool_call_count={len(last_message.tool_calls)}",
            flush=True,
        )
        return route

    builder = StateGraph(State)

    builder.add_node("analyst", analyst)
    builder.add_node("tool_node", tool_node)

    builder.add_edge(START, "analyst")
    builder.add_conditional_edges(
        "analyst",
        should_continue,
        {
            "continue": "tool_node",
            "end": END,
        },
    )

    builder.add_edge("tool_node", "analyst")

    checkpointer = MemorySaver()

    agent = builder.compile(name="agent", checkpointer=checkpointer)

    return agent, config

analyst_agent, analyst_config = asyncio.run(main())