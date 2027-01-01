from subagents.researcher import researcher_agent, researcher_config
from subagents.builder import MAX_GRAPH_STEPS, builder_agent, builder_config
from subagents.analyst import analyst_agent, analyst_config
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
# from langchain_openrouter import ChatOpenRouter
from langchain.messages import HumanMessage, SystemMessage
from langchain.tools import tool
from langchain_nvidia import ChatNVIDIA
from langsmith import uuid7
from typing import TypedDict, Annotated, List
from functools import partial
import asyncio
import time
from dotenv import load_dotenv
from subagents.observability import (
    log_model_before,
    log_model_response,
    log_tool_call,
)

load_dotenv()

async def main():
    @tool("researcher_subagent", description="Use this tool to conduct research on ML topics and papers.")
    async def call_researcher(query: str):
        """This is a researcher subagent you can deploy when you need to research ML topics. It can find papers"""
        request_config = {
            **researcher_config,
            "configurable": {"thread_id": str(uuid7())},
        }
        try:
            result = await researcher_agent.ainvoke(
                {"messages": HumanMessage(content=query)},
                config=request_config,
            )
        except GraphRecursionError:
            max_steps = researcher_config["recursion_limit"]
            print(
                f"[ORCHESTRATOR RESEARCHER ERROR] recursion limit "
                f"({max_steps}) reached",
                flush=True,
            )
            return (
                f"Research stopped after {max_steps} graph steps to prevent "
                "repeated tool calls. The researcher could not complete a final "
                "response; narrow the question and retry."
            )
        return result["messages"][-1].content

    @tool("builder_subagent", description="Use this tool to inspect, edit, and run experiments; it returns run metrics.")
    async def call_builder(query: str):
        """Build or run the requested experiment and return its final report."""
        request_config = {
            **builder_config,
            "configurable": {"thread_id": str(uuid7())},
            "recursion_limit": MAX_GRAPH_STEPS,
        }
        try:
            result = await builder_agent.ainvoke(
                {
                    "messages": HumanMessage(content=query),
                    "tool_recovery_attempts": 0,
                },
                config=request_config,
            )
        except GraphRecursionError:
            print(
                f"[ORCHESTRATOR BUILDER ERROR] recursion limit "
                f"({MAX_GRAPH_STEPS}) reached",
                flush=True,
            )
            return (
                f"Builder stopped after {MAX_GRAPH_STEPS} graph steps to prevent "
                "repeated tool calls. Review the builder tool output before retrying."
            )
        return result["messages"][-1].content

    @tool("analyst_subagent", description="Analyze completed experiment metrics against the research goal and recommend a next change.")
    async def call_analyst(
        research_goal: str,
        experiment_id: str,
        builder_report: str,
    ):
        """Evaluate a completed builder run and recommend a goal-directed next step."""
        request_config = {
            **analyst_config,
            "configurable": {"thread_id": str(uuid7())},
        }
        result = await analyst_agent.ainvoke(
            {
                "messages": HumanMessage(
                    content=(
                        f"Research goal:\n{research_goal}\n\n"
                        f"Experiment ID: {experiment_id}\n\n"
                        f"Exact builder report:\n{builder_report}"
                    )
                )
            },
            config=request_config,
        )
        return result["messages"][-1].content
        
    tools = [call_researcher, call_builder, call_analyst]
    tool_node = ToolNode(
        tools,
        awrap_tool_call=partial(log_tool_call, role="ORCHESTRATOR"),
    )
        
    orchestrator_config = {"configurable": {"thread_id": uuid7()}}
    
    model = ChatNVIDIA(
        model="nvidia/nemotron-3-ultra-550b-a55b",
        temperature=1,
    )

    model_with_tools = model.bind_tools(tools)
    
    class State(TypedDict):
        messages: Annotated[List[AnyMessage], add_messages]
        
    async def orchestrator(state: State):
        system_prompt = (
            "You coordinate research, experiment building, and experiment analysis. "
            "Keep the user's research goal explicit. When asked to run or change an "
            "experiment, call the builder first. If and only if the builder report "
            "confirms a completed run and includes metrics, call the analyst with "
            "the exact builder report, the experiment ID, and the user's research "
            "goal. Do not ask the analyst to infer results after a failed or "
            "unreported run. Present the builder's observations and the analyst's "
            "recommendations separately. Analyst recommendations are proposals; "
            "do not make further experiment edits or runs unless the user asks. "
            "Before delegating, provide a brief user-visible status sentence "
            "about the next action; give concise explanations, not hidden "
            "chain-of-thought."
        )
        all_messages = [SystemMessage(system_prompt)] + state["messages"]
        log_model_before("ORCHESTRATOR", len(state["messages"]))
        started_at = time.perf_counter()
        try:
            response = await model_with_tools.ainvoke(
                all_messages, config=orchestrator_config
            )
        except Exception as exc:
            print(
                f"[ORCHESTRATOR MODEL ERROR] error={type(exc).__name__}: {exc} "
                f"duration={time.perf_counter() - started_at:.3f}s",
                flush=True,
            )
            raise
        log_model_response("ORCHESTRATOR", response)
        print(
            f"[ORCHESTRATOR MODEL AFTER] "
            f"duration={time.perf_counter() - started_at:.3f}s",
            flush=True,
        )
        return {"messages": [response]}
    
    def should_continue(state: State):
        messages = state["messages"]
        last_message = messages[-1]
        route = "continue" if last_message.tool_calls else "end"
        print(
            f"[ORCHESTRATOR GRAPH ROUTE] next={route} "
            f"tool_call_count={len(last_message.tool_calls)}",
            flush=True,
        )
        return route
    
    builder = StateGraph(State)
    
    builder.add_node("orchestrator", orchestrator)
    builder.add_node("tool_node", tool_node)
    
    builder.add_conditional_edges(
        "orchestrator",
        should_continue,
        {
            "continue": "tool_node",
            "end": END,
        },
    )
    
    builder.add_edge(START, "orchestrator")
    builder.add_edge("tool_node", "orchestrator")
    
    checkpointer = MemorySaver()
    
    mlgraph = builder.compile(name="mlgraph", checkpointer=checkpointer)
    
    while True:
        question = input("> ")
        result = await mlgraph.ainvoke({"messages": HumanMessage(content=question)}, config=orchestrator_config)
        
        for message in result["messages"]:
            message.pretty_print()
            
asyncio.run(main())