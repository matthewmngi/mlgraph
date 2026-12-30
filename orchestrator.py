from subagents.researcher import researcher_agent, researcher_config
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
# from langchain_openrouter import ChatOpenRouter
from langchain.messages import HumanMessage, SystemMessage
from langchain.tools import tool
from langchain_nvidia import ChatNVIDIA
from langsmith import uuid7
from typing import TypedDict, Annotated, List
import asyncio

async def main():
    @tool("researcher_tool", description="Use this tool to conduct research on ML topics and papers.")
    async def call_researcher(query: str):
        """This is a researcher subagent you can deploy when you need to research ML topics. It can find papers"""
        result = await researcher_agent.ainvoke({"messages": HumanMessage(content=query)})
        return result["messages"][-1].content
        
    tools = [call_researcher]
    tool_node = ToolNode(tools)
        
    orchestrator_config = {"configurable": {"thread_id": uuid7()}}
    
    model = ChatNVIDIA(
        model="nvidia/nemotron-3-ultra-550b-a55b",
        temperature=1,
    )

    model_with_tools = model.bind_tools(tools)
    
    class State(TypedDict):
        messages: Annotated[List[AnyMessage], add_messages]
        
    async def orchestrator(state: State):
        system_prompt = "You are an orchestrator of multiple subagents."
        all_messages = [SystemMessage(system_prompt)] + state["messages"]
        
        response = await model_with_tools.ainvoke(all_messages, config=orchestrator_config)
        
        return {"messages": [response]}
    
    def should_continue(state: State):
        messages = state["messages"]
        last_message = messages[-1]
        
        if last_message.tool_calls:
            return "continue"
        
        else:
            return "end"
    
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
    builder.add_edge("orchestrator", END)
    
    checkpointer = MemorySaver()
    
    mlgraph = builder.compile(name="mlgraph", checkpointer=checkpointer)
    
    while True:
        question = input("> ")
        result = await mlgraph.ainvoke({"messages": HumanMessage(content=question)}, config=orchestrator_config)
        
        for message in result["messages"]:
            message.pretty_print()
            
asyncio.run(main())
    