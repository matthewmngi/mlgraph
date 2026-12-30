from langchain.mcp import MCPAdapter
import asyncio

async def fetch_mcp_tools(src:str):
    tools = []
    
    async with MCPAdapter(src) as adapter:
        tools.append(await adapter.list_tools())
        
    return tools