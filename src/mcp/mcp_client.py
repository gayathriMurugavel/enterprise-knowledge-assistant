import asyncio
from pathlib import Path


async def _filesystem_fallback(root: str):
    base = Path(root)
    if not base.exists():
        return {"mode": "fallback", "files": [], "note": "MCP root does not exist"}

    files = []
    for p in base.rglob("*"):
        if p.is_file():
            files.append(str(p))
    return {"mode": "fallback", "files": files[:20], "note": "Using local fallback"}


async def _mcp_filesystem_snapshot(root: str):
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        server = StdioServerParameters(
            command="npx",
            args=["-y", "@modelcontextprotocol/server-filesystem", root],
        )

        async with stdio_client(server) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                tool_names = [t.name for t in tools.tools]

                listing = None
                if "list_directory" in tool_names:
                    listing = await session.call_tool("list_directory", {"path": "."})

                return {
                    "mode": "mcp",
                    "tools": tool_names,
                    "listing": str(listing),
                }
    except Exception as exc:
        fallback = await _filesystem_fallback(root)
        fallback["error"] = str(exc)
        return fallback


def get_filesystem_snapshot(root: str):
    return asyncio.run(_mcp_filesystem_snapshot(root))
