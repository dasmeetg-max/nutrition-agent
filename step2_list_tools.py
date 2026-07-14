"""
Step 2: Prove the Python <-> MCP server connection works, in isolation.

WHAT this does:
    Launches the Tavily MCP server as a subprocess, speaks the MCP
    protocol to it, and asks it "what tools do you have?"

WHY this step exists on its own, before touching Claude:
    If something breaks later, you want to know immediately whether the
    problem is "my connection to the MCP server" or "my connection to
    Claude" or "the loop between them." Proving this piece works alone
    means it's never the suspect later.

WHY it looks like this (the mechanics):
    - MCP servers speak over "stdio" (standard input/output) - the same
      channel a program uses to print text and read input. The MCP
      protocol just sends structured JSON messages over that channel
      instead of plain text.
    - `StdioServerParameters` describes HOW to launch the server process
      (same command you tested manually with the Inspector).
    - `stdio_client(...)` actually launches that subprocess and gives us
      two channels: one to read from it, one to write to it.
    - `ClientSession` wraps those two channels and speaks the MCP
      protocol on our behalf - we don't hand-craft JSON messages
      ourselves, the library does that.
    - Everything is `async` because we're waiting on an external
      process to respond - Python's asyncio is the standard way to
      write "wait for I/O" code cleanly.
"""

import asyncio
import os
import sys
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# WHY this line: reads a file named ".env" in the current folder and
# loads its key=value lines into os.environ automatically. This means
# you set TAVILY_API_KEY once, in a file, instead of retyping
# `$env:TAVILY_API_KEY=...` every time you open a new terminal.
load_dotenv()


async def main():
    # WHY this exists: on Windows, "npx" is a .cmd (batch) file, not a
    # true .exe. Windows' process-launching API (which Python's
    # subprocess/asyncio uses under the hood) cannot execute .bat/.cmd
    # files directly - only cmd.exe itself can. PowerShell hides this
    # from you by doing it automatically when you type "npx" at the
    # prompt; Python doesn't get that convenience, so we do it
    # ourselves by launching "cmd /c npx ..." instead of "npx" directly.
    if sys.platform == "win32":
        command = "cmd"
        args = ["/c", "npx", "-y", "tavily-mcp@latest"]
    else:
        command = "npx"
        args = ["-y", "tavily-mcp@latest"]

    server_params = StdioServerParameters(
        command=command,
        args=args,
        # WHY the {**os.environ, ...} pattern: passing `env` to a
        # subprocess REPLACES its entire environment - it does not add
        # to it. If we passed only TAVILY_API_KEY, the child process
        # would have no PATH variable, and so no way to find npx (or
        # anything else). So we copy our full current environment and
        # make sure the API key is present in it.
        env={**os.environ, "TAVILY_API_KEY": os.environ["TAVILY_API_KEY"]},
    )


    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            # The MCP protocol requires this handshake before anything
            # else - it's how client and server agree on protocol
            # version and capabilities.
            await session.initialize()

            # This is the programmatic version of clicking the "Tools"
            # tab in the Inspector.
            response = await session.list_tools()

            print(f"Connected. Server exposes {len(response.tools)} tool(s):\n")
            for tool in response.tools:
                print(f"- {tool.name}")
                print(f"  {tool.description}")
                print()


if __name__ == "__main__":
    asyncio.run(main())