"""
Step 3 (Gemini version): Get Gemini into the loop, on a throwaway test
question.

This is the SAME loop as the Claude version - same concept, different
vendor's SDK and response shape. Compare against step3_claude_loop.py
to see exactly what changes (the SDK calls) versus what doesn't (the
MCP connection, the loop logic itself).

WHY a throwaway test question, not our real nutrition logic yet:
    Same reasoning as before - prove the plumbing first, in isolation.

WHY this is "the ReAct loop" made concrete, Gemini's way:
    - Gemini's response contains `parts`. If any part is a
      `function_call`, that's Gemini's version of Claude's
      stop_reason == "tool_use": a *Thought* -> *Action* step.
    - We execute that call for real (via MCP) - the *Observation* -
      and hand the result back.
    - Gemini looks at the observation and either requests another call,
      or returns a final text answer with no function_call parts. That
      exit condition is the "repeat until done" part of the loop.

NOTE ON MODEL NAME: confirmed via Google AI Studio's code-export feature
that this account's free tier currently serves "gemini-3.5-flash". If
Google rotates their free-tier model again later, re-check AI Studio's
model picker + "Get code" button the same way.
"""

import asyncio
import os
import sys
from dotenv import load_dotenv
from google import genai
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

load_dotenv()

MODEL = "gemini-3.5-flash"


def convert_schema_types(schema: dict) -> dict:
    """
    WHY this function exists: MCP describes tool parameters using
    standard JSON Schema, where types are lowercase strings ("object",
    "string", "array", ...). Gemini's FunctionDeclaration expects its
    own Schema format, where types are UPPERCASE constants ("OBJECT",
    "STRING", "ARRAY", ...). Same concept, different convention - this
    walks the schema recursively (since types can be nested inside
    "properties" and "items") and fixes every "type" field it finds.
    """
    if not isinstance(schema, dict):
        return schema

    converted = {}
    for key, value in schema.items():
        if key == "type" and isinstance(value, str):
            converted[key] = value.upper()
        elif key == "properties" and isinstance(value, dict):
            converted[key] = {k: convert_schema_types(v) for k, v in value.items()}
        elif key == "items" and isinstance(value, dict):
            converted[key] = convert_schema_types(value)
        else:
            converted[key] = value
    return converted


def mcp_tool_to_gemini_format(mcp_tool) -> types.FunctionDeclaration:
    """
    WHY this function exists: same reshaping job as the Claude version.
    Gemini describes a tool as name + description + parameters; MCP
    already gives us those same three things, just under the names
    `inputSchema` instead of `parameters` - and, as we just discovered,
    in a slightly different type-naming convention, which is why we
    run it through convert_schema_types() first.
    """
    return types.FunctionDeclaration(
        name=mcp_tool.name,
        description=mcp_tool.description,
        parameters=convert_schema_types(mcp_tool.inputSchema),
    )


def get_function_calls(response):
    """
    WHY this helper exists: Gemini doesn't have a single stop_reason
    field like Claude's SDK. Instead we look inside the response's
    parts - any part that IS a function_call is Gemini asking for a
    tool to be run before it can continue.
    """
    return [
        part.function_call
        for part in response.candidates[0].content.parts
        if part.function_call
    ]


async def main():
    if sys.platform == "win32":
        command = "cmd"
        args = ["/c", "npx", "-y", "tavily-mcp@latest"]
    else:
        command = "npx"
        args = ["-y", "tavily-mcp@latest"]

    server_params = StdioServerParameters(
        command=command,
        args=args,
        env={**os.environ, "TAVILY_API_KEY": os.environ["TAVILY_API_KEY"]},
    )

    gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            mcp_tools = await session.list_tools()

            # Same filtering choice as before - only expose the one
            # tool we actually need for this test.
            gemini_tool = types.Tool(
                function_declarations=[
                    mcp_tool_to_gemini_format(t)
                    for t in mcp_tools.tools
                    if t.name == "tavily_search"
                ]
            )
            config = types.GenerateContentConfig(tools=[gemini_tool])

            # `contents` is the running conversation - Gemini's
            # equivalent of the `messages` list from the Claude
            # version. Same idea: this list IS the state the model
            # reasons over, nothing is remembered anywhere else.
            contents = [
                types.Content(
                    role="user",
                    parts=[types.Part(text=(
                        "Search the web and tell me: what is one "
                        "high-protein vegetarian recipe people are "
                        "currently recommending?"
                    ))],
                )
            ]

            print("--- Asking Gemini, with tavily_search available ---\n")

            response = gemini_client.models.generate_content(
                model=MODEL, contents=contents, config=config,
            )

            function_calls = get_function_calls(response)
            print(f"Function calls requested: {[fc.name for fc in function_calls]}\n")

            # THE LOOP: keep going as long as Gemini is requesting a
            # tool call rather than giving a final answer.
            while function_calls:
                # Add Gemini's own turn (its "thought" + tool request)
                # to the conversation history before responding to it.
                contents.append(response.candidates[0].content)

                # Gemini can request multiple tool calls in one turn -
                # we respond to all of them before calling it again.
                response_parts = []
                for fc in function_calls:
                    print(f"--- Gemini is calling: {fc.name}({dict(fc.args)}) ---\n")

                    # The actual MCP call - identical mechanism to
                    # Step 2, just triggered by Gemini instead of us.
                    result = await session.call_tool(fc.name, dict(fc.args))
                    result_text = "\n".join(
                        c.text for c in result.content if hasattr(c, "text")
                    )

                    print(f"--- Result (first 400 chars) ---\n{result_text[:400]}...\n")

                    # Gemini's equivalent of Claude's tool_result block
                    # - links back to the function by name, carries the
                    # data as a "response" dict.
                    response_parts.append(
                        types.Part.from_function_response(
                            name=fc.name,
                            response={"result": result_text},
                        )
                    )

                # Tool results go back as a new "user" turn - from
                # Gemini's perspective, new information arriving.
                contents.append(types.Content(role="user", parts=response_parts))

                print("--- Sending result back to Gemini ---\n")
                response = gemini_client.models.generate_content(
                    model=MODEL, contents=contents, config=config,
                )
                function_calls = get_function_calls(response)
                print(f"Function calls requested: {[fc.name for fc in function_calls]}\n")

            # Loop exited: no more function calls, meaning Gemini
            # produced a final text answer instead of another request.
            print("--- Final answer ---")
            print(response.text)


if __name__ == "__main__":
    asyncio.run(main())