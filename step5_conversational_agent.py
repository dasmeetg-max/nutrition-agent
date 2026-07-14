"""
Step 5: Conversational refinement.

WHAT changes from Step 4:
    - The "ask Gemini, loop until it gives a final answer" logic gets
      pulled into its own function, `get_final_response()`. This is the
      ONLY structural change - the loop itself is byte-for-byte the
      same logic as Step 4's while-loop, just given a name so we can
      call it more than once.
    - After the first suggestion, we ask you for a follow-up. If you
      give one ("swap the chicken for tofu"), we append it to the SAME
      pile of notes (`contents`) and call get_final_response() again.
    - Because the pile still contains everything said so far - your
      ingredients, the first suggestion, the search results - Gemini
      can make sense of "the chicken" without us re-explaining anything.

WHAT stays exactly the same:
    - Every mechanic from Steps 3-4: the pile, handing it to Gemini,
      checking for function_calls, running searches via MCP, looping.
"""

import asyncio
import json
import os
import sys
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

load_dotenv()

MODEL = "gemini-3.5-flash"
PROFILE_PATH = "data/profile.json"


def convert_schema_types(schema: dict) -> dict:
    """Same as before - fixes MCP's lowercase JSON Schema types into
    Gemini's uppercase convention, recursively."""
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
    """Same as before - reshapes an MCP tool into Gemini's expected format."""
    return types.FunctionDeclaration(
        name=mcp_tool.name,
        description=mcp_tool.description,
        parameters=convert_schema_types(mcp_tool.inputSchema),
    )


def get_function_calls(response):
    """Same as before - empty means final answer, non-empty means
    Gemini wants tool(s) run first."""
    return [
        part.function_call
        for part in response.candidates[0].content.parts
        if part.function_call
    ]


def build_first_message(ingredients: str, profile: dict) -> str:
    """Same as Step 4 - your ingredients + profile become the first note."""
    return f"""I have these ingredients available: {ingredients}

My nutrition profile:
- Daily targets: {json.dumps(profile['daily_targets'])}
- Dietary preferences: {', '.join(profile['dietary_preferences']) or 'none'}
- Avoid: {', '.join(profile['avoid']) or 'none'}
- Goal: {profile['goal']}

Suggest one recipe using these ingredients that fits my profile. Explain
briefly why it fits."""


def build_system_instruction() -> str:
    """Same as Step 4 - the standing rule that applies to every turn,
    including refinement turns, not just the first one."""
    return """You are a nutrition planning assistant. You have access to
a web search tool for finding real recipes.

Favor speed: perform at most ONE search unless the first result is
clearly unusable. Do not search repeatedly trying to find a "perfect"
match - pick the best reasonable option and adapt it if needed.

Always respect the user's dietary preferences and stay reasonably close
to their nutrition targets. If the user asks you to refine or adjust a
previous suggestion, build on what was already discussed rather than
starting over from scratch.
"""


def generate_content_with_retry(gemini_client, contents, config, max_retries=3, delay_seconds=5):
    """
    WHY this function exists: Gemini's servers sometimes return a 503
    "high demand, try again" error - this is Google's infrastructure
    being temporarily overloaded, not a problem with our code, prompt,
    or data. Any agent talking to a real external API needs to handle
    this gracefully rather than crashing, since no API is 100%
    available. We retry a few times with a short pause before finally
    giving up and letting the error surface.
    """
    for attempt in range(1, max_retries + 1):
        try:
            return gemini_client.models.generate_content(
                model=MODEL, contents=contents, config=config,
            )
        except Exception as e:
            is_temporary = "503" in str(e) or "UNAVAILABLE" in str(e)
            if is_temporary and attempt < max_retries:
                print(f"--- Gemini is temporarily busy (attempt {attempt}/{max_retries}) - retrying in {delay_seconds}s ---\n")
                time.sleep(delay_seconds)
            else:
                raise


async def get_final_response(gemini_client, session, contents, config):
    """
    WHY this function exists: this is Step 4's while-loop, given a
    name, so we can call it once for the first suggestion AND again
    for every refinement - same logic, reused, not duplicated.

    It mutates `contents` in place (appending Gemini's turns and tool
    results as it goes) and returns Gemini's final response once no
    more tool calls are being requested.
    """
    response = generate_content_with_retry(gemini_client, contents, config)
    function_calls = get_function_calls(response)

    while function_calls:
        contents.append(response.candidates[0].content)

        response_parts = []
        for fc in function_calls:
            print(f"--- Searching: {dict(fc.args)} ---\n")
            result = await session.call_tool(fc.name, dict(fc.args))
            result_text = "\n".join(
                c.text for c in result.content if hasattr(c, "text")
            )
            response_parts.append(
                types.Part.from_function_response(
                    name=fc.name, response={"result": result_text},
                )
            )

        contents.append(types.Content(role="user", parts=response_parts))

        response = generate_content_with_retry(gemini_client, contents, config)
        function_calls = get_function_calls(response)

    return response


async def main():
    with open(PROFILE_PATH) as f:
        profile = json.load(f)

    ingredients = input("What ingredients do you have? ")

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
            gemini_tool = types.Tool(
                function_declarations=[
                    mcp_tool_to_gemini_format(t)
                    for t in mcp_tools.tools
                    if t.name == "tavily_search"
                ]
            )
            config = types.GenerateContentConfig(
                tools=[gemini_tool],
                system_instruction=build_system_instruction(),
            )

            # The pile - same idea as every step so far. This is the
            # ONE list that persists across the whole conversation,
            # including every refinement turn below.
            contents = [
                types.Content(
                    role="user",
                    parts=[types.Part(text=build_first_message(ingredients, profile))],
                )
            ]

            print("\n--- Asking the agent ---\n")
            response = await get_final_response(gemini_client, session, contents, config)
            print("--- Suggestion ---")
            print(response.text)

            # NEW: the refinement loop. Notice this does NOT rebuild
            # `contents` from scratch - it keeps appending to the same
            # pile that already has your ingredients, profile, the
            # search, and the first suggestion in it.
            while True:
                print()
                refinement = input(
                    "Anything to refine? (or press Enter to finish) "
                )
                if not refinement.strip():
                    break

                contents.append(
                    types.Content(role="user", parts=[types.Part(text=refinement)])
                )

                print("\n--- Refining ---\n")
                response = await get_final_response(gemini_client, session, contents, config)
                print("--- Updated suggestion ---")
                print(response.text)


if __name__ == "__main__":
    asyncio.run(main())