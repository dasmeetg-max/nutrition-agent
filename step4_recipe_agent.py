"""
Step 4: Wire in the real v1 product logic.

WHAT changes from Step 3:
    - The first note in the pile is now built from YOUR ingredients +
      YOUR profile, instead of a throwaway test question.
    - We add a `system_instruction` - a standing instruction that
      applies to every turn, not just the first one - telling Gemini
      to favor a quick, single search pass (per your earlier decision)
      and to reason using your dietary preferences and targets.

WHAT stays exactly the same:
    - Every mechanic we walked through for Step 3: the pile (`contents`),
      handing it to Gemini, checking for function_calls, running the
      real search via MCP, appending results, looping until Gemini
      gives a final answer. None of that changes - only WHAT we put
      into the pile at the start changes.
"""

import asyncio
import json
import os
import sys
from dotenv import load_dotenv
from google import genai
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

load_dotenv()

MODEL = "gemini-3.5-flash"
PROFILE_PATH = "data/profile.json"


def convert_schema_types(schema: dict) -> dict:
    """Same as Step 3 - fixes MCP's lowercase JSON Schema types into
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
    """Same as Step 3 - reshapes an MCP tool into Gemini's expected format."""
    return types.FunctionDeclaration(
        name=mcp_tool.name,
        description=mcp_tool.description,
        parameters=convert_schema_types(mcp_tool.inputSchema),
    )


def get_function_calls(response):
    """Same as Step 3 - empty list means Gemini gave a final answer;
    non-empty means it wants tool(s) run first."""
    return [
        part.function_call
        for part in response.candidates[0].content.parts
        if part.function_call
    ]


def build_first_message(ingredients: str, profile: dict) -> str:
    """
    WHY this function is new: this is where YOUR actual product logic
    lives, as we discussed early on - your ingredients and profile get
    turned into the very first note in the pile.
    """
    return f"""I have these ingredients available: {ingredients}

My nutrition profile:
- Daily targets: {json.dumps(profile['daily_targets'])}
- Dietary preferences: {', '.join(profile['dietary_preferences']) or 'none'}
- Avoid: {', '.join(profile['avoid']) or 'none'}
- Goal: {profile['goal']}

Suggest one recipe using these ingredients that fits my profile. Explain
briefly why it fits."""


def build_system_instruction() -> str:
    """
    WHY this exists, separately from the first message: a system
    instruction applies to EVERY turn of the conversation, not just
    the first one - so "favor speed" stays true to Gemini's behavior
    even several loop iterations in, not just at the start.
    """
    return """You are a nutrition planning assistant. You have access to
a web search tool for finding real recipes.

Favor speed: perform at most ONE search unless the first result is
clearly unusable (e.g. it doesn't match the ingredients at all). Do not
search repeatedly trying to find a "perfect" match - pick the best
reasonable option from your first search and adapt it if needed.

Always respect the user's dietary preferences and stay reasonably close
to their nutrition targets."""


async def main():
    with open(PROFILE_PATH) as f:
        profile = json.load(f)

    # For now, ingredients are typed in when you run the script. Later
    # (Step 5) this becomes part of an ongoing conversation instead of
    # a single one-shot input.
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

            # NEW: system_instruction added here, alongside tools.
            config = types.GenerateContentConfig(
                tools=[gemini_tool],
                system_instruction=build_system_instruction(),
            )

            # The pile now starts with YOUR real ingredients + profile,
            # built by build_first_message() above - this is the only
            # conceptual change from Step 3's throwaway question.
            contents = [
                types.Content(
                    role="user",
                    parts=[types.Part(text=build_first_message(ingredients, profile))],
                )
            ]

            print("\n--- Asking the agent ---\n")

            response = gemini_client.models.generate_content(
                model=MODEL, contents=contents, config=config,
            )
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
                            name=fc.name,
                            response={"result": result_text},
                        )
                    )

                contents.append(types.Content(role="user", parts=response_parts))

                response = gemini_client.models.generate_content(
                    model=MODEL, contents=contents, config=config,
                )
                function_calls = get_function_calls(response)

            print("--- Suggestion ---")
            print(response.text)


if __name__ == "__main__":
    asyncio.run(main())