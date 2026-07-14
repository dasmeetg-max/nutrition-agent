"""
Step 5: Conversational refinement, now with full debug logging.

WHAT'S NEW in this version:
    Every meaningful event - each new note added to the pile, each raw
    tool call and its full (untruncated) result, each response from
    Gemini including its finish_reason and token usage - gets printed.
    Nothing happening in the background is hidden anymore.

WHY log each NEW addition rather than re-printing the whole pile every
time: the pile only ever grows by appending. If we reprinted the
entire pile on every turn, refinement #3 would reprint everything from
refinement #1 and #2 too - noisy and repetitive. Logging just the new
addition, each time something is added, means you see the pile's
growth incrementally, without re-showing what you already saw.

Everything else - the pile itself, the loop, MCP, the refinement flow
- is unchanged from the previous version.
"""

import asyncio
import json
import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

load_dotenv()

MODEL = "gemini-3.5-flash"
PROFILE_PATH = "data/profile.json"


# ---------------------------------------------------------------------
# Logging helpers - all new in this version. None of these affect the
# agent's behavior at all; they only print information to your terminal.
# ---------------------------------------------------------------------

def log_section(title: str):
    """A clear visual divider so each event is easy to spot while
    scrolling through terminal output."""
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def log_content(content, label: str):
    """
    WHY this exists: prints exactly what's inside ONE note (a Content
    object) being added to the pile - whether it's plain text, a tool
    call request, or a tool result. This is the concrete, literal
    contents of `contents[i]` for whichever note we just added.
    """
    log_section(f"NEW NOTE ADDED TO THE PILE: {label} (role={content.role})")
    for part in content.parts:
        if part.text:
            print(f"TEXT:\n{part.text}")
        elif part.function_call:
            print(f"FUNCTION_CALL REQUESTED:")
            print(f"  name: {part.function_call.name}")
            print(f"  args: {dict(part.function_call.args)}")
        elif part.function_response:
            print(f"FUNCTION_RESPONSE (being sent back to Gemini):")
            print(f"  name: {part.function_response.name}")
            print(f"  response: {part.function_response.response}")


def log_response_metadata(response):
    """
    WHY this exists: this is genuinely "raw" data about the API call -
    why Gemini stopped generating (finish_reason) and how many tokens
    were used. Useful for understanding cost/behavior, not just the
    text content.
    """
    finish_reason = response.candidates[0].finish_reason
    usage = response.usage_metadata
    print(f"\n[raw response metadata] finish_reason={finish_reason}")
    if usage:
        print(
            f"[raw response metadata] tokens: "
            f"prompt={usage.prompt_token_count}, "
            f"response={usage.candidates_token_count}, "
            f"total={usage.total_token_count}"
        )


# ---------------------------------------------------------------------
# Same core logic as before (unchanged) - schema conversion, tool
# reshaping, checking for function calls, prompt building.
# ---------------------------------------------------------------------

def convert_schema_types(schema: dict) -> dict:
    """
    WHY this changed: MCP tool schemas are full JSON Schema, which
    supports many keywords Gemini's Schema format doesn't accept -
    "const" is the one that just broke (Tavily's remote server schema
    includes it on a "topic" field), but JSON Schema also has "default",
    "additionalProperties", "$schema", and others documented to cause
    the same "extra_forbidden" error. Rather than fixing these one at
    a time as each one breaks a different tool, this uses an ALLOWLIST:
    only fields we know Gemini accepts get copied over; anything else
    is silently dropped, recursively.
    """
    if not isinstance(schema, dict):
        return schema

    ALLOWED_KEYS = {
        "type", "format", "description", "nullable", "enum",
        "properties", "required", "items",
        "minItems", "maxItems", "minimum", "maximum",
        "minLength", "maxLength", "pattern",
    }

    converted = {}
    for key, value in schema.items():
        if key not in ALLOWED_KEYS:
            continue  # drop anything Gemini doesn't recognize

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
    return types.FunctionDeclaration(
        name=mcp_tool.name,
        description=mcp_tool.description,
        parameters=convert_schema_types(mcp_tool.inputSchema),
    )


def get_function_calls(response):
    return [
        part.function_call
        for part in response.candidates[0].content.parts
        if part.function_call
    ]


def build_first_message(ingredients: str, profile: dict) -> str:
    return f"""I have these ingredients available: {ingredients}

My nutrition profile:
- Daily targets: {json.dumps(profile['daily_targets'])}
- Dietary preferences: {', '.join(profile['dietary_preferences']) or 'none'}
- Avoid: {', '.join(profile['avoid']) or 'none'}
- Goal: {profile['goal']}

Suggest one recipe using these ingredients that fits my profile. Explain
briefly why it fits."""


def build_system_instruction() -> str:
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
    """Same as before - retries on transient 503 'server busy' errors."""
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
    Same loop as before, now with logging at every meaningful point:
    - after receiving a response from Gemini, before we've decided
      what to do with it (raw metadata)
    - every new note added to the pile (Gemini's tool request, the
      tool's full raw result)
    """
    log_section("CALLING GEMINI")
    response = generate_content_with_retry(gemini_client, contents, config)
    log_response_metadata(response)
    function_calls = get_function_calls(response)

    while function_calls:
        # Gemini's own turn (its tool request) becomes a new note.
        contents.append(response.candidates[0].content)
        log_content(response.candidates[0].content, "Gemini's tool request")

        response_parts = []
        for fc in function_calls:
            log_section(f"CALLING TOOL: {fc.name}")
            print(f"args: {dict(fc.args)}")

            result = await session.call_tool(fc.name, dict(fc.args))
            result_text = "\n".join(
                c.text for c in result.content if hasattr(c, "text")
            )

            log_section(f"RAW TOOL RESULT: {fc.name}")
            print(result_text)  # FULL result, no truncation

            response_parts.append(
                types.Part.from_function_response(
                    name=fc.name, response={"result": result_text},
                )
            )

        tool_result_content = types.Content(role="user", parts=response_parts)
        contents.append(tool_result_content)
        log_content(tool_result_content, "tool result sent back to Gemini")

        log_section("CALLING GEMINI (with tool result)")
        response = generate_content_with_retry(gemini_client, contents, config)
        log_response_metadata(response)
        function_calls = get_function_calls(response)

    return response


async def main():
    with open(PROFILE_PATH) as f:
        profile = json.load(f)

    ingredients = input("What ingredients do you have? ")

    # WHY this changed: no more local subprocess at all - the API key
    # goes in the URL's query string instead of an env var handed to a
    # process. This is what eliminates every Windows npx/.cmd/PATH
    # issue we debugged earlier - there's no subprocess left to launch.
    tavily_url = f"https://mcp.tavily.com/mcp/?tavilyApiKey={os.environ['TAVILY_API_KEY']}"

    gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    async with streamablehttp_client(tavily_url) as (read_stream, write_stream, _):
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

            first_note = types.Content(
                role="user",
                parts=[types.Part(text=build_first_message(ingredients, profile))],
            )
            contents = [first_note]
            log_content(first_note, "your ingredients + profile")

            response = await get_final_response(gemini_client, session, contents, config)
            log_section("FINAL SUGGESTION")
            print(response.text)

            while True:
                print()
                refinement = input(
                    "Anything to refine? (or press Enter to finish) "
                )
                if not refinement.strip():
                    break

                refinement_note = types.Content(
                    role="user", parts=[types.Part(text=refinement)]
                )
                contents.append(refinement_note)
                log_content(refinement_note, "your refinement request")

                response = await get_final_response(gemini_client, session, contents, config)
                log_section("UPDATED SUGGESTION")
                print(response.text)


if __name__ == "__main__":
    asyncio.run(main())