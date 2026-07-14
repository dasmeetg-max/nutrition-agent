"""
v1.2, Step 1: Planning only.

WHAT this tests, in isolation: given the goal (ingredients + profile)
and a FIXED vocabulary of step types, can the LLM propose a sensible,
ordered plan? Nothing gets executed yet - we just want to see the raw
plan it produces and sanity-check it.

WHY no MCP/Tavily connection at all in this file: planning doesn't
need search - it's purely "given the goal and the vocabulary, what
order of steps makes sense?" Keeping this dependency-free means any
issue here is unambiguously about planning, not tangled up with a live
search connection.
"""

import json
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODEL = "gemini-3.1-flash-lite"
PROFILE_PATH = "data/profile.json"

# The fixed vocabulary - Python only knows how to execute steps of
# these five types. The LLM chooses which ones, how many, and in what
# order, but cannot invent new step types (enforced by the schema's
# `enum` below).
STEP_VOCABULARY = {
    "search_candidates": "Search the web for real recipe candidates fitting the ingredients and profile.",
    "present_options": "Present up to 3 structured recipe options with macros to the user.",
    "await_user_choice": "Wait for the user to pick one of the presented options.",
    "extract_recipe": "Fetch the full page content for the user's chosen recipe's URL.",
    "generate_final_recipe": "Produce the final recipe, grounded in the extracted page content.",
}


def build_propose_plan_declaration() -> types.FunctionDeclaration:
    return types.FunctionDeclaration(
        name="propose_plan",
        description=(
            "Propose a plan - an ordered sequence of steps - for going from "
            "the user's ingredients and profile to a final grounded recipe. "
            "Choose steps ONLY from the fixed vocabulary you were given. "
            "This is how you deliver your plan - do not describe it in prose."
        ),
        parameters={
            "type": "OBJECT",
            "properties": {
                "steps": {
                    "type": "ARRAY",
                    "description": "Ordered list of step types to execute.",
                    "items": {
                        "type": "STRING",
                        "enum": list(STEP_VOCABULARY.keys()),
                    },
                }
            },
            "required": ["steps"],
        },
    )


def build_system_instruction() -> str:
    vocabulary_text = "\n".join(
        f"- {name}: {desc}" for name, desc in STEP_VOCABULARY.items()
    )
    return f"""You are a planning module for a recipe agent. Your ONLY job
right now is to propose a plan - you will not execute anything yourself.

The fixed vocabulary of step types you may use, in the order they would
typically make sense:

{vocabulary_text}

Given the user's ingredients and profile, call propose_plan with an
ordered list of steps (chosen only from the vocabulary above) needed to
go from their ingredients to a final grounded recipe. Do not skip
steps that are clearly necessary, and do not include steps that aren't
in the vocabulary."""


def build_first_message(ingredients: str, profile: dict) -> str:
    return f"""I have these ingredients available: {ingredients}

My nutrition profile:
- Daily targets: {json.dumps(profile['daily_targets'])}
- Dietary preferences: {', '.join(profile['dietary_preferences']) or 'none'}
- Avoid: {', '.join(profile['avoid']) or 'none'}
- Goal: {profile['goal']}

Propose a plan for how you'll get me to a final grounded recipe."""


def main():
    with open(PROFILE_PATH) as f:
        profile = json.load(f)

    ingredients = input("What ingredients do you have? ")

    gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    config = types.GenerateContentConfig(
        tools=[types.Tool(function_declarations=[build_propose_plan_declaration()])],
        system_instruction=build_system_instruction(),
    )

    contents = [
        types.Content(
            role="user",
            parts=[types.Part(text=build_first_message(ingredients, profile))],
        )
    ]

    response = gemini_client.models.generate_content(
        model=MODEL, contents=contents, config=config,
    )

    function_calls = [
        part.function_call
        for part in response.candidates[0].content.parts
        if part.function_call
    ]

    if not function_calls:
        print("\n--- No plan proposed - Gemini replied with plain text instead ---")
        print(response.text)
        return

    plan_call = next((fc for fc in function_calls if fc.name == "propose_plan"), None)
    if not plan_call:
        print(f"\n--- Unexpected function call: {function_calls[0].name} ---")
        return

    steps = list(plan_call.args["steps"])

    # This IS the state object from the architecture doc, just at its
    # very first moment - only `plan` is populated so far.
    state = {
        "plan": [{"step_type": s, "status": "pending"} for s in steps],
        "current_step_index": 0,
        "findings": {},
        "chosen_option": None,
    }

    print("\n--- Proposed plan ---")
    for i, step in enumerate(state["plan"]):
        print(f"  {i}: {step['step_type']} ({step['status']})")

    print("\n--- Full state object ---")
    print(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()