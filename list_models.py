"""
One-off utility: list the models your API key actually has access to,
so we stop guessing model names.
"""

import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

for model in client.models.list():
    # generate_content is the capability we need - filter to models
    # that actually support it, so we're not looking at embeddings
    # models or other unrelated types.
    if "generateContent" in (model.supported_actions or []):
        print(model.name)