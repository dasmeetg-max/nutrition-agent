# Step 2: Python <-> MCP connection

## Setup (run locally)

```bash
cd nutrition_agent
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

export TAVILY_API_KEY="your-tavily-key-here"     # Windows (PowerShell): $env:TAVILY_API_KEY="..."
```

## Run it

```bash
python step2_list_tools.py
```

## What success looks like

Output similar to:
```
Connected. Server exposes 2 tool(s):

- tavily-search
  A powerful web search tool...

- tavily-extract
  Extract content from a URL...
```

This is the exact same information the Inspector showed you in the browser -
just retrieved through code instead of clicks. If you see this, the
"client <-> MCP server" leg of the architecture is proven to work, and we
can move to Step 3: getting Claude into the loop.

## If something goes wrong

| Symptom | Likely cause |
|---|---|
| `KeyError: 'TAVILY_API_KEY'` | You forgot to `export` the key in this terminal session (it doesn't persist between terminal windows) |
| Hangs for a long time then fails | First-time `npx` download of tavily-mcp - check your internet connection |
| `ModuleNotFoundError: No module named 'mcp'` | `pip install -r requirements.txt` didn't run, or you're not in the venv - check your terminal prompt shows `(venv)` |