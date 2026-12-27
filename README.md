# Handbook chat with AI Connect and a Python MCP server

A chat that answers questions about a company handbook and names the section each answer comes from. The interface is [AI Connect](https://github.com/tensorpass/aiconnect), so answers run on the visitor's own AI account. The retrieval and the tools are Python. The server calls no model and holds no provider key.

![The chat page](screenshot.png)

The AI Connect examples I looked at use a Node.js MCP server. This project shows the same `<aiconnect-chat>` element in front of a FastAPI backend.

## How it works

1. The visitor asks a question in `<aiconnect-chat>`.
2. Their model calls `search_handbook` on the MCP server at `/api/mcp`.
3. The server ranks the handbook's sections with BM25 and returns the best ones, or an empty list when none covers the question.
4. The model answers from those sections and names them. The system prompt tells it to say so when the list is empty.

## Run it

You need Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app.main:app --port 8000
```

Open http://localhost:8000 and connect an AI account in the chat.

| Variable | Use |
| --- | --- |
| `TENSORPASS_SITE_KEY` | Optional. Your `tpk_...` key, which turns on the free answers for visitors with no account. |
| `ALLOWED_HOSTS` | The public host name when you deploy, such as `handbook.example.com`. Requests for other hosts are refused. |

## Tests and evaluation

```bash
pytest
python -m eval.run
```

| Question set | Hit@1 | Hit@3 | Out-of-scope questions with no result |
| --- | --- | --- | --- |
| `questions.json`, 24 questions, used for tuning | 1.00 | 1.00 | 3 of 4 |
| `heldout.json`, 12 questions, never tuned on | 0.88 | 0.88 | 4 of 4 |

These sets are small and measure retrieval only, not the model's answers.

## Known limits

- BM25 matches words, not meaning. "New fathers" does not find the parental leave section. Embeddings would help on a larger handbook.
- "What is the dress code?" wrongly returns a security section, because that section mentions source code.
- The handbook is invented, in English, and loaded when the server starts.

## AI assistance

Claude Opus 5.6: wrote the first version of the code, the tests and this README.
