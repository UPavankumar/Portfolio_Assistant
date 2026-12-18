# Portfolio Assistant

A Streamlit chat app that answers visitors' questions about Pavan Kumar's experience, skills and projects. Every answer comes from a single Markdown knowledge base, and nothing about the candidate is hardcoded in the app.

The same assistant runs on [pavan-kumar.is-a.dev](https://pavan-kumar.is-a.dev) as Alfred; this repo is the standalone build.

## What it does

- **One file is the source of truth.** Name, title, contact links and every fact are parsed from `resume_knowledge_base.md`. Edit the file and the app, the sidebar links and the starter questions all update; no code change, no deploy of logic.
- **Grounded answers.** The system prompt allows only the profile, tells the assistant to say when something isn't covered, and forbids inventing employers, dates, figures or skills.
- **Fit questions get evidence.** For "would he suit this role" the prompt requires specific experience, projects and metrics from the profile rather than a general claim.
- **Durations are computed, not memorised.** "How long has he been in his current role" is calculated against today's date.
- **Starter questions generated from the profile**, cached until the file changes, and failures are not cached so a transient error retries.
- **Token discipline.** Markdown is stripped before it reaches the prompt, history is capped at the last 6 messages, input at 500 characters and replies at 350 tokens. Failed replies stay visible but are kept out of later prompts.

## How it works

```
resume_knowledge_base.md
   ├─ parse `- **Key:** value` fields → name, title, links (URLs become sidebar links, email becomes mailto)
   ├─ strip markdown, collapse whitespace → compact profile text
   ├─ system prompt = rules + today's date + profile
   └─ cache keyed on file mtime, so editing the file invalidates it
```

Each turn sends the system prompt plus the last six messages to Groq and streams the reply. Models are tried in order (`llama-3.3-70b-versatile`, then `llama-3.1-8b-instant`), so a rate limit on the larger model degrades to the smaller one instead of an error page.

## Run it

```bash
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` (never commit it):

```toml
GROQ_API_KEY = "your-groq-api-key"
```

```bash
streamlit run bot.py
```

On Streamlit Community Cloud, add the same secret under **App settings → Secrets**. The repo also ships a devcontainer so it opens in Codespaces.

## Configuration

Everything except `GROQ_API_KEY` is optional, read from Streamlit secrets first and then environment variables.

| Setting | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | — | Groq API key (required) |
| `GROQ_MODELS` | `llama-3.3-70b-versatile,llama-3.1-8b-instant` | Models to try, in order |
| `ASSISTANT_NAME` | `Alfred` | Display name |
| `KNOWLEDGE_BASE_PATH` | `resume_knowledge_base.md` | Profile file, relative to `bot.py` |
| `TEMPERATURE` | `0.3` | Lower keeps answers factual |
| `MAX_TOKENS` | `350` | Reply length cap |
| `MAX_HISTORY_MESSAGES` | `6` | Recent messages sent as context |
| `MAX_INPUT_CHARS` | `500` | Visitor message cap |
| `SUGGESTION_COUNT` | `4` | Starter questions; `0` disables them |

## Knowledge base format

Plain Markdown. For automatic parsing, use a top-level `# Heading` and `- **Key:** value` fields. `Name` and `Title` are recognised, and any field whose value is a URL appears as a sidebar link. An email address anywhere in the file is linked automatically.

## Project structure

```
├── bot.py                    # the whole app: parsing, prompts, streaming, UI
├── resume_knowledge_base.md  # source of truth for every answer
├── requirements.txt
└── .devcontainer/            # Codespaces / Dev Container config
```

## Limits

- The assistant knows only what the knowledge base says. Anything else is handed back as "not covered, contact him directly".
- It runs on Groq's free tier; sustained traffic will hit rate limits.
- There is no retrieval layer: the whole compacted profile goes into every prompt, which is fine at this size and would not be at ten times the size.
