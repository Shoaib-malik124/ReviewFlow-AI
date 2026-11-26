# AI Review Agent — LangChain + LangGraph + HuggingFace

> An agentic AI pipeline that reads customer reviews, performs sentiment analysis, drafts
> appropriate responses, and automatically alerts the company via email when a negative
> review is detected — all powered by a **free** HuggingFace LLM.

---

## Table of Contents
1. [What This Project Does](#what-this-project-does)
2. [Architecture & Flow](#architecture--flow)
3. [Tech Stack](#tech-stack)
4. [Project Structure](#project-structure)
5. [Setup Guide](#setup-guide)
6. [Email Setup (Gmail)](#email-setup-gmail)
7. [How to Run](#how-to-run)
8. [How Each File Works](#how-each-file-works)
9. [Sample Output](#sample-output)
10. [Resume Talking Points](#resume-talking-points)

---

## What This Project Does

| Sentiment | Action |
|-----------|--------|
| Positive | Generates a warm personalised thank-you response |
| Negative | Extracts key complaints → drafts empathetic reply → **sends HTML alert email** to the company |

Every review is logged to `reviews_log.txt` for audit.

---

## Architecture & Flow

```
User Input (review text)
        │
        ▼
┌───────────────────────┐
│  analyze_sentiment    │  LLM classifies sentiment + confidence + summary
└──────────┬────────────┘
           │
    ┌──────▼──────┐
    │  positive?  │  ← LangGraph conditional edge (route_by_sentiment)
    └──┬───────┬──┘
    YES│       │NO
       │       │
┌──────▼───┐ ┌─▼────────────────────┐
│ handle_  │ │  handle_negative     │
│ positive │ │  ① Extract issues    │
│          │ │  ② Draft response    │
│ Generate │ │  ③ Send email alert  │
│ thank-you│ └──────────┬───────────┘
└────┬─────┘            │
     └────────┬──────────┘
         ┌────▼──────────────┐
         │ generate_final_   │  Format and print the full report
         │    output         │
         └─────────┬─────────┘
                   ▼
                  END
```

The graph is built with **LangGraph's `StateGraph`** — a stateful directed graph where
each node reads from a shared `ReviewState` TypedDict and returns an updated copy of it.

---

## Tech Stack

| Library | Role |
|---------|------|
| **LangGraph** | Agentic graph engine (state, nodes, conditional routing, edges) |
| **LangChain** | LLM abstraction, PromptTemplates, LCEL chains (`prompt | llm | parser`) |
| **langchain-huggingface** | Connector to HuggingFace Inference API |
| **HuggingFace** | Free hosted LLM (`Mistral-7B-Instruct` or `flan-t5-large`) |
| **smtplib** | Python's built-in library for sending Gmail alerts |
| **python-dotenv** | Loads secrets from `.env` without touching the codebase |

---

## Project Structure

```
ai_review_agent/
│
├── config.py          ← All configuration & env variable loading
├── tools.py           ← send_alert_email(), log_review() utilities
├── agent.py           ← LangGraph graph: state, nodes, edges, builder
├── main.py            ← CLI entry point with sample reviews
│
├── requirements.txt   ← pip dependencies
├── .env.example       ← Template — copy to .env and fill in secrets
├── .gitignore
└── README.md
```

---

## Setup Guide

### Prerequisites
- Python 3.9 or higher
- A free [HuggingFace account](https://huggingface.co/join)
- A Gmail account (for sending alert emails)

### Step 1 — Clone & install

```bash
git clone https://github.com/YOUR_USERNAME/ai-review-agent.git
cd ai-review-agent

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Step 2 — Create your `.env` file

```bash
cp .env.example .env
```

Then open `.env` and fill in your values (see sections below).

### Step 3 — Get a HuggingFace API Token

1. Log in to [huggingface.co](https://huggingface.co)
2. Go to **Settings → Access Tokens → New token**
3. Choose **Read** role, copy the token
4. Paste it as `HUGGINGFACE_API_TOKEN=hf_...` in your `.env`

> **Model tip:** If `Mistral-7B-Instruct-v0.2` requires gated access approval,
> change `HF_MODEL_ID=google/flan-t5-large` in `.env` — it is always free and needs
> no approval.

---

## Email Setup (Gmail)

You must use a **Gmail App Password** — not your normal login password.

1. Go to [myaccount.google.com](https://myaccount.google.com)
2. **Security → 2-Step Verification** — enable it if not already on
3. **Security → App passwords** (search for it)
4. Select app = "Mail", device = "Other" → click Generate
5. Copy the 16-character code (e.g. `abcd efgh ijkl mnop`)
6. Add to `.env`:
   ```
   EMAIL_SENDER=your_gmail@gmail.com
   EMAIL_APP_PASSWORD=abcd efgh ijkl mnop
   COMPANY_EMAIL=adabismail000@gmail.com
   ```

---

## How to Run

```bash
python main.py
```

You will see a menu:

```
[1]  Positive Review example
[2]  Negative Review example
[3]  Mixed / borderline review
[4]  Enter your own review
[Q]  Quit
```

Pick any option and the agent will run the full pipeline, printing a formatted report
and (for negative reviews) sending an alert email.

---

## How Each File Works

### `config.py`
Single source of truth for all configuration. Uses `python-dotenv` to load secrets from
`.env` so they are never hardcoded in source code.

### `tools.py`
Contains two utility functions:
- `send_alert_email()` — builds a rich HTML email and delivers it via Gmail SMTP.
  Returns `{"success": bool, "message": str}` so the node can record the status.
- `log_review()` — appends a timestamped record to `reviews_log.txt`.

### `agent.py` *(most important file)*
Defines the full LangGraph pipeline:

| Component | What it does |
|-----------|--------------|
| `ReviewState` | TypedDict that is the "memory" of the graph |
| `get_llm()` | Lazy-init singleton for the HuggingFace LLM |
| `analyze_sentiment_node` | Node 1 — LLM sentiment analysis with structured output parsing |
| `handle_positive_review_node` | Node 2A — thank-you response generation |
| `handle_negative_review_node` | Node 2B — issue extraction + response + email |
| `generate_final_output_node` | Node 3 — pretty-print final report |
| `route_by_sentiment` | Conditional edge function — returns "handle_positive" or "handle_negative" |
| `build_review_agent()` | Assembles and compiles the `StateGraph` |
| `run_review_agent()` | Public API — takes a string, returns final state |

**LangChain LCEL chains** are used inside each node:
```python
chain = prompt | llm | StrOutputParser()
result = chain.invoke({"review": text})
```

### `main.py`
Clean CLI wrapper. Provides sample reviews for quick demos and graceful error messages
if credentials are missing.

---