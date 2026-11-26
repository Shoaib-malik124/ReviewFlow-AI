"""
agent.py — The heart of the project.
Defines the LangGraph agentic pipeline
"""

import logging
from typing import TypedDict, Optional

from langchain_huggingface import HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END

from config import (
    HUGGINGFACE_API_TOKEN,
    HF_MODEL_ID,
    MAX_NEW_TOKENS,
    TEMPERATURE,
    COMPANY_NAME,
    PRODUCT_NAME,
)
from tools import send_alert_email, log_review

logger = logging.getLogger(__name__)


#Shared State
class ReviewState(TypedDict):
    """
    The single source of truth that flows through the entire graph.
    Each node reads from it and returns an updated copy.
    """
    review_text:        str             # Raw customer review (input)
    sentiment:          str             # "positive" | "negative"
    confidence:         str             # "High" | "Medium" | "Low"
    summary:            str             # 1-2 sentence AI summary
    key_issues:         str             # Pipe-separated issues (negative only)
    suggested_response: str             # AI-drafted reply to the customer
    email_sent:         bool            # Whether the alert email was sent
    email_status:       str             # Email result message
    final_output:       str             # Pretty-printed report (output)


#LLM
_llm: Optional[HuggingFaceEndpoint] = None


def get_llm() -> HuggingFaceEndpoint:
    """
    Returns a cached HuggingFaceEndpoint instance.
    Lazy-initialised on first call so the import doesn't fail if the
    token is not yet set.
    """
    global _llm
    if _llm is None:
        logger.info(f"Initialising LLM → {HF_MODEL_ID}")
        _llm = HuggingFaceEndpoint(
            repo_id=HF_MODEL_ID,
            huggingfacehub_api_token=HUGGINGFACE_API_TOKEN,
            task="text2text-generation",   # prevents featherless-ai mis-routing
            temperature=TEMPERATURE,
            max_new_tokens=MAX_NEW_TOKENS,
        )
    return _llm


#Analyse Sentiment
def analyze_sentiment_node(state: ReviewState) -> ReviewState:
    """
    Uses the LLM to classify the review as positive or negative,
    assign a confidence level, and produce a short summary.

    Prompt engineering note:
      We use a strict output format (SENTIMENT: / CONFIDENCE: / SUMMARY:)
      so we can reliably parse the result with simple string matching —
      much safer than JSON parsing with instruction-tuned models.
    """
    logger.info("▶ Node 1  →  analyze_sentiment")
    llm = get_llm()

    prompt = PromptTemplate.from_template(
        """Classify the sentiment of this customer review.

Review: {review}

Answer in this exact format:
SENTIMENT: positive or negative
CONFIDENCE: High or Medium or Low
SUMMARY: one sentence about what the customer said"""
    )

    chain  = prompt | llm | StrOutputParser()
    result = chain.invoke({"review": state["review_text"]})

    # ── Parse the structured output ───────────────────────────
    sentiment  = "negative"   # safe default
    confidence = "Medium"
    summary    = "Summary not available."

    for line in result.strip().splitlines():
        line = line.strip()
        if line.upper().startswith("SENTIMENT:"):
            val = line.split(":", 1)[1].strip().lower()
            sentiment = "positive" if "positive" in val else "negative"
        elif line.upper().startswith("CONFIDENCE:"):
            val = line.split(":", 1)[1].strip()
            confidence = "High" if "high" in val.lower() else ("Low" if "low" in val.lower() else "Medium")
        elif line.upper().startswith("SUMMARY:"):
            summary = line.split(":", 1)[1].strip()

    logger.info(f"   Sentiment={sentiment}  Confidence={confidence}")
    return {**state, "sentiment": sentiment, "confidence": confidence, "summary": summary}


#Positive Review Handling
def handle_positive_review_node(state: ReviewState) -> ReviewState:
    """
    Generates a warm, personalised thank-you response.
    Logs the review to reviews_log.txt.
    No email is sent for positive reviews.
    """
    logger.info("▶ Node 2A →  handle_positive_review")
    llm = get_llm()

    prompt = PromptTemplate.from_template(
        """Write a thank-you reply to a customer who left a positive review about {product} by {company}.

Review: {review}
Summary: {summary}

Write a warm, professional 3-sentence thank-you response that acknowledges what they liked and invites them to return."""
    )

    chain    = prompt | llm | StrOutputParser()
    response = chain.invoke({
        "review":  state["review_text"],
        "summary": state["summary"],
        "company": COMPANY_NAME,
        "product": PRODUCT_NAME,
    }).strip()

    log_review(state["review_text"], "positive", response)

    return {
        **state,
        "suggested_response": response,
        "key_issues":         "N/A — positive review, no issues identified.",
        "email_sent":         False,
        "email_status":       "No alert email needed for positive reviews.",
    }


#Negative Review Handling
def handle_negative_review_node(state: ReviewState) -> ReviewState:
    """
    For negative reviews this node does three things:
      1. Extracts the key issues the customer complained about.
      2. Drafts an empathetic, professional response.
      3. Sends an HTML alert email to the company.
    """
    logger.info("▶ Node 2B →  handle_negative_review")
    llm = get_llm()

    # ── Step A: extract key issues ────────────────────────────
    issues_prompt = PromptTemplate.from_template(
        """List the top 2-3 complaints from this negative customer review, separated by |.

Review: {review}

Issues:"""
    )
    key_issues = (issues_prompt | llm | StrOutputParser()).invoke(
        {"review": state["review_text"]}
    ).strip()

    # ── Step B: draft customer response 
    response_prompt = PromptTemplate.from_template(
        """Write an empathetic customer support reply for {company} about {product}.

Customer complaint: {review}
Key issues: {issues}

Write a professional 4-sentence apology response that acknowledges their issues, explains action steps, and offers a resolution."""
    )
    suggested_response = (response_prompt | llm | StrOutputParser()).invoke({
        "review":  state["review_text"],
        "issues":  key_issues,
        "company": COMPANY_NAME,
        "product": PRODUCT_NAME,
    }).strip()

    # ── Step C: send alert email 
    email_result = send_alert_email(
        review_text=state["review_text"],
        summary=state["summary"],
        confidence=state["confidence"],
        key_issues=key_issues,
        suggested_response=suggested_response,
    )

    log_review(state["review_text"], "negative", suggested_response)

    return {
        **state,
        "key_issues":         key_issues,
        "suggested_response": suggested_response,
        "email_sent":         email_result["success"],
        "email_status":       email_result["message"],
    }


#Final Output
def generate_final_output_node(state: ReviewState) -> ReviewState:
    """
    Compiles everything into a well-formatted terminal report.
    This is the last node before END.
    """
    logger.info("▶ Node 3  →  generate_final_output")

    sentiment_emoji = "POSITIVE" if state["sentiment"] == "positive" else " NEGATIVE"
    email_line      = (
        f"{'Sent' if state['email_sent'] else '—   Not sent'}"
        f"  ({state['email_status']})"
    )

    final_output = f"""
╔══════════════════════════════════════════════════════════════╗
║            AI REVIEW AGENT  —  ANALYSIS REPORT               ║
╚══════════════════════════════════════════════════════════════╝

  ORIGINAL REVIEW
{state['review_text']}

{sentiment_emoji}  (Confidence: {state['confidence']})

  AI SUMMARY
{state['summary']}

  KEY ISSUES IDENTIFIED
{state['key_issues']}

  SUGGESTED RESPONSE TO CUSTOMER
{state['suggested_response']}

  COMPANY ALERT EMAIL
{email_line}

══════════════════════════════════════════════════════════════
"""
    return {**state, "final_output": final_output}


#Conditional Routing
def route_by_sentiment(state: ReviewState) -> str:
    """
    LangGraph calls this function after analyze_sentiment_node.
    The returned string must match a key in add_conditional_edges().
    """
    return "handle_positive" if state["sentiment"] == "positive" else "handle_negative"


#Graph Builder
def build_review_agent():
    """
    Assembles and compiles the LangGraph StateGraph.

    Returns a compiled graph (a Pregel object) that can be invoked
    like any callable: agent.invoke(initial_state).
    """
    graph = StateGraph(ReviewState)

    # Register nodes
    graph.add_node("analyze_sentiment",      analyze_sentiment_node)
    graph.add_node("handle_positive",        handle_positive_review_node)
    graph.add_node("handle_negative",        handle_negative_review_node)
    graph.add_node("generate_final_output",  generate_final_output_node)

    # Entry point
    graph.set_entry_point("analyze_sentiment")

    # Conditional branching after sentiment analysis
    graph.add_conditional_edges(
        "analyze_sentiment",
        route_by_sentiment,
        {
            "handle_positive": "handle_positive",
            "handle_negative": "handle_negative",
        },
    )

    # Both branches converge to the final output node
    graph.add_edge("handle_positive",       "generate_final_output")
    graph.add_edge("handle_negative",       "generate_final_output")
    graph.add_edge("generate_final_output", END)

    return graph.compile()


#Interface
def run_review_agent(review_text: str) -> ReviewState:
    """
    High-level entry point: takes a review string, runs the full
    LangGraph pipeline, and returns the final state dict.

    Args:
        review_text: A customer review string.

    Returns:
        The final ReviewState with all fields populated.
    """
    agent = build_review_agent()

    initial_state: ReviewState = {
        "review_text":        review_text,
        "sentiment":          "",
        "confidence":         "",
        "summary":            "",
        "key_issues":         "",
        "suggested_response": "",
        "email_sent":         False,
        "email_status":       "",
        "final_output":       "",
    }

    logger.info(f"Agent started  |  review='{review_text[:60]}...'")
    return agent.invoke(initial_state)