"""
main.py — Command-line entry point for the AI Review Agent.

Run with:
    python main.py
"""

import sys
import logging
from agent import run_review_agent

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Sample reviews for quick testing (no need to type anything)
# ─────────────────────────────────────────────────────────────
SAMPLE_REVIEWS = {
    "1": {
        "label": "Positive Review ",
        "text": (
            "I absolutely love this product! It exceeded all my expectations. "
            "The build quality is outstanding, delivery was blazing fast, and "
            "when I had a small setup question the customer service team "
            "responded within the hour. I have already recommended it to my "
            "entire team at work. Five stars — will definitely order again!"
        ),
    },
    "2": {
        "label": "Negative Review ",
        "text": (
            "This is the worst purchase I have ever made. The product stopped "
            "working after just two days of normal use. I contacted customer "
            "support but nobody replied for over a week. On top of that, the "
            "packaging was badly damaged on arrival and the item looked nothing "
            "like the photos on the website. Complete waste of money. "
            "I demand a full refund immediately."
        ),
    },
    "3": {
        "label": "Borderline / Mixed Review  ",
        "text": (
            "The product looks decent and arrived on time, but the quality "
            "does not match the price at all. Two of the buttons feel flimsy "
            "and the app kept crashing on my phone. Customer support was "
            "polite but could not really solve my issue. I might reconsider "
            "if they fix the software bugs in a future update."
        ),
    },
}


def print_banner() -> None:
    print(
        "\n"
        "╔══════════════════════════════════════════════════════════════╗\n"
        "║                                                              ║\n"
        "║        AI REVIEW AGENT  —  LangChain + LangGraph             ║\n"
        "║                                                              ║\n"
        "║   • Analyses customer sentiment with a free HuggingFace LLM  ║\n"
        "║   • Routes positive / negative reviews to different nodes    ║\n"
        "║   • Sends an HTML alert email for negative reviews           ║\n"
        "║   • Drafts an appropriate customer-facing response           ║\n"
        "╚══════════════════════════════════════════════════════════════╝"
    )


def get_user_review() -> str:
    """Presents the CLI menu and returns the review text to analyse."""
    print("\nChoose an option:\n")
    for key, val in SAMPLE_REVIEWS.items():
        print(f"  [{key}]  {val['label']}")
    print("  [4]  Enter your own review")
    print("  [Q]  Quit\n")

    choice = input("Your choice: ").strip().upper()

    if choice == "Q":
        print("Goodbye! ")
        sys.exit(0)

    if choice in ("1", "2", "3"):
        review_data = SAMPLE_REVIEWS[choice]
        print(f"\n  Using sample: {review_data['label']}")
        print(f"    \"{review_data['text'][:120]}…\"\n")
        return review_data["text"]

    if choice == "4":
        print(
            "\nPaste or type your review below.\n"
            "Press ENTER on an empty line when done:\n"
        )
        lines = []
        while True:
            line = input()
            if line == "":
                break
            lines.append(line)
        review = " ".join(lines).strip()
        if not review:
            print("No text entered. Exiting.")
            sys.exit(1)
        return review

    print("Invalid option. Exiting.")
    sys.exit(1)


def main() -> None:
    print_banner()

    review_text = get_user_review()

    print("Running AI Review Agent …  (first call warms up the model, may take ~15 s)\n")

    try:
        result = run_review_agent(review_text)

        # ── Print the final formatted report ──────────────────
        print(result["final_output"])

        # ── Extra hints for the developer ─────────────────────
        if result["sentiment"] == "negative":
            if result["email_sent"]:
                print("Check your inbox at adabismail000@gmail.com for the alert email.\n")
            else:
                print(
                    "   Alert email was NOT sent. Possible reasons:\n"
                    "     • EMAIL_SENDER / EMAIL_APP_PASSWORD not set in .env\n"
                    "     • Gmail 2-Step Verification not enabled\n"
                    "     • Wrong App Password format\n"
                    "     See README.md → Email Setup for instructions.\n"
                )

        print("Full log saved to  →  review_agent.log")
        print("Review history     →  reviews_log.txt\n")

    except Exception as exc:
        print(f"\nAgent error: {exc}")
        print(
            "\nCommon fixes:\n"
            "  • Confirm HUGGINGFACE_API_TOKEN is valid in your .env\n"
            "  • Ensure the model is accessible (try 'google/flan-t5-large' if Mistral is blocked)\n"
            "  • Check your internet connection\n"
        )
        logger.exception("Unhandled exception in main()")
        sys.exit(1)


if __name__ == "__main__":
    main()