"""
config.py — Centralized configuration for the AI Review Agent.
All secrets are loaded from .env
"""

import os
from dotenv import load_dotenv

load_dotenv() 

# HUGGING FACE CONFIGURATION
HUGGINGFACE_API_TOKEN: str = os.getenv("HUGGINGFACE_API_TOKEN", "hf_YOUR_TOKEN_HERE")

# Free model options on HuggingFace Inference API:
HF_MODEL_ID: str = os.getenv("HF_MODEL_ID", "google/flan-t5-large")

# EMAIL CONFIGURATION
EMAIL_SENDER: str       = os.getenv("EMAIL_SENDER",       "abc@gmail.com")
EMAIL_APP_PASSWORD: str = os.getenv("EMAIL_APP_PASSWORD", "xxxx xxxx xxxx xxxx")
COMPANY_EMAIL: str      = os.getenv("COMPANY_EMAIL",      "adabismail000@gmail.com")


# BUSINESS CONTEXT
COMPANY_NAME: str  = os.getenv("COMPANY_NAME",  "GAASH Lab")
PRODUCT_NAME: str  = os.getenv("PRODUCT_NAME",  "BOLBOSH")

# LLM PARAMETERS
MAX_NEW_TOKENS: int  = 512
TEMPERATURE: float   = 0.3  