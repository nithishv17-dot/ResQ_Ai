"""
config_utils.py
===============
Shared environment and Streamlit secret lookup helper for local runs and
cloud hosting (Streamlit Community Cloud / Hugging Face Spaces).
"""

import os
from dotenv import load_dotenv

load_dotenv()


def get_secret(key: str, default: str = "") -> str:
    """Reads a config value from Streamlit secrets first, then environment variables."""
    try:
        import streamlit as st

        if key in st.secrets:
            val = st.secrets[key]
            if val is not None:
                return str(val).strip()
    except Exception:
        pass
    return os.getenv(key, default).strip()
