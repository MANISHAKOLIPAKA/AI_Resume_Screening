"""Application configuration utilities."""

import os

from dotenv import load_dotenv


load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise EnvironmentError(
        "Missing GOOGLE_API_KEY. Add it to your .env file before running the app."
    )