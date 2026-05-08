# app/core/config.py
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # Free LLM APIs
    XAI_API_KEY: str = ""            # Grok (xAI) — default LLM
    GEMINI_API_KEY: str = ""         # Google Gemini — alt LLM + embeddings
    GROQ_API_KEY: str = ""           # Groq — Whisper STT + alt LLM

    # Telephony
    TWILIO_ACCOUNT_SID: str = ""
    TWILIO_AUTH_TOKEN: str = ""
    TWILIO_PHONE_NUMBER: str = ""
    ESCALATION_PHONE: str = ""

    # Optional premium TTS
    ELEVENLABS_API_KEY: str = ""

    # Feature flags
    DEFAULT_LLM: str = "grok"        # grok | gemini | groq
    USE_LOCAL_STT: bool = False
    USE_PREMIUM_TTS: bool = False
    DEFAULT_LANGUAGE: str = "en"

    # Database / Cache
    DATABASE_URL: str = "sqlite+aiosqlite:///./callagent.db"
    REDIS_URL: str = "redis://localhost:6379"

    model_config = {"env_file": ".env", "extra": "ignore"}


@lru_cache()
def get_settings() -> Settings:
    return Settings()