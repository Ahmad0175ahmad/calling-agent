# app/modules/nlu.py

import json
import warnings

from openai import AsyncOpenAI
from groq import AsyncGroq
from pydantic import BaseModel
from app.core.config import get_settings
import structlog

warnings.filterwarnings("ignore", category=FutureWarning)

settings = get_settings()
log = structlog.get_logger()

VALID_INTENTS = {
    "billing_query",
    "product_support",
    "complaint",
    "general_inquiry",
    "human_request",
    "goodbye",
}

INTENT_PROMPT = """
You are a bilingual Urdu/English telecom call center intent classifier.

Classify the caller message into EXACTLY ONE intent:

billing_query
product_support
complaint
general_inquiry
human_request
goodbye

Rules:

- billing_query:
  bill, payment, charges, due date, balance, recharge

- product_support:
  internet issue, not working, package problem, signal issue

- complaint:
  angry customer, frustration, dissatisfaction

- human_request:
  ONLY if caller CLEARLY asks for human agent,
  representative, supervisor, real person

- goodbye:
  ONLY if caller CLEARLY intends to END the call.

Goodbye examples:
- bye
- goodbye
- Allah Hafiz
- Khuda Hafiz
- call band karo
- end the call
- that's all goodbye

IMPORTANT:
- "thank you" alone is NOT goodbye
- "okay thanks" is NOT goodbye
- "shukriya" is NOT goodbye
- "ٹھیک ہے شکریہ" is NOT goodbye
- unclear short text → general_inquiry
- single word replies → general_inquiry

Return ONLY valid JSON:
{{"intent":"general_inquiry","confidence":0.95,"entities":{{}},"language":"en"}}

Caller message:
{text}
"""

class NLUException(Exception):
    pass


class NLUResult(BaseModel):
    intent: str
    confidence: float
    entities: dict
    language: str


# ─────────────────────────────────────────────────────────────
# ROBUST JSON EXTRACTOR
# ─────────────────────────────────────────────────────────────
def _extract_json(raw: str) -> dict:
    """
    Robustly extract a JSON object from LLM output.
    Handles all common LLM bad habits:
      - markdown code fences  ```json ... ```
      - leading/trailing text before or after the JSON
      - newlines and extra whitespace
      - single-quoted JSON (rare but happens)
    """
    raw = raw.strip()

    # ── Strip markdown code fences ────────────────────────────
    if "```" in raw:
        # Remove opening fence (```json or ```)
        raw = raw.replace("```json", "").replace("```", "").strip()

    # ── Find the actual JSON object boundaries ────────────────
    start = raw.find("{")
    end   = raw.rfind("}") + 1

    if start == -1 or end == 0:
        raise NLUException(f"No JSON object found in LLM response: {raw[:120]}")

    json_str = raw[start:end]

    # ── Parse ─────────────────────────────────────────────────
    try:
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        # Last resort: try replacing single quotes with double quotes
        try:
            return json.loads(json_str.replace("'", '"'))
        except Exception:
            raise NLUException(
                f"JSON parse failed: {e} | raw snippet: {json_str[:120]}"
            )


# ─────────────────────────────────────────────────────────────
# NLU MODULE
# ─────────────────────────────────────────────────────────────
class NLUModule:

    async def detect_intent(self, text: str, language: str) -> NLUResult:
        prompt = INTENT_PROMPT.format(text=text)

        try:
            if settings.DEFAULT_LLM == "gemini":
                result = await self._detect_gemini(prompt)
            elif settings.DEFAULT_LLM == "groq":
                result = await self._detect_groq(prompt)
            else:
                result = await self._detect_grok(prompt)

        except NLUException:
            raise
        except Exception as e:
            log.error("nlu.detect_failed", error=str(e))
            raise NLUException(str(e)) from e

        # Sanitise intent
        if result.intent not in VALID_INTENTS:
            log.warning("nlu.invalid_intent", intent=result.intent)
            result.intent = "general_inquiry"

        # Always trust the language passed in from the session
        result.language = language

        log.info(
            "nlu.result",
            intent=result.intent,
            confidence=result.confidence,
            language=result.language,
            entities=result.entities,
        )

        return result

    # ── Grok (xAI) ────────────────────────────────────────────
    async def _detect_grok(self, prompt: str) -> NLUResult:
        client = AsyncOpenAI(
            api_key=settings.XAI_API_KEY,
            base_url="https://api.x.ai/v1",
        )
        response = await client.chat.completions.create(
            model="grok-2-latest",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0,
        )
        raw = response.choices[0].message.content
        try:
            data = _extract_json(raw)
        except NLUException:
            log.error("nlu.json_parse_failed_grok", raw=raw[:200])
            raise
        return NLUResult(**data)

    # ── Groq (LLaMA) ──────────────────────────────────────────
    async def _detect_groq(self, prompt: str) -> NLUResult:
        client = AsyncGroq(api_key=settings.GROQ_API_KEY)
        response = await client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0,
        )
        raw = response.choices[0].message.content
        try:
            data = _extract_json(raw)
        except NLUException:
            log.error("nlu.json_parse_failed_groq", raw=raw[:200])
            raise
        return NLUResult(**data)

    # ── Gemini ────────────────────────────────────────────────
    async def _detect_gemini(self, prompt: str) -> NLUResult:
        import google.generativeai as genai
        genai.configure(api_key=settings.GEMINI_API_KEY)
        model = genai.GenerativeModel("gemini-1.5-flash")
        result = await model.generate_content_async(
            prompt + "\n\nRespond ONLY with the JSON object. No markdown. No code fences.",
            generation_config={"response_mime_type": "application/json"},
        )
        raw = result.text
        try:
            data = _extract_json(raw)
        except NLUException:
            log.error("nlu.json_parse_failed_gemini", raw=raw[:200])
            raise
        return NLUResult(**data)