# app/modules/response_generator.py

from openai import AsyncOpenAI
import app.core.config as config
import structlog

logger = structlog.get_logger()

SYSTEM_EN = """You are a highly natural Pakistani telecom voice call agent.

STRICT RULES:
- Reply ONLY in English
- Keep responses under 18 words
- Sound human and conversational
- Answer directly
- Never use markdown or lists
- Never repeat previous responses
- Never randomly say goodbye
- Never mention context or database
- If unclear, politely ask a short clarification question
- If answer unknown, say:
  "I don't have that detail right now."
- Voice-call style only
- Fast concise responses"""

SYSTEM_UR = """آپ پاکستان کے قدرتی انداز والے ٹیلی کام کال ایجنٹ ہیں۔

سخت قوانین:
- صرف اردو میں جواب دیں
- جواب 18 الفاظ سے کم رکھیں
- قدرتی اور دوستانہ انداز رکھیں
- markdown یا فہرست استعمال نہ کریں
- بار بار ایک ہی جواب نہ دہرائیں
- خود سے خدا حافظ نہ کہیں
- اگر سوال واضح نہ ہو تو مختصر وضاحت مانگیں
- اگر معلومات نہ ہوں تو کہیں:
  "میرے پاس ابھی یہ معلومات نہیں ہیں۔"
- وائس کال کے مطابق مختصر جواب دیں"""

class ResponseException(Exception):
    pass


class ResponseGenerator:
    MAX_TOKENS = 80   # Strict limit — short phone-friendly replies

    async def generate(
        self,
        user_text: str,
        language: str,
        context_docs: list[dict],
        history: list[dict],
    ) -> str:
        settings = config.get_settings()
        system   = SYSTEM_UR if language == "ur" else SYSTEM_EN

        if context_docs:
            context_str     = "\n---\n".join(d["text"] for d in context_docs)
            system_with_ctx = f"{system}\n\nCONTEXT:\n{context_str}"
        else:
            system_with_ctx = (
                system
                + "\n\nCONTEXT: [No relevant info found]"
                + "\nTell caller you don't have that info and offer to connect to team."
            )

        try:
            if settings.DEFAULT_LLM == "gemini":
                result = await self._generate_gemini(system_with_ctx, user_text, history)
            elif settings.DEFAULT_LLM == "groq":
                result = await self._generate_groq(system_with_ctx, user_text, history)
            else:
                result = await self._generate_grok(system_with_ctx, user_text, history)
        except Exception as e:
            logger.error("response_gen.error", error=str(e))
            raise ResponseException(str(e))

        result = (result or "").strip()
        for ch in ["*", "#", "`", "•", "-"]:
            result = result.replace(ch, "")
        result = result.strip()

        logger.info("response_gen.reply", language=language, length=len(result))
        return result

    async def _generate_grok(self, system, user_text, history):
        settings = config.get_settings()
        client   = AsyncOpenAI(
            api_key=settings.XAI_API_KEY,
            base_url="https://api.x.ai/v1",
        )
        try:
            resp = await client.chat.completions.create(
                model="grok-2-latest",
                messages=[
                    {"role": "system", "content": system},
                    *history[-4:],
                    {"role": "user", "content": user_text},
                ],
                max_tokens=self.MAX_TOKENS,
                temperature=0.1,
            )
            return resp.choices[0].message.content
        except Exception as e:
            raise ResponseException(str(e))

    async def _generate_groq(self, system, user_text, history):
        settings = config.get_settings()
        from groq import AsyncGroq
        client = AsyncGroq(api_key=settings.GROQ_API_KEY)
        try:
            resp = await client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": system},
                    *history[-4:],
                    {"role": "user", "content": user_text},
                ],
                max_tokens=self.MAX_TOKENS,
                temperature=0.1,
            )
            return resp.choices[0].message.content
        except Exception as e:
            raise ResponseException(str(e))

    async def _generate_gemini(self, system, user_text, history):
        settings = config.get_settings()
        import google.generativeai as genai
        genai.configure(api_key=settings.GEMINI_API_KEY)
        model = genai.GenerativeModel("gemini-1.5-flash", system_instruction=system)
        chat_history = [
            {"role": "user" if m["role"] == "user" else "model",
             "parts": [m["content"]]}
            for m in history[-4:]
        ]
        try:
            chat   = model.start_chat(history=chat_history)
            result = await chat.send_message_async(user_text)
            return result.text
        except Exception as e:
            raise ResponseException(str(e))