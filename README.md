# 📞 Bilingual AI Calling Agent (Urdu + English)

A real-time bilingual AI voice calling agent built with Python 3.13, FastAPI, Twilio Media Streams, Groq Whisper STT, and LLM-powered conversational intelligence.

This agent can:

- Speak both Urdu and English in the SAME call
- Dynamically switch languages per user query
- Handle telecom/customer support conversations
- Detect intents (billing, support, complaints, etc.)
- Use RAG / Knowledge Base search
- Transfer calls to human agents
- Perform real-time speech-to-text and text-to-speech
- Work fully through Twilio phone calls

---

# 🚀 Features

## ✅ Real-Time Voice Calling
- Twilio Media Streams WebSocket integration
- Live bidirectional audio streaming

## ✅ Bilingual Conversations
- English → English response
- Urdu → Urdu response
- Mixed-language calls supported

## ✅ AI-Powered Intent Detection
Detects:
- Billing queries
- Product support
- Complaints
- Human escalation requests
- Goodbye/end-call intents

## ✅ Smart Language Detection
Supports:
- Urdu script
- Roman Urdu
- Hindi/Devanagari transcription fallback
- English

## ✅ AI Response Generation
Uses:
- Grok / Gemini / Groq LLMs
- Context-aware replies
- Short voice-call optimized answers

## ✅ Knowledge Base Search
- ChromaDB vector search
- Semantic retrieval
- RAG-based responses

## ✅ Human Escalation
Transfers difficult calls to a real agent.

## ✅ Noise/Echo Suppression
- Echo filtering
- Duplicate transcript blocking
- Silence handling
- Assistant TTS echo suppression

---

# 🧱 Tech Stack

| Component | Technology |
|---|---|
| Backend | FastAPI |
| Realtime Audio | Twilio Media Streams |
| STT | Groq Whisper Large v3 |
| TTS | gTTS |
| LLM | Grok / Gemini / Groq |
| Vector DB | ChromaDB |
| Embeddings | sentence-transformers |
| Language Detection | langdetect + langid |
| Database | SQLite |
| Logging | structlog |

---

# 📂 Project Structure

```text
calling-agent/
│
├── app/
│   ├── core/
│   │   └── config.py
│   │
│   ├── modules/
│   │   ├── stt.py
│   │   ├── tts.py
│   │   ├── nlu.py
│   │   ├── response_generator.py
│   │   ├── language_detector.py
│   │   ├── dialog_manager.py
│   │   ├── escalation.py
│   │   └── knowledge_base.py
│   │
│   └── main.py
│
├── tests/
├── chroma_db/
├── transcripts/
├── .env
├── .env.example
├── pyproject.toml
└── README.md
```

---

# ⚙️ Requirements

- Python 3.13+
- Twilio account
- Groq API key
- Internet connection

---

# 🔑 Required API Keys

You need:

| Service | Required | Purpose |
|---|---|---|
| Groq | ✅ | Whisper STT |
| Twilio | ✅ | Phone calls |
| xAI (Grok) | Optional | LLM |
| Gemini | Optional | LLM + embeddings |
| ElevenLabs | Optional | Premium TTS |

---

# 📄 `.env` Setup

Create a `.env` file in the project root.

Example:

```env
# ── LLM APIs ─────────────────────────────
XAI_API_KEY=xai-xxxxxxxxxxxxxxxx
GEMINI_API_KEY=AIzaSy-xxxxxxxxxxxxxxxx
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxx

# ── Twilio ──────────────────────────────
TWILIO_ACCOUNT_SID=ACxxxxxxxxxxxxxxxx
TWILIO_AUTH_TOKEN=xxxxxxxxxxxxxxxx
TWILIO_PHONE_NUMBER=+1xxxxxxxxxx
ESCALATION_PHONE=+923xxxxxxxxx

# ── Optional Premium TTS ───────────────
ELEVENLABS_API_KEY=sk_xxxxxxxxx

# ── App Config ─────────────────────────
DEFAULT_LLM=groq
USE_LOCAL_STT=false
USE_PREMIUM_TTS=false
DEFAULT_LANGUAGE=en

DATABASE_URL=sqlite+aiosqlite:///./callagent.db
REDIS_URL=redis://localhost:6379
```

---

# 🐍 Python Environment Setup

## 1. Create virtual environment

```bash
uv venv --python 3.13
```

## 2. Activate environment

### Windows

```bash
.venv\Scripts\activate
```

### Linux / Mac

```bash
source .venv/bin/activate
```

---

# 📦 Install Dependencies

Install ALL dependencies including dev dependencies:

```bash
uv sync --extra dev
```

---

# ▶️ Run the Project

Start FastAPI server:

```bash
uvicorn app.main:app --port 8000
```

Server runs at:

```text
http://127.0.0.1:8000
```

---

# 🌐 Expose Localhost to Twilio

Use ngrok:

```bash
ngrok http 8000
```

Example:

```text
https://abcd1234.ngrok-free.app
```

---

# ☎️ Twilio Setup

In Twilio Phone Number settings:

## Voice Webhook URL

```text
https://YOUR_NGROK_URL/twilio/voice
```

Method:
```text
HTTP POST
```

---

# 🧠 Conversation Flow

```text
Caller speaks
    ↓
Twilio Media Stream
    ↓
Groq Whisper STT
    ↓
Language Detection
    ↓
Intent Detection
    ↓
Knowledge Base Search
    ↓
LLM Response Generation
    ↓
TTS Synthesis
    ↓
Caller hears response
```

---

# 🌍 Language Switching

The agent supports dynamic language switching in the SAME call.

Example:

```text
User: My internet is not working.
Agent: English response

User: میرا انٹرنیٹ کام نہیں کر رہا
Agent: اردو جواب

User: How can I pay my bill?
Agent: English response
```

---

# 🧪 Run Tests

## Run all tests

```bash
pytest -v
```

## Run specific test

```bash
pytest tests/test_language_detector.py -v
```

---

# 🛑 End Call Phrases

The call closes only on explicit goodbye phrases:

### English
- bye
- goodbye
- end call

### Urdu
- اللہ حافظ
- خدا حافظ
- الوداع

---

# 🧯 Troubleshooting

## 1. Agent always replies in English

Cause:
- Language detector failing

Fix:
- Ensure latest `language_detector.py` is used

---

## 2. Twilio call disconnects

Cause:
- ngrok disconnected
- websocket closed
- excessive STT echo loops

Fix:
- Restart ngrok
- restart uvicorn
- use latest echo suppression updates

---

## 3. Urdu becomes Hindi text

This is normal for Whisper.

The system automatically maps:
- Hindi/Devanagari
→ Urdu response mode

---

# 🔒 Security Notes

- Never commit `.env`
- Keep API keys private
- Rotate leaked credentials immediately

---

# 📜 License

MIT License

---

# 👨‍💻 Author

Built using:
- FastAPI
- Twilio
- Groq Whisper
- OpenAI-compatible LLM APIs
- Python 3.13