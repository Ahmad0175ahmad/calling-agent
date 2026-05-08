# tests/test_nlu.py

import pytest
import json
from unittest.mock import patch, AsyncMock, MagicMock

from app.modules.nlu import NLUModule, NLUException

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
def make_mock_completion(json_str: str):
    mock = MagicMock()
    choice = MagicMock()
    message = MagicMock()
    message.content = json_str
    choice.message = message
    mock.choices = [choice]
    return mock


def make_mock_gemini(json_str: str):
    mock = MagicMock()
    mock.text = json_str
    return mock


@pytest.mark.asyncio
@patch("app.modules.nlu.AsyncOpenAI")
@patch("app.modules.nlu.settings")
async def test_grok_billing(mock_settings, mock_openai):
    mock_settings.DEFAULT_LLM = "grok"

    mock_client = AsyncMock()
    mock_openai.return_value = mock_client

    response_json = json.dumps({
        "intent": "billing_query",
        "confidence": 0.9,
        "entities": {},
        "language": "en"
    })

    mock_client.chat.completions.create = AsyncMock(
        return_value=make_mock_completion(response_json)
    )

    nlu = NLUModule()
    result = await nlu.detect_intent("My bill is wrong", "en")

    assert result.intent == "billing_query"
    assert result.language == "en"
    assert result.confidence > 0.0


@pytest.mark.asyncio
@patch("google.generativeai.GenerativeModel")
@patch("app.modules.nlu.settings")
async def test_gemini_billing(mock_settings, mock_model_cls):
    mock_settings.DEFAULT_LLM = "gemini"

    mock_model = MagicMock()
    mock_model_cls.return_value = mock_model

    response_json = json.dumps({
        "intent": "billing_query",
        "confidence": 0.85,
        "entities": {},
        "language": "en"
    })

    mock_model.generate_content_async = AsyncMock(
        return_value=make_mock_gemini(response_json)
    )

    nlu = NLUModule()
    result = await nlu.detect_intent("My bill is wrong", "en")

    assert result.intent == "billing_query"


@pytest.mark.asyncio
@patch("app.modules.nlu.AsyncGroq")
@patch("app.modules.nlu.settings")
async def test_groq_billing(mock_settings, mock_groq):
    mock_settings.DEFAULT_LLM = "groq"

    mock_client = AsyncMock()
    mock_groq.return_value = mock_client

    response_json = json.dumps({
        "intent": "billing_query",
        "confidence": 0.88,
        "entities": {},
        "language": "en"
    })

    mock_client.chat.completions.create = AsyncMock(
        return_value=make_mock_completion(response_json)
    )

    nlu = NLUModule()
    result = await nlu.detect_intent("My bill is wrong", "en")

    assert result.intent == "billing_query"


@pytest.mark.asyncio
@patch("app.modules.nlu.AsyncOpenAI")
@patch("app.modules.nlu.settings")
async def test_urdu_text(mock_settings, mock_openai):
    mock_settings.DEFAULT_LLM = "grok"

    mock_client = AsyncMock()
    mock_openai.return_value = mock_client

    response_json = json.dumps({
        "intent": "billing_query",
        "confidence": 0.95,
        "entities": {},
        "language": "ur"
    })

    mock_client.chat.completions.create = AsyncMock(
        return_value=make_mock_completion(response_json)
    )

    nlu = NLUModule()
    result = await nlu.detect_intent("میری بل غلط ہے", "ur")

    assert result.language == "ur"
    assert result.intent == "billing_query"


@pytest.mark.asyncio
@patch("app.modules.nlu.AsyncOpenAI")
@patch("app.modules.nlu.settings")
async def test_human_request(mock_settings, mock_openai):
    mock_settings.DEFAULT_LLM = "grok"

    mock_client = AsyncMock()
    mock_openai.return_value = mock_client

    response_json = json.dumps({
        "intent": "human_request",
        "confidence": 0.99,
        "entities": {},
        "language": "en"
    })

    mock_client.chat.completions.create = AsyncMock(
        return_value=make_mock_completion(response_json)
    )

    nlu = NLUModule()
    result = await nlu.detect_intent("I want to speak to a real person", "en")

    assert result.intent == "human_request"


@pytest.mark.asyncio
@patch("app.modules.nlu.AsyncOpenAI")
@patch("app.modules.nlu.settings")
async def test_goodbye(mock_settings, mock_openai):
    mock_settings.DEFAULT_LLM = "grok"

    mock_client = AsyncMock()
    mock_openai.return_value = mock_client

    response_json = json.dumps({
        "intent": "goodbye",
        "confidence": 0.9,
        "entities": {},
        "language": "en"
    })

    mock_client.chat.completions.create = AsyncMock(
        return_value=make_mock_completion(response_json)
    )

    nlu = NLUModule()
    result = await nlu.detect_intent("Goodbye thank you", "en")

    assert result.intent == "goodbye"


@pytest.mark.asyncio
@patch("app.modules.nlu.AsyncOpenAI")
@patch("app.modules.nlu.settings")
async def test_malformed_json(mock_settings, mock_openai):
    mock_settings.DEFAULT_LLM = "grok"

    mock_client = AsyncMock()
    mock_openai.return_value = mock_client

    mock_client.chat.completions.create = AsyncMock(
        return_value=make_mock_completion("not json at all")
    )

    nlu = NLUModule()

    with pytest.raises(NLUException):
        await nlu.detect_intent("Test input", "en")


@pytest.mark.asyncio
@patch("app.modules.nlu.AsyncOpenAI")
@patch("app.modules.nlu.settings")
async def test_unknown_intent_defaults(mock_settings, mock_openai):
    mock_settings.DEFAULT_LLM = "grok"

    mock_client = AsyncMock()
    mock_openai.return_value = mock_client

    response_json = json.dumps({
        "intent": "random_intent",
        "confidence": 0.5,
        "entities": {},
        "language": "en"
    })

    mock_client.chat.completions.create = AsyncMock(
        return_value=make_mock_completion(response_json)
    )

    nlu = NLUModule()
    result = await nlu.detect_intent("Something random", "en")

    assert result.intent == "general_inquiry"