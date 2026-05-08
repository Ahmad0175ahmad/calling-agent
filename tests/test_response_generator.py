import pytest
from unittest.mock import patch, MagicMock, AsyncMock

from app.modules.response_generator import ResponseGenerator, ResponseException


def make_openai_response(text: str):
    mock = MagicMock()
    mock.choices = [MagicMock()]
    mock.choices[0].message = MagicMock()
    mock.choices[0].message.content = text
    return mock


@pytest.mark.asyncio
async def test_m7_tc_01_grok_english(mock_settings):
    mock_settings.DEFAULT_LLM = "grok"

    with patch("app.modules.response_generator.AsyncOpenAI") as mock_client:
        instance = mock_client.return_value
        instance.chat.completions.create = AsyncMock(
            return_value=make_openai_response("Your bill is due tomorrow.")
        )

        rg = ResponseGenerator()
        result = await rg.generate(
            "My bill?", "en", [{"text": "Billing info..."}], []
        )

        assert isinstance(result, str)
        assert result != ""
        assert "#" not in result
        assert "*" not in result
        assert "`" not in result


@pytest.mark.asyncio
async def test_m7_tc_02_gemini_urdu(mock_settings):
    mock_settings.DEFAULT_LLM = "gemini"

    with patch("google.generativeai.GenerativeModel") as mock_model:
        mock_chat = MagicMock()
        mock_chat.send_message_async = AsyncMock(
            return_value=MagicMock(text="آپ کا بل 500 روپے ہے")
        )
        mock_model.return_value.start_chat.return_value = mock_chat

        rg = ResponseGenerator()
        result = await rg.generate("میرا بل کیا ہے؟", "ur", [], [])

        assert any("\u0600" <= c <= "\u06FF" for c in result)


@pytest.mark.asyncio
async def test_m7_tc_03_groq_english(mock_settings):
    mock_settings.DEFAULT_LLM = "groq"

    with patch("groq.AsyncGroq") as mock_groq:
        instance = mock_groq.return_value
        instance.chat.completions.create = AsyncMock(
            return_value=make_openai_response("Your issue has been resolved.")
        )

        rg = ResponseGenerator()
        result = await rg.generate("Help me", "en", [], [])

        assert isinstance(result, str)
        assert result != ""


@pytest.mark.asyncio
async def test_m7_tc_04_empty_context(mock_settings):
    mock_settings.DEFAULT_LLM = "grok"

    captured_messages = {}

    async def mock_create(**kwargs):
        captured_messages["messages"] = kwargs["messages"]
        return make_openai_response("I don't have that information")

    with patch("app.modules.response_generator.AsyncOpenAI") as mock_client:
        instance = mock_client.return_value
        instance.chat.completions.create = mock_create

        rg = ResponseGenerator()
        result = await rg.generate("Unknown?", "en", [], [])

        assert isinstance(result, str)
        assert "No context available" in captured_messages["messages"][0]["content"]


@pytest.mark.asyncio
async def test_m7_tc_05_history_limit(mock_settings):
    mock_settings.DEFAULT_LLM = "grok"

    history = [{"role": "user", "content": f"msg{i}"} for i in range(10)]
    captured = {}

    async def mock_create(**kwargs):
        captured["messages"] = kwargs["messages"]
        return make_openai_response("ok")

    with patch("app.modules.response_generator.AsyncOpenAI") as mock_client:
        instance = mock_client.return_value
        instance.chat.completions.create = mock_create

        rg = ResponseGenerator()
        await rg.generate("final", "en", [], history)

        assert len(captured["messages"]) == 8  # system + 6 history + user


@pytest.mark.asyncio
async def test_m7_tc_06_exception(mock_settings):
    mock_settings.DEFAULT_LLM = "grok"

    async def mock_create(**kwargs):
        raise Exception("timeout")

    with patch("app.modules.response_generator.AsyncOpenAI") as mock_client:
        instance = mock_client.return_value
        instance.chat.completions.create = mock_create

        rg = ResponseGenerator()

        with pytest.raises(ResponseException):
            await rg.generate("test", "en", [], [])


@pytest.mark.asyncio
async def test_m7_tc_07_english_system_prompt(mock_settings):
    mock_settings.DEFAULT_LLM = "grok"

    captured = {}

    async def mock_create(**kwargs):
        captured["system"] = kwargs["messages"][0]["content"]
        return make_openai_response("ok")

    with patch("app.modules.response_generator.AsyncOpenAI") as mock_client:
        instance = mock_client.return_value
        instance.chat.completions.create = mock_create

        rg = ResponseGenerator()
        await rg.generate("hello", "en", [], [])

        assert "polite call centre agent" in captured["system"]


@pytest.mark.asyncio
async def test_m7_tc_08_urdu_system_prompt(mock_settings):
    mock_settings.DEFAULT_LLM = "grok"

    captured = {}

    async def mock_create(**kwargs):
        captured["system"] = kwargs["messages"][0]["content"]
        return make_openai_response("ok")

    with patch("app.modules.response_generator.AsyncOpenAI") as mock_client:
        instance = mock_client.return_value
        instance.chat.completions.create = mock_create

        rg = ResponseGenerator()
        await rg.generate("ہیلو", "ur", [], [])

        assert "اردو" in captured["system"]