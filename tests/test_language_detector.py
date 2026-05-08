import pytest
import time
from app.modules.language_detector import LanguageDetector


@pytest.fixture(scope="module")
def detector():
    """Provide a shared LanguageDetector instance."""
    return LanguageDetector()


def test_urdu_script_detection_fast(detector):
    """
    M2-TC-01:
    Urdu script input should return 'ur' via fast regex path (<5ms).
    """
    text = "گھر میں آئں"
    start = time.perf_counter()
    result = detector.detect(text)
    duration_ms = (time.perf_counter() - start) * 1000

    assert result == "ur"
    assert duration_ms < 5.0


def test_english_detection(detector):
    """
    M2-TC-02:
    English sentence should return 'en'.
    """
    text = "Hello I need help with my account"
    assert detector.detect(text) == "en"


def test_empty_string(detector):
    """
    M2-TC-03:
    Empty string should return 'en' with no exception.
    """
    try:
        result = detector.detect("")
    except Exception as e:
        pytest.fail(f"Unexpected exception raised: {e}")

    assert result == "en"


def test_whitespace_string(detector):
    """
    M2-TC-04:
    Whitespace-only string should return 'en' with no exception.
    """
    try:
        result = detector.detect("   ")
    except Exception as e:
        pytest.fail(f"Unexpected exception raised: {e}")

    assert result == "en"


def test_mixed_language_prefers_urdu(detector):
    """
    M2-TC-05:
    Mixed Urdu + English with Urdu script should return 'ur'.
    """
    text = "مرحبا hello"
    assert detector.detect(text) == "ur"


def test_pure_urdu(detector):
    """
    M2-TC-06:
    Pure Urdu input should return 'ur'.
    """
    text = "آپ کا شکریہ"
    assert detector.detect(text) == "ur"


def test_performance_500_calls(detector):
    """
    M2-TC-07:
    500 calls should complete under 2 seconds.
    """
    start = time.perf_counter()

    for _ in range(500):
        detector.detect("Hello test message")

    duration = time.perf_counter() - start
    assert duration < 2.0


def test_instantiation():
    """
    M2-TC-08:
    LanguageDetector can be instantiated without arguments.
    """
    detector = LanguageDetector()
    assert isinstance(detector, LanguageDetector)