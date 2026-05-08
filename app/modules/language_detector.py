import re
import langid
import structlog

from langdetect import (
    detect as langdetect_detect,
    LangDetectException,
)

log = structlog.get_logger()

# Urdu Unicode
URDU_PATTERN = re.compile(
    r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]"
)

# Hindi / Devanagari Unicode
DEVANAGARI_PATTERN = re.compile(
    r"[\u0900-\u097F]"
)

# Roman Urdu words
ROMAN_URDU_WORDS = {
    "mera",
    "meri",
    "mere",
    "main",
    "mein",
    "mujhe",
    "aap",
    "ka",
    "ki",
    "internet",
    "bill",
    "package",
    "nahin",
    "nahi",
    "kar",
    "raha",
    "rahi",
    "hain",
    "hai",
    "kaise",
    "dobara",
    "shukriya",
    "allah",
    "hafiz",
}


class LanguageDetector:

    def detect(
        self,
        text: str,
    ) -> str:

        if not text or not text.strip():
            return "en"

        text = text.strip()

        # ────────────────────────────────────────────────
        # Urdu script
        # ────────────────────────────────────────────────
        matches = URDU_PATTERN.findall(text)

        if matches:

            log.info(
                "lang.detected",
                method="urdu_script",
                result="ur",
                match_count=len(matches),
            )

            return "ur"

        # ────────────────────────────────────────────────
        # Hindi/Devanagari = treat as Urdu
        # because Whisper often converts spoken Urdu
        # into Hindi script
        # ────────────────────────────────────────────────
        dev_matches = DEVANAGARI_PATTERN.findall(text)

        if dev_matches:

            log.info(
                "lang.detected",
                method="devanagari_as_urdu",
                result="ur",
                match_count=len(dev_matches),
            )

            return "ur"

        lower = text.lower()

        # ────────────────────────────────────────────────
        # Roman Urdu detection
        # ────────────────────────────────────────────────
        roman_hits = [
            w
            for w in lower.split()
            if w in ROMAN_URDU_WORDS
        ]

        if len(roman_hits) >= 2:

            log.info(
                "lang.detected",
                method="roman_urdu",
                result="ur",
                matched=roman_hits,
            )

            return "ur"

        # ────────────────────────────────────────────────
        # Statistical fallback
        # ────────────────────────────────────────────────
        votes = {
            "ur": 0,
            "en": 0,
        }

        try:

            lang, _ = langid.classify(text)

            if lang in ("ur", "en"):
                votes[lang] += 1

        except Exception:
            pass

        try:

            lang = langdetect_detect(text)

            if lang in ("ur", "en"):
                votes[lang] += 1

        except LangDetectException:
            pass

        winner = (
            "ur"
            if votes["ur"] > votes["en"]
            else "en"
        )

        log.info(
            "lang.detected",
            method="statistical_vote",
            result=winner,
            votes=votes,
        )

        return winner