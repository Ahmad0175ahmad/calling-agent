# app/modules/dialog_manager.py

from dataclasses import dataclass, field
from enum import Enum
import structlog

logger = structlog.get_logger()


class DialogState(str, Enum):
    GREETING = "greeting"
    RESOLVING = "resolving"
    CONFIRMING = "confirming"
    ESCALATING = "escalating"
    CLOSING = "closing"


@dataclass
class CallSession:
    call_sid: str
    language: str = "en"
    state: DialogState = DialogState.GREETING
    turn_count: int = 0
    unresolved_turns: int = 0
    history: list[dict] = field(default_factory=list)


class DialogManager:
    MAX_UNRESOLVED: int = 3

    def __init__(self):
        self._sessions: dict[str, CallSession] = {}

    def get_or_create(self, call_sid: str) -> CallSession:
        if call_sid not in self._sessions:
            self._sessions[call_sid] = CallSession(call_sid=call_sid)
        return self._sessions[call_sid]

    def decide_action(self, session: CallSession, intent: str) -> str:
        # 1. Always increment turn count first
        session.turn_count += 1

        # 2. Human request → escalate
        if intent == "human_request":
            session.state = DialogState.ESCALATING
            action = "escalate"

        # 3. Goodbye → close
        elif intent == "goodbye":
            session.state = DialogState.CLOSING
            action = "close"

        # 4. Auto-escalation
        elif session.unresolved_turns >= self.MAX_UNRESOLVED:
            session.state = DialogState.ESCALATING
            logger.warning(
                "dialog.auto_escalate",
                call_sid=session.call_sid,
                unresolved_turns=session.unresolved_turns,
            )
            action = "escalate"

        # 5. Default → resolve
        else:
            session.state = DialogState.RESOLVING
            action = "resolve"

        # Log action
        logger.info(
            "dialog.action",
            call_sid=session.call_sid,
            intent=intent,
            action=action,
            turn_count=session.turn_count,
        )

        return action

    def mark_unresolved(self, session: CallSession) -> None:
        session.unresolved_turns += 1
        logger.warning(
            "dialog.unresolved_increment",
            call_sid=session.call_sid,
            unresolved_turns=session.unresolved_turns,
        )