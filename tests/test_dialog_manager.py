import pytest

from app.modules.dialog_manager import DialogManager, DialogState


@pytest.fixture
def dm():
    return DialogManager()


@pytest.fixture
def session(dm):
    return dm.get_or_create("test-call-123")


# M5-TC-01
def test_new_session_resolve(dm, session):
    action = dm.decide_action(session, "billing_query")

    assert action == "resolve"
    assert session.state == DialogState.RESOLVING
    assert session.turn_count == 1


# M5-TC-02
def test_human_request_escalates(dm, session):
    action = dm.decide_action(session, "human_request")

    assert action == "escalate"
    assert session.state == DialogState.ESCALATING


# M5-TC-03
def test_goodbye_closes(dm, session):
    action = dm.decide_action(session, "goodbye")

    assert action == "close"
    assert session.state == DialogState.CLOSING


# M5-TC-04
def test_auto_escalation(dm, session):
    session.unresolved_turns = 3

    action = dm.decide_action(session, "billing_query")

    assert action == "escalate"
    assert session.state == DialogState.ESCALATING


# M5-TC-05
def test_same_call_sid_returns_same_object(dm):
    s1 = dm.get_or_create("call-abc")
    s2 = dm.get_or_create("call-abc")

    assert id(s1) == id(s2)


# M5-TC-06
def test_different_call_sids_return_different_objects(dm):
    s1 = dm.get_or_create("call-001")
    s2 = dm.get_or_create("call-002")

    assert id(s1) != id(s2)


# M5-TC-07
def test_turn_count_increments(dm, session):
    for _ in range(5):
        dm.decide_action(session, "billing_query")

    assert session.turn_count == 5


# M5-TC-08
def test_mark_unresolved(dm, session):
    dm.mark_unresolved(session)
    assert session.unresolved_turns == 1

    dm.mark_unresolved(session)
    assert session.unresolved_turns == 2


# M5-TC-09
def test_sessions_are_isolated(dm):
    # Create and modify 100 sessions
    for i in range(100):
        dm.get_or_create(f"call-{i}").language = f"lang-{i}"

    # Verify isolation
    for i in range(100):
        session = dm.get_or_create(f"call-{i}")
        assert session.language == f"lang-{i}"


# M5-TC-10
def test_new_session_defaults(dm):
    s = dm.get_or_create("new-call")

    assert s.language == "en"
    assert s.state == DialogState.GREETING
    assert s.turn_count == 0
    assert s.unresolved_turns == 0
    assert s.history == []