"""QA1-15 / QA5 N-17: before any comment retry, the bot's own comments are read to see whether it is already there.

Both comment paths talk real HTTP to a loopback fake Metaculus: the in-run publish (ft's real report body through
the hardened ``post_question_comment``) and the loop's repair pass (``_post_comment``). A 429 is the only failure
either retries, and only after the check says the comment is absent.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from forecasting_tools.helpers.metaculus_client import MetaculusClient

from metaculus_bot import publish_hardening
from tests.fake_metaculus import FakeMetaculus, poll
from tests.fake_metaculus import fake_metaculus as fake_metaculus  # fixture re-export
from tests.test_m1_hardening import _binary_report
from tests.test_m1_hardening import hardened_publish as hardened_publish  # fixture re-export

POST, QID, BOT = 11001, 1001, 316812


@pytest.fixture
def live(hardened_publish: Path, fake_metaculus: FakeMetaculus, monkeypatch: pytest.MonkeyPatch) -> FakeMetaculus:
    monkeypatch.setenv("METACULUS_BOT_USER_ID", str(BOT))
    return fake_metaculus


async def _publish(fake: FakeMetaculus) -> None:
    await _binary_report(0.4).publish_report_to_metaculus(MetaculusClient(base_url=fake.base, token="t"))


async def test_in_run_a_429_whose_comment_landed_is_not_sent_again(live: FakeMetaculus) -> None:
    live.comment_answers = [(429, True)]  # the server stored it and still answered 429
    await _publish(live)
    assert live.comment_posts() == 1
    assert len(live.comments) == 1
    assert publish_hardening.comments_queued() == 0


async def test_in_run_a_429_that_stored_nothing_is_retried_once_checked(live: FakeMetaculus) -> None:
    live.comment_answers = [(429, False)]
    await _publish(live)
    assert live.comment_posts() == 2
    assert len(live.comments) == 1
    assert ("GET", "/comments/") in live.calls, "the retry came after a read of the bot's own comments"
    assert live.calls.index(("GET", "/comments/")) < len(live.calls) - 1


async def test_in_run_an_unreadable_comment_state_is_left_to_the_queue(
    live: FakeMetaculus, hardened_publish: Path
) -> None:
    live.comment_answers = [(429, False)]
    live.fail_get = {"/comments/"}
    await _publish(live)
    assert live.comment_posts() == 1
    assert publish_hardening.comments_queued() == 1
    assert (hardened_publish / f"{POST}_{QID}.md").exists()


async def test_in_run_no_bot_id_means_no_retry(live: FakeMetaculus, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("METACULUS_BOT_USER_ID")
    live.comment_answers = [(429, False)]
    await _publish(live)
    assert live.comment_posts() == 1


def test_repair_a_429_whose_comment_landed_is_not_sent_again(fake_metaculus: FakeMetaculus) -> None:
    fake_metaculus.comment_answers = [(429, True)]
    poll._post_comment("t", POST, "text <!-- QUESTION_ID=1001 -->", question_id=QID, group=True, bot_user_id=BOT)
    assert fake_metaculus.comment_posts() == 1


def test_repair_a_429_that_stored_nothing_is_retried_after_the_check(fake_metaculus: FakeMetaculus) -> None:
    fake_metaculus.comment_answers = [(429, False)]
    poll._post_comment("t", POST, "text <!-- QUESTION_ID=1001 -->", question_id=QID, group=True, bot_user_id=BOT)
    assert fake_metaculus.comment_posts() == 2
    posts = [i for i, c in enumerate(fake_metaculus.calls) if c == ("POST", "/comments/create/")]
    assert ("GET", "/comments/") in fake_metaculus.calls[posts[0] : posts[1]]


def test_repair_a_failed_check_sends_nothing_more(fake_metaculus: FakeMetaculus) -> None:
    fake_metaculus.comment_answers = [(429, False)]
    fake_metaculus.fail_get = {"/comments/"}
    with pytest.raises(Exception):  # noqa: B017, PT011 - any failure of the check: unknown, nothing more is sent
        poll._post_comment("t", POST, "x", question_id=QID, group=False, bot_user_id=BOT)
    assert fake_metaculus.comment_posts() == 1


def test_repair_a_502_is_never_retried(fake_metaculus: FakeMetaculus) -> None:
    fake_metaculus.comment_answers = [(502, True)]
    with pytest.raises(poll.urllib.error.HTTPError):
        poll._post_comment("t", POST, "x", question_id=QID, group=False, bot_user_id=BOT)
    assert fake_metaculus.comment_posts() == 1
