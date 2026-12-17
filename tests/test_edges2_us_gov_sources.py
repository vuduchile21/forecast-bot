"""edges-2 item 5: Congress.gov and Federal Register research providers, fully mocked.

Pins each provider's router (fires on its family, refuses look-alikes), the request shapes, the rendered
dated record, the key handling (header only, skipped with one value-free log line without it), the
benchmarking guard, the safe-log-filter line, and the orchestrator / tier-plan wiring.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from datetime import date
from pathlib import Path
from typing import Any, cast

import pytest

from metaculus_bot.research import us_gov_sources
from metaculus_bot.research.orchestrator import ResearchOrchestrator
from metaculus_bot.research.section_format import PROVIDER_SECTION_HEADERS
from metaculus_bot.research.tier_plan import PROVIDER_CONGRESS, PROVIDER_FEDERAL_REGISTER, research_plan_scope
from metaculus_bot.research.us_gov_sources import (
    CONGRESS_API_KEY_ENV,
    US_GOV_SOURCES_ENABLED_ENV,
    CongressQuery,
    FederalRegisterQuery,
    GovFetchError,
    classify_congress,
    classify_federal_register,
    congress_gov_provider,
    current_congress,
    federal_register_provider,
    gather_congress,
    gather_federal_register,
)
from metaculus_bot.tier_profiles import TIER_PROFILES, Tier
from tests.conftest import make_mock_binary_question

TODAY = date(2026, 12, 17)
REPO = Path(__file__).resolve().parents[1]


class FakeHttp:
    """Records every call; answers by URL suffix."""

    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.calls: list[tuple[str, Any]] = []

    async def get_json(self, url: str, params: Any = None) -> Any:
        self.calls.append((url, params))
        for suffix, answer in self.routes.items():
            if url.endswith(suffix):
                if isinstance(answer, Exception):
                    raise answer
                return answer
        raise GovFetchError("HTTP 404")


BILL = {
    "bill": {
        "title": "Example Act of 2026",
        "introducedDate": "2026-03-02",
        "latestAction": {
            "actionDate": "2026-12-10",
            "text": "Passed Senate with an amendment by Yea-Nay Vote. 61 - 38.",
        },
    }
}
ACTIONS = {
    "actions": [
        {"actionDate": "2026-03-02", "text": "Introduced in House"},
        {"actionDate": "2026-12-10", "text": "Passed Senate with an amendment"},
        {"actionDate": "2026-06-15", "text": "Passed/agreed to in House"},
    ]
}


class TestCongressRouter:
    @pytest.mark.parametrize(
        ("title", "bills"),
        [
            ("Will H.R. 1234 pass the House before January 1, 2027?", (("hr", 1234),)),
            ("Will S. 2296 become law in 2026?", (("s", 2296),)),
            ("Will H.J.Res. 7 be signed by the President?", (("hjres", 7),)),
            ("Will S.Con.Res. 12 pass?", (("sconres", 12),)),
            ("Will HR 1 or H.R. 1 be enacted?", (("hr", 1),)),
        ],
    )
    def test_bills(self, title: str, bills: tuple[tuple[str, int], ...]) -> None:
        q = classify_congress(title, today=TODAY)
        assert q is not None
        assert q.bills == bills
        assert q.congress == 119

    @pytest.mark.parametrize(
        ("title", "nominee"),
        [
            ("Will the Senate confirm Jane Q. Doe as Secretary of Labor by March 1, 2027?", "Jane Q. Doe"),
            ("Will John Smith be confirmed by the Senate as ambassador to Japan?", "John Smith"),
        ],
    )
    def test_nominations(self, title: str, nominee: str) -> None:
        q = classify_congress(title, today=TODAY)
        assert q is not None
        assert q.nominee == nominee

    @pytest.mark.parametrize(
        "title",
        [
            "Will the U.S. GDP grow 5% in 2026?",
            "Will the S&P 500 close above 7000?",
            "Will Congress pass a budget?",  # no bill number: nothing to look up by number
            "Will Trump confirm a ceasefire?",  # a 'confirm' with no Senate and no name
            "What will the score be in game 5?",
        ],
    )
    def test_refuses(self, title: str) -> None:
        assert classify_congress(title, today=TODAY) is None

    def test_bare_s_needs_a_legislative_word(self) -> None:
        """Test of the test: the same 'S. 5' is a bill only beside a legislative word."""
        assert classify_congress("Will Section S. 5 of the manual change?", today=TODAY) is None
        assert classify_congress("Will the Senate pass S. 5?", today=TODAY) is not None

    def test_current_congress(self) -> None:
        assert current_congress(date(2026, 12, 17)) == 119
        assert current_congress(date(2027, 1, 2)) == 119
        assert current_congress(date(2027, 1, 3)) == 120
        assert current_congress(date(2025, 1, 3)) == 119


class TestFederalRegisterRouter:
    def test_eo_count_question_gets_a_window(self) -> None:
        q = classify_federal_register("How many executive orders will Trump sign in January 2027?")
        assert q == FederalRegisterQuery(kind="executive_order", terms="", count_since=date(2027, 1, 1))
        q = classify_federal_register("How many executive orders will be signed between December 1, 2026 and Jan 31?")
        assert q is not None
        assert q.count_since == date(2026, 12, 1)

    def test_topic_terms_drop_kind_and_date_words(self) -> None:
        q = classify_federal_register("Will Trump sign an executive order on AI chips before Feb 1, 2027?")
        assert q == FederalRegisterQuery(kind="executive_order", terms="AI chips")
        q = classify_federal_register("Will the EPA publish a final rule on PFAS by June 2027?")
        assert q == FederalRegisterQuery(kind="rule", terms="EPA PFAS")
        q = classify_federal_register("Will Trump issue a proclamation on steel tariffs?")
        assert q == FederalRegisterQuery(kind="presidential", terms="steel tariffs")

    def test_rule_in_the_criteria(self) -> None:
        q = classify_federal_register("Will the FDA ban menthol?", "Resolves Yes if a final rule is published.")
        assert q is not None
        assert q.kind == "rule"

    @pytest.mark.parametrize("title", ["Will it rain in Boston?", "Will the Fed cut rates in March?"])
    def test_refuses(self, title: str) -> None:
        assert classify_federal_register(title) is None


class TestGather:
    async def test_bill_record_is_dated_newest_first(self) -> None:
        http = FakeHttp({"/bill/119/hr/1234": BILL, "/bill/119/hr/1234/actions": ACTIONS})
        out = await gather_congress(CongressQuery(congress=119, bills=(("hr", 1234),)), http)
        assert "HR 1234 (119th Congress)" in out
        assert "Example Act of 2026" in out
        lines = [line for line in out.splitlines() if line.strip().startswith("- 2026-")]
        assert [line.strip()[2:12] for line in lines] == ["2026-12-10", "2026-06-15", "2026-03-02"]

    async def test_failed_bill_lookup_is_an_empty_section(self) -> None:
        http = FakeHttp({})
        assert await gather_congress(CongressQuery(congress=119, bills=(("hr", 1),)), http) == ""

    async def test_nomination_matched_by_every_name_token(self) -> None:
        listing = {
            "nominations": [
                {"number": 101, "description": "Jane Roe, of Ohio, to be Ambassador"},  # shares one token only
                {
                    "number": 202,
                    "description": "Jane Q. Doe, of Texas, to be Secretary of Labor",
                    "receivedDate": "2026-11-01",
                    "latestAction": {"actionDate": "2026-12-05", "text": "Committee on HELP. Hearings held."},
                },
            ]
        }
        http = FakeHttp(
            {
                "/nomination/119": listing,
                "/nomination/119/202/actions": {"actions": [{"actionDate": "2026-12-05", "text": "Hearings held."}]},
            }
        )
        out = await gather_congress(CongressQuery(congress=119, nominee="Jane Q. Doe"), http)
        assert "PN202" in out
        assert "PN101" not in out
        assert "2026-12-05" in out

    async def test_eo_count_and_list(self) -> None:
        http = FakeHttp(
            {
                "documents.json": {
                    "count": 7,
                    "results": [
                        {
                            "title": "Ensuring X",
                            "type": "Presidential Document",
                            "executive_order_number": 14400,
                            "signing_date": "2027-01-10",
                            "publication_date": "2027-01-14",
                            "html_url": "https://www.federalregister.gov/d/2027-00001",
                        }
                    ],
                }
            }
        )
        q = FederalRegisterQuery(kind="executive_order", terms="", count_since=date(2027, 1, 1))
        out = await gather_federal_register(q, http)
        assert "since 2027-01-01 and published so far: 7" in out
        assert "EO 14400, signed 2027-01-10" in out
        count_params = dict(http.calls[0][1])
        assert count_params["conditions[signing_date][gte]"] == "2027-01-01"
        assert count_params["conditions[presidential_document_type][]"] == "executive_order"

    async def test_rule_query_asks_for_rules_and_proposed_rules(self) -> None:
        http = FakeHttp({"documents.json": {"count": 0, "results": []}})
        out = await gather_federal_register(FederalRegisterQuery(kind="rule", terms="EPA PFAS"), http)
        assert out == ""
        types = [v for k, v in http.calls[0][1] if k == "conditions[type][]"]
        assert types == ["RULE", "PRORULE"]


class TestProviders:
    async def test_congress_skips_without_a_key_with_one_value_free_line(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO, logger="metaculus_bot")
        monkeypatch.delenv(CONGRESS_API_KEY_ENV, raising=False)
        q = make_mock_binary_question(qid=77)
        q.question_text = "Will H.R. 1234 pass the House?"
        q.resolution_criteria = ""

        def boom(**_: Any) -> Any:
            raise AssertionError("no session without a key")

        monkeypatch.setattr(us_gov_sources, "build_session", boom)
        assert await congress_gov_provider()(q) == ""
        lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("US_GOV_SOURCE:")]
        assert lines == ["US_GOV_SOURCE: question=77 provider=congress_gov status=skipped reason=no_key"]

    async def test_congress_sends_the_key_in_a_header_not_the_url(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(CONGRESS_API_KEY_ENV, "SECRET-KEY")
        seen: dict[str, Any] = {}

        class FakeSession:
            async def __aenter__(self) -> FakeSession:
                return self

            async def __aexit__(self, *_: Any) -> None:
                return None

        def fake_build_session(**kwargs: Any) -> FakeSession:
            seen.update(kwargs)
            return FakeSession()

        async def fake_gather(q: CongressQuery, http: Any) -> str:
            seen["query"] = q
            return "BLOCK"

        monkeypatch.setattr(us_gov_sources, "build_session", fake_build_session)
        monkeypatch.setattr(us_gov_sources, "gather_congress", fake_gather)
        q = make_mock_binary_question()
        q.question_text = "Will H.R. 1234 pass the House?"
        q.resolution_criteria = ""
        assert await congress_gov_provider()(q) == "BLOCK"
        assert seen["headers"]["X-Api-Key"] == "SECRET-KEY"
        assert "SECRET-KEY" not in us_gov_sources.CONGRESS_API_BASE

    async def test_benchmarking_and_off_family_render_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(CONGRESS_API_KEY_ENV, "k")
        q = make_mock_binary_question()
        q.question_text = "Will H.R. 1234 pass the House?"
        q.resolution_criteria = ""
        assert await congress_gov_provider(is_benchmarking=True)(q) == ""
        q.question_text = "How many executive orders will Trump sign in January 2027?"
        assert await federal_register_provider(is_benchmarking=True)(q) == ""
        q.question_text = "Will it rain?"
        assert await federal_register_provider()(q) == ""
        assert await congress_gov_provider()(q) == ""

    async def test_federal_register_error_is_empty_not_raised(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def failing(q: FederalRegisterQuery, http: Any) -> str:
            raise GovFetchError("HTTP 503")

        class FakeSession:
            async def __aenter__(self) -> FakeSession:
                return self

            async def __aexit__(self, *_: Any) -> None:
                return None

        monkeypatch.setattr(us_gov_sources, "build_session", lambda **_: FakeSession())
        monkeypatch.setattr(us_gov_sources, "gather_federal_register", failing)
        q = make_mock_binary_question()
        q.question_text = "Will Trump sign an executive order on AI chips?"
        q.resolution_criteria = ""
        assert await federal_register_provider()(q) == ""


class TestWiring:
    def test_orchestrator_runs_both_only_when_enabled_and_allowed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        orch = ResearchOrchestrator(default_llm=cast(Any, None), summarizer_llm=cast(Any, None))
        names = lambda: [n for _, n in orch._select_research_providers()]  # noqa: E731
        monkeypatch.delenv(US_GOV_SOURCES_ENABLED_ENV, raising=False)
        assert "congress_gov" not in names()
        monkeypatch.setenv(US_GOV_SOURCES_ENABLED_ENV, "true")
        assert {"congress_gov", "federal_register"} <= set(names())
        for tier in (Tier.FULL, Tier.LEAN, Tier.MINIMAL):
            assert {PROVIDER_CONGRESS, PROVIDER_FEDERAL_REGISTER} <= TIER_PROFILES[tier].research.providers
            with research_plan_scope(TIER_PROFILES[tier].research):
                assert {"congress_gov", "federal_register"} <= set(names())
        with research_plan_scope(TIER_PROFILES[Tier.FLOOR].research):
            assert not {"congress_gov", "federal_register"} & set(names())

    def test_section_headers(self) -> None:
        assert PROVIDER_SECTION_HEADERS["congress_gov"] == us_gov_sources.CONGRESS_SECTION_HEADER
        assert PROVIDER_SECTION_HEADERS["federal_register"] == us_gov_sources.FEDERAL_REGISTER_SECTION_HEADER

    def test_safe_log_filter_passes_the_line_and_drops_a_planted_key(self) -> None:
        spec = importlib.util.spec_from_file_location("safe_log_filter_e2", REPO / ".github/scripts/safe_log_filter.py")
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules["safe_log_filter_e2"] = module
        spec.loader.exec_module(module)
        prefix = "2026-12-17 01:02:03,456 - metaculus_bot.research.us_gov_sources - INFO - "
        kept = "US_GOV_SOURCE: question=77 provider=congress_gov status=skipped reason=no_key"
        planted = "US_GOV_SOURCE: question=77 provider=congress_gov status=ok reason=key=SECRET-KEY"
        assert list(module.safe_lines([prefix + kept, prefix + planted])) == [kept]
