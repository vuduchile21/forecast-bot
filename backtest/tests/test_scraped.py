"""Scraped card resolutions: normalization of every card format, the committed file, and the pull fill-in path."""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from backtest.net import FixtureTransport, Http, Response
from backtest.pull_questions import MetaculusClient, extract_question, pull
from backtest.run_g2 import proxy_baseline, uniform_posted
from backtest.scoring import decide, resolution_value, score
from backtest.scraped import (
    DEFAULT_PATH,
    Scraped,
    ScrapedIndex,
    build,
    normalize_cp,
    normalize_resolution,
    read_csv,
    write_csv,
)

API = "https://www.metaculus.com/api"
NOW = datetime(2026, 12, 17, 12, tzinfo=UTC)


# ---------------------------------------------------------------------------------------------
# Normalization, one case per format seen in the scrapes
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "qtype", "lo", "hi", "want"),
    [
        ("Yes", "binary", None, None, "yes"),
        ("No", "binary", None, None, "no"),
        ("Annulled", "binary", None, None, None),
        ("Annulled", "discrete", -0.5, 3.5, None),
        ("110488", "numeric", 97000.0, 111000.0, "110488"),
        ("7.868", "numeric", 6.5, 8.8, "7.868"),
        ("1,234", "numeric", 1000.0, 2000.0, "1234"),
        ("17.12", "numeric", 10.0, 30.0, "17.12"),
        (">6800 (above upper)", "numeric", 5300.0, 6800.0, "above_upper_bound"),
        ("<-20e9 (below lower)", "numeric", -20e9, -4e9, "below_lower_bound"),
        (">2.5e10 (above upper)", "numeric", 0.0, 2.5e10, "above_upper_bound"),
        ("1.5e10", "numeric", 0.0, 2.5e10, "15000000000"),
        (">150.5k (above upper)", "discrete", -49500.0, 150500.0, "above_upper_bound"),
        ("37.003505M (below lower)", "numeric", 75e6, 150e6, "below_lower_bound"),
        ("<26.95M (below lower)", "discrete", 26.95, 35.05, "below_lower_bound"),
        ("891.821029M", "numeric", 750e6, 1050e6, "891821029"),
        ("181.284k", "numeric", 175e3, 225e3, "181284"),
        ("-22.8625k", "discrete", -50500.0, 150500.0, "-22862.5"),
        ("993.728k", "numeric", 1e6, 1.1e6, "below_lower_bound"),  # under the range, no marker on the card
        ("159.677837M", "numeric", 75e6, 150e6, "above_upper_bound"),
        ("31.5M", "discrete", 26.95, 35.05, "31.5"),  # the suffix is the unit here, not a multiplier
        ("Boston Celtics", "multiple_choice", None, None, "Boston Celtics"),
        ("2 or 3", "multiple_choice", None, None, "2 or 3"),
        (">=7", "multiple_choice", None, None, ">=7"),
        ("0.00", "multiple_choice", None, None, "0.00"),
        ("hidden", "multiple_choice", None, None, None),  # the winner is a hidden "others" option
    ],
)
def test_normalize_resolution(raw, qtype, lo, hi, want):
    assert normalize_resolution(raw, qtype, lo, hi) == want


@pytest.mark.parametrize(
    ("raw", "lo", "hi", "want"),
    [
        ("5907", 5300.0, 6800.0, 5907.0),
        ("-10.9e9", -20e9, -4e9, -10.9e9),
        ("883M", 750e6, 1050e6, 883e6),
        ("30.2M", 26.95, 35.05, 30.2),
        ("<75M", 75e6, 150e6, None),  # censored: not a location
        ("", 0.0, 1.0, None),
        ("Low=38.6;Medium=?", None, None, None),
    ],
)
def test_normalize_cp(raw, lo, hi, want):
    got = normalize_cp(raw, lo, hi)
    assert got == (pytest.approx(want) if want is not None else None)


def test_build_reads_each_layout_and_drops_annulled(tmp_path):
    mb = tmp_path / "mb.csv"
    mb.write_text(
        "id,rnd,kind,title,cp,res,qtype,lo,hi,olo,ohi\n"
        "1,2026-11-16,num,t1,5907,>6800 (above upper),numeric,5300.0,6800.0,True,True\n"
        "2,2026-11-16,bin,t2,,Annulled,,,,,\n"
        "3,2026-11-16,mc,t3,a=?;b=3,a,,,,,\n"
    )
    fall = tmp_path / "fall.csv"
    fall.write_text(
        "id,type,title,sched_resolve,lo,hi,resolution,cp_card,cp_median\n"
        "10,numeric,t10,2026-12-15T00:00:00Z,-20000000000,-4000000000,<-20e9 (below lower),-10.9e9,-10900000000.0\n"
        "11,binary,t11,2026-12-20T00:00:00Z,-,-,No,,\n"
    )
    summer = tmp_path / "summer.csv"
    summer.write_text(
        "id,qid,kind,qtype,title,cp,res,lo,hi,resolve,annulled\n"
        "20,21,num,numeric,t20,883M,891.821029M,750000000.0,1050000000.0,2026-08-18 00:00:00+00:00,False\n"
        "22,23,bin,binary,t22,,Yes,,,2026-09-01 00:00:00+00:00,True\n"
    )
    rows, drops = build(mb, fall, summer)
    by = {(s.tournament, s.post_id): s for s in rows}
    assert set(by) == {
        ("minibench-2026-11-16", 1),
        ("minibench-2026-11-16", 3),
        ("fall-futureeval-2026", 10),
        ("fall-futureeval-2026", 11),
        ("summer-futureeval-2026", 20),
    }
    assert by["minibench-2026-11-16", 1].resolution == "above_upper_bound"
    assert by["minibench-2026-11-16", 1].cp_median == 5907.0
    assert by["minibench-2026-11-16", 3].qtype == "multiple_choice"
    assert by["fall-futureeval-2026", 11].cp_median is None  # binaries carry no CP
    s20 = by["summer-futureeval-2026", 20]
    assert (s20.question_id, s20.resolution, s20.cp_median) == (21, "891821029", 883e6)
    assert s20.scheduled_resolve_time == "2026-08-18T00:00:00Z"
    assert sum(drops.values()) == 2
    out = tmp_path / "out.csv"
    write_csv(rows, out)
    assert read_csv(out) == rows  # round trip


def test_committed_file_is_well_formed():
    rows = read_csv(DEFAULT_PATH)
    assert rows
    with DEFAULT_PATH.open() as fh:
        assert set(next(csv.reader(fh))) >= {"post_id", "question_id", "qtype", "resolution", "cp_median", "source"}
    keys = Counter((s.tournament, s.post_id) for s in rows)
    assert max(keys.values()) == 1
    for s in rows:
        assert s.resolution.lower() not in ("annulled", "ambiguous", "hidden", "")
        assert s.source and s.scrape_date and s.post_id is not None
        if s.qtype == "binary":
            assert s.resolution in ("yes", "no") and s.cp_median is None
        elif s.qtype in ("numeric", "discrete"):
            q = {"type": s.qtype, "resolution": s.resolution, "scaling": {"range_min": -1e30, "range_max": 1e30}}
            if s.range_min is not None and s.range_max is not None:
                q["scaling"] = {"range_min": s.range_min, "range_max": s.range_max}
                if s.resolution not in ("above_upper_bound", "below_lower_bound"):
                    assert s.range_min <= float(s.resolution) <= s.range_max
            assert resolution_value(q) is not None


# ---------------------------------------------------------------------------------------------
# Fill-in path in pull_questions
# ---------------------------------------------------------------------------------------------


def _row(post_id, qtype="numeric", resolution="4.2", cp=4.0, question_id=None, sched=None):
    return Scraped(
        post_id=post_id,
        question_id=question_id,
        tournament="minibench-2026-11-16",
        round="2026-11-16",
        qtype=qtype,
        resolution=resolution,
        cp_median=cp if qtype != "binary" else None,
        range_min=3.0,
        range_max=5.0,
        scheduled_resolve_time=sched,
        source="minibench_cards",
        scrape_date="2026-12-16",
        raw_resolution=resolution,
        title="t",
    )


def _q(
    qid: int,
    qtype: str = "numeric",
    status: str = "closed",
    resolution: str | None = None,
    sched: str | None = "2026-11-28T00:00:00Z",
):
    q = {
        "id": qid,
        "title": f"Q{qid}",
        "type": qtype,
        "status": status,
        "resolution": resolution,
        "open_time": "2026-11-16T15:00:00Z",
        "scheduled_close_time": "2026-11-16T18:00:00Z",
        "scheduled_resolve_time": sched,
        "aggregations": None,  # what the API gives for bot-tournament posts
    }
    if qtype != "binary":
        q.update(scaling={"range_min": 3, "range_max": 5, "zero_point": None}, open_lower_bound=True)
    return q


def test_fill_in_from_scraped_by_post_then_question_id():
    idx = ScrapedIndex([_row(100), _row(None, "binary", "yes", question_id=202)])
    reasons: Counter = Counter()
    rec = extract_question({"id": 100, "question": {}}, _q(101), "mb", scraped=idx, now=NOW, reasons=reasons)
    assert rec is not None
    assert rec["resolution"] == "4.2" and rec["status"] == "resolved" and rec["api_status"] == "closed"
    assert rec["resolution_source"] == "scraped:minibench_cards" and rec["scraped_matched_by"] == "post_id"
    assert rec["cp"] is None and rec["cp_median"] == 4.0
    group = {"id": 200, "group_of_questions": {"questions": []}}
    rec = extract_question(group, _q(202, "binary"), "mb", scraped=idx, now=NOW)
    assert rec is not None and rec["resolution"] == "yes" and rec["scraped_matched_by"] == "question_id"
    assert rec["cp_median"] is None  # binaries get the uniform baseline in run_g2
    # a group post's id never matches by post id
    assert extract_question(group, _q(203), "mb", scraped=ScrapedIndex([_row(200)]), now=NOW) is None


def test_scraped_value_outside_the_api_range_becomes_a_bound():
    rec = extract_question({"id": 100}, _q(101), "mb", scraped=ScrapedIndex([_row(100, resolution="5.5")]), now=NOW)
    assert rec is not None and rec["resolution"] == "above_upper_bound"


@pytest.mark.parametrize(
    ("q", "why"),
    [
        (_q(101, status="open"), "scraped_status_open"),
        (_q(101, sched="2026-12-26T00:00:00Z"), "scraped_resolve_time_not_past"),
        (_q(101, sched=None), "scraped_resolve_time_not_past"),
        (_q(101, "binary"), "scraped_type_mismatch"),
    ],
)
def test_privacy_rule_still_drops(q, why):
    reasons: Counter = Counter()
    assert extract_question({"id": 100}, q, "mb", scraped=ScrapedIndex([_row(100)]), now=NOW, reasons=reasons) is None
    assert reasons == {why: 1}


def test_api_resolution_wins_and_no_scraped_file_keeps_old_behaviour():
    idx = ScrapedIndex([_row(100, resolution="4.9")])
    rec = extract_question({"id": 100}, _q(101, status="resolved", resolution="3.3"), "mb", scraped=idx, now=NOW)
    assert rec is not None and rec["resolution"] == "3.3" and rec["resolution_source"] == "api"
    reasons: Counter = Counter()
    assert extract_question({"id": 100}, _q(101), "mb", reasons=reasons) is None
    assert reasons == {"api_unresolved": 1}


def test_pull_fills_matched_and_reports_unmatched(tmp_path):
    page = {
        "next": None,
        "results": [
            {"id": 100, "title": "matched", "status": "closed", "question": _q(101)},
            {"id": 300, "title": "not scraped", "status": "closed", "question": _q(301)},
            {"id": 400, "title": "still open", "status": "open", "question": _q(401, status="open")},
        ],
    }
    tr = FixtureTransport()
    tr.add(
        f"{API}/posts/?limit=100&offset=0&statuses=resolved&tournaments=minibench-2026-11-16&with_cp=true",
        Response(200, json.dumps(page)),
    )
    http = Http(tr, cache_dir=tmp_path / "c", min_interval=0.0)
    res = pull(
        MetaculusClient(http, "T"), ["minibench-2026-11-16"], probe=False, scraped=ScrapedIndex([_row(100)]), now=NOW
    )
    assert [q["question_id"] for q in res["questions"]] == [101]
    assert res["n_scraped_resolutions"] == 1 and res["scraped_by_tournament"] == {"minibench-2026-11-16": 1}
    # QA5 N-15: the still-open post never reaches extraction (or the cache): only closed/resolved records are kept
    assert res["dropped"] == {"scraped_unmatched": 1}
    assert res["scraped_unmatched"] == [
        {"tournament": "minibench-2026-11-16", "post_id": 300, "question_id": 301},
    ]
    assert "still open" not in json.dumps(res)  # nothing about an unmatched (maybe open) question but its ids


# ---------------------------------------------------------------------------------------------
# Baselines for questions without a CP or template bots
# ---------------------------------------------------------------------------------------------


class _Norm:
    def __init__(self, m, s):
        self.d = stats.norm(m, s)

    def cdf(self, x):
        return self.d.cdf(np.asarray(x, dtype=float))

    def ppf(self, p):
        return self.d.ppf(np.asarray(p, dtype=float))


def _numq(resolution, cp_median=None):
    return {
        "type": "numeric",
        "resolution": resolution,
        "scaling": {"range_min": 0.0, "range_max": 10.0, "zero_point": None},
        "open_lower_bound": True,
        "open_upper_bound": True,
        "cp_median": cp_median,
    }


def test_uniform_baseline_scores_zero():
    assert score({"type": "binary", "resolution": "yes"}, uniform_posted({"type": "binary"}), None) == pytest.approx(0)
    for r in ("3.7", "above_upper_bound", "below_lower_bound"):
        q = _numq(r)
        assert score(q, uniform_posted(q), None) == pytest.approx(0, abs=1e-9)


def test_cp_median_baseline_moves_the_quant_shape():
    dist = _Norm(4.0, 1.0)
    name, f = proxy_baseline(_numq("7.0", cp_median=7.0), dist)
    assert name == "cp_median" and isinstance(f, list) and len(f) == 201
    grid = np.linspace(0, 10, 201)
    assert float(np.interp(0.5, f, grid)) == pytest.approx(7.0, abs=0.1)
    # the CP's location is right here, quant's is not: the proxy outscores quant
    name_q, fq = proxy_baseline(_numq("7.0", cp_median=4.0), dist)  # = quant itself
    assert score(_numq("7.0"), f, None) > score(_numq("7.0"), fq, None)
    assert proxy_baseline(_numq("7.0"), dist)[0] == "uniform"
    assert proxy_baseline({"type": "binary", "cp_median": None}, dist) == ("uniform", 0.5)


def test_verdict_labels_proxy_baselines():
    summ = {
        "n": 20,
        "vs": {"uniform": {"n": 20, "mean_nats": 0.1, "mean_points": 5.0, "ci": {"90": (0.0, 0.2), "95": (0, 0.3)}}},
        "primary": "uniform",
        "n_cal": 0,
        "cov90": float("nan"),
    }
    v = decide(summ, None, g2a_required=False)
    check = v.checks["3_delta_vs_uniform"]
    assert isinstance(check, tuple)
    assert check[0] is True and "PROXY" in check[1]
    assert "3_delta" not in v.checks  # a proxy is a baseline, not "no baseline retrievable"


def test_committed_file_path_is_inside_the_package():
    assert DEFAULT_PATH.parts[-3:] == ("backtest", "data", "scraped_resolutions.csv")
    assert Path(DEFAULT_PATH).is_file()
