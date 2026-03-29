"""Offline evaluation, the vectoriser benchmark and the dashboard's API client."""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import requests
from fastapi.testclient import TestClient
from pydantic import SecretStr
from requests.adapters import BaseAdapter

from hybrid_recsys.api.main import create_app
from hybrid_recsys.config import Settings
from hybrid_recsys.data.db import Database
from hybrid_recsys.data.repositories import (
    InteractionRepository,
    OpportunityRepository,
)
from hybrid_recsys.domain import Interaction, Opportunity
from hybrid_recsys.evaluation import offline
from hybrid_recsys.evaluation import vectorizer_benchmark as benchmark
from hybrid_recsys.evaluation.offline import build_ground_truth, evaluate_ranker
from hybrid_recsys.exceptions import InvalidInputError, NoOpportunitiesError
from hybrid_recsys.recommenders.factory import build_hybrid_recommender
from hybrid_recsys.services.model_store import build_snapshot
from hybrid_recsys.ui.dashboard.client import (
    ApiClient,
    ApiConnectionError,
    ApiError,
    ReadyStatus,
    _error_detail,
)

# --- offline evaluation -------------------------------------------------------------------


def test_evaluation_reports_baselines_next_to_the_hybrid(seeded_db: Database) -> None:
    report = offline.run_evaluation(seeded_db, k=3, split="leave_one_out", min_train_interactions=3)

    assert [r.name for r in report.results] == [
        "popularity",
        "content_only",
        "collaborative_only",
        "hybrid(alpha=0.5)",
    ]
    assert report.users_evaluated == 12
    assert all(r.users == 12 for r in report.results)
    assert all(
        0 <= v <= 1 for r in report.results for v in (r.precision, r.recall, r.f1, r.ndcg, r.mrr)
    )

    by_name = {r.name: r for r in report.results}
    assert by_name["hybrid(alpha=0.5)"].ndcg > by_name["popularity"].ndcg


def test_evaluation_is_reproducible_and_serialisable(seeded_db: Database) -> None:
    first = offline.run_evaluation(seeded_db, k=5, split="random", seed=7, min_train_interactions=2)
    second = offline.run_evaluation(
        seeded_db, k=5, split="random", seed=7, min_train_interactions=2
    )
    assert first == second
    assert json.loads(json.dumps(first.to_dict()))["results"][0]["name"] == "popularity"
    assert "Offline evaluation" in first.format()
    assert "test_size=0.2" in first.format()


def test_what_is_evaluated_is_what_is_served(seeded_db: Database) -> None:
    """The evaluation and the API build their models through the same factory."""
    served = build_snapshot(seeded_db).recommender
    evaluated = build_hybrid_recommender(
        opportunities=OpportunityRepository(seeded_db).list_all(),
        interactions=InteractionRepository(seeded_db).list_all(),
        user_profiles={},
    )
    for user_id in (1, 5, 8, 11):
        a = [(h.item_idx, round(h.score, 9)) for h in served.recommend(user_id=user_id, k=5)]
        b = [(h.item_idx, round(h.score, 9)) for h in evaluated.recommend(user_id=user_id, k=5)]
        assert a == b


def test_evaluation_input_errors(empty_db: Database, seeded_db: Database, tmp_path: Path) -> None:
    with pytest.raises(NoOpportunitiesError):
        offline.run_evaluation(empty_db)

    no_interactions = Database(tmp_path / "ni.db")
    OpportunityRepository(no_interactions).upsert(Opportunity(1, "A", "a"))
    with pytest.raises(InvalidInputError, match="No interactions"):
        offline.run_evaluation(no_interactions)

    with pytest.raises(InvalidInputError):
        offline.run_evaluation(seeded_db, k=0)


def test_ranker_metrics_are_averaged_over_users() -> None:
    summary = evaluate_ranker("x", lambda _user: [0, 5, 1, 6, 7], {1: {0, 1}}, 5)
    assert summary.precision == pytest.approx(2 / 5)
    assert summary.recall == 1.0
    assert summary.mrr == 1.0
    ideal = 1 / math.log2(2) + 1 / math.log2(3)
    assert summary.ndcg == pytest.approx((1 / math.log2(2) + 1 / math.log2(4)) / ideal)


def test_ground_truth_only_includes_users_with_history(seeded_db: Database) -> None:
    recommender = build_hybrid_recommender(
        opportunities=OpportunityRepository(seeded_db).list_all(),
        interactions=[Interaction(1, 1)],
        user_profiles={},
    )
    truth = build_ground_truth(
        [Interaction(1, 2), Interaction(2, 3), Interaction(1, 999)], recommender.mappings
    )
    assert truth == {1: {1}}  # user 2 has no history; opportunity 999 is not in the catalogue


def test_evaluation_command(
    seeded_db: Database, capsys: pytest.CaptureFixture[str], empty_db: Database
) -> None:
    assert offline.main(["--db", str(seeded_db.path), "-k", "5", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["k"] == 5

    assert offline.main(["--db", str(seeded_db.path), "--split", "leave_one_out"]) == 0
    assert "hybrid(alpha=0.5)" in capsys.readouterr().out

    assert offline.main(["--db", str(empty_db.path)]) == 1


# --- vectoriser benchmark -------------------------------------------------------------------
def test_benchmark_compares_vectorisers_and_reports_missing_extras(
    seeded_db: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # SBERT "not installed"
    results = benchmark.run_benchmark(seeded_db, k=5, split="leave_one_out")

    assert [r.name for r in results] == ["TF-IDF", "TF-IDF+SVD", "SBERT"]
    tfidf, svd, sbert = results
    assert tfidf.error is None
    assert tfidf.users > 0
    assert tfidf.f1 > 0
    assert svd.error is None
    assert sbert.error is not None
    assert "sentence-transformers" in sbert.error


def test_benchmark_never_recommends_what_the_user_already_has(seeded_db: Database) -> None:
    """Regression (D9b): history items used to fill the top of the list and hide the test items."""
    interactions = InteractionRepository(seeded_db).list_all()
    recommender = build_hybrid_recommender(
        opportunities=OpportunityRepository(seeded_db).list_all(),
        interactions=interactions,
        user_profiles={},
    )
    rank = benchmark._content_only_ranker(recommender, 5)
    columns = recommender.mappings.opportunity_id_to_col
    for user_id in recommender.mappings.user_id_to_row:
        seen = {columns[i.opportunity_id] for i in interactions if i.user_id == user_id}
        assert not set(rank(user_id)) & seen


def test_benchmark_errors_and_report(
    seeded_db: Database, empty_db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(NoOpportunitiesError):
        benchmark.run_benchmark(empty_db)
    with pytest.raises(InvalidInputError):
        benchmark.run_benchmark(seeded_db, k=0)

    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    results = benchmark.run_benchmark(seeded_db, split="leave_one_out")
    path = benchmark.write_report(results, tmp_path / "reports" / "r.html", k=5)
    page = path.read_text(encoding="utf-8")
    assert "Best performing vectorizer:" in page
    assert "Not evaluated" in page
    assert "TF-IDF+SVD" in page


def test_benchmark_report_escapes_everything_dynamic() -> None:
    page = benchmark.render_html_report(
        [benchmark.VectorizerResult("<script>alert(1)</script>", error="<b>x</b>")],
        k=5,
        generated_at=datetime(2024, 1, 1, tzinfo=UTC),
    )
    assert "<script>" not in page
    assert "&lt;script&gt;" in page
    assert "No vectorizer could be evaluated" in page


def test_benchmark_command(
    seeded_db: Database, empty_db: Database, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "cli" / "report.html"
    assert (
        benchmark.main(
            ["--db", str(seeded_db.path), "--split", "leave_one_out", "--output", str(output)]
        )
        == 0
    )
    assert output.is_file()
    assert "Report saved to" in capsys.readouterr().out
    assert benchmark.main(["--db", str(empty_db.path), "--output", str(tmp_path / "x.html")]) == 1


# --- dashboard API client (against the real application, without a network) -----------------
class _InProcessAdapter(BaseAdapter):
    """Lets ``requests`` talk to a FastAPI ``TestClient`` so the client code runs unchanged."""

    def __init__(self, client: TestClient) -> None:
        super().__init__()
        self._client = client

    def send(self, request: requests.PreparedRequest, **_: Any) -> requests.Response:
        reply = self._client.request(
            request.method or "GET",
            request.url or "",
            content=request.body,
            headers=dict(request.headers),
        )
        response = requests.Response()
        response.status_code = reply.status_code
        response._content = reply.content
        response.headers.update(reply.headers)
        response.reason = reply.reason_phrase
        response.url = request.url or ""
        response.request = request
        return response

    def close(self) -> None:
        return None


def _client_for(test_client: TestClient, *, api_key: str | None = None) -> ApiClient:
    session = requests.Session()
    session.mount("http://testserver", _InProcessAdapter(test_client))
    return ApiClient("http://testserver", api_key=api_key, session=session)


def test_client_covers_the_whole_workflow(client: TestClient) -> None:
    api = _client_for(client)
    assert api.readiness() == ReadyStatus(True, False, 20, 53)

    found = api.recommend(query=None, user_id=1, k=3, alpha=0.5, include_reasons=True)
    assert found
    assert {1, 2, 3, 4, 9}.isdisjoint(item.opportunity_id for item in found)
    assert (
        api.recommend(query="python", user_id=None, k=2, alpha=0.5, include_reasons=False)[0].reason
        is None
    )

    api.create_opportunity(
        opportunity_id=60, title="Rust Dev", description="systems rust", skills_required=["rust"],
        category="", location="", opportunity_type="job",
    )  # fmt: skip
    api.create_user(user_id=60, profile_text="rust", skills=["rust"], interests=[], experience="")
    api.record_interaction(user_id=60, opportunity_id=60, event_type="view", weight=1.5)
    assert api.readiness().stale

    assert api.reload() == 21
    assert not api.readiness().stale
    assert (
        api.recommend(query="rust", user_id=None, k=1, alpha=0.5, include_reasons=True)[
            0
        ].opportunity_id
        == 60
    )


def test_client_turns_api_errors_into_readable_messages(client: TestClient) -> None:
    api = _client_for(client)

    with pytest.raises(ApiError) as missing:
        api.record_interaction(user_id=1, opportunity_id=4242, event_type="view", weight=1.0)
    assert missing.value.status_code == 404
    assert "4242" in missing.value.detail

    with pytest.raises(ApiError) as invalid:
        api.record_interaction(user_id=1, opportunity_id=1, event_type="view", weight=0.0)
    assert invalid.value.status_code == 422
    assert "weight" in invalid.value.detail
    assert "{" not in invalid.value.detail

    with pytest.raises(ApiError) as too_many:
        api.recommend(query=None, user_id=None, k=999, alpha=0.5, include_reasons=True)
    assert "k:" in too_many.value.detail


def test_client_sends_the_api_key(settings: Settings) -> None:
    keyed = settings.model_copy(update={"api_key": SecretStr("s3cret")})
    with TestClient(create_app(keyed)) as test_client:
        with pytest.raises(ApiError) as denied:
            _client_for(test_client).create_user(
                user_id=1, profile_text="", skills=[], interests=[], experience=""
            )
        assert denied.value.status_code == 401

        _client_for(test_client, api_key="s3cret").create_user(
            user_id=1, profile_text="", skills=[], interests=[], experience=""
        )


def test_readiness_treats_503_as_an_answer(settings: Settings) -> None:
    empty = settings.model_copy(update={"seed_on_startup": False})
    with TestClient(create_app(empty)) as test_client:
        assert _client_for(test_client).readiness() == ReadyStatus(False, False, 0, 0)


class _FailingSession(requests.Session):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self._error = error

    def request(self, *args: Any, **kwargs: Any) -> requests.Response:
        raise self._error


def test_connection_problems_are_reported_without_a_stack_trace() -> None:
    refused = ApiClient("http://nowhere:1/", session=_FailingSession(requests.ConnectionError()))
    with pytest.raises(ApiConnectionError, match="Cannot connect to the API at http://nowhere:1"):
        refused.readiness()

    slow = ApiClient("http://nowhere:1", timeout=3, session=_FailingSession(requests.Timeout()))
    with pytest.raises(ApiConnectionError, match="did not answer within 3 seconds"):
        slow.readiness()


def test_client_reads_its_configuration_from_settings() -> None:
    settings = Settings(
        _env_file=None, api_base_url="http://h:1/", api_timeout_seconds=4, api_key="k"
    )  # type: ignore[call-arg]
    api = ApiClient.from_settings(settings)
    assert (api.base_url, api.timeout) == ("http://h:1", 4)
    assert api._session.headers["X-API-Key"] == "k"


class _Reply:
    def __init__(self, body: Any = None, text: str = "", reason: str = "Bad") -> None:
        self._body, self.text, self.reason = body, text, reason

    def json(self) -> Any:
        if self._body is None:
            raise ValueError
        return self._body


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (_Reply({"detail": "plain"}), "plain"),
        (
            _Reply({"detail": [{"loc": ["body", "k"], "msg": "too big"}, {"loc": [], "msg": "x"}]}),
            "k: too big; x",
        ),
        (_Reply(None, text="<html>oops</html>"), "<html>oops</html>"),
        (_Reply(None, text="", reason="Teapot"), "Teapot"),
    ],
)
def test_error_detail_extraction(reply: _Reply, expected: str) -> None:
    assert _error_detail(reply) == expected  # type: ignore[arg-type]
