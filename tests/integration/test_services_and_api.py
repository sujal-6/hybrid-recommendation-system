"""Model store, recommendation service and the HTTP API (through the real application)."""

from __future__ import annotations

import io
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from hybrid_recsys.api.errors import REQUEST_ID_HEADER
from hybrid_recsys.api.main import create_app
from hybrid_recsys.config import Settings
from hybrid_recsys.data.db import Database
from hybrid_recsys.domain import Interaction, Opportunity, RecommendationReason, UserProfile
from hybrid_recsys.exceptions import NoOpportunitiesError, NotFoundError
from hybrid_recsys.logging_config import request_id_var
from hybrid_recsys.services.model_store import ModelSnapshot, ModelStore
from hybrid_recsys.services.recommendation import RecommendationService

REASONS = {reason.value for reason in RecommendationReason}


# --- model store -----------------------------------------------------------------------------
def _snapshot() -> ModelSnapshot:
    return ModelSnapshot((), None, datetime.now(UTC), 0)  # type: ignore[arg-type]


def test_concurrent_first_requests_share_a_single_build() -> None:
    calls: list[int] = []

    def slow_builder() -> ModelSnapshot:
        calls.append(1)
        time.sleep(0.2)
        return _snapshot()

    store = ModelStore(slow_builder)
    results: list[ModelSnapshot] = []
    threads = [threading.Thread(target=lambda: results.append(store.get())) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(calls) == 1
    assert len({id(result) for result in results}) == 1


def test_a_failed_rebuild_keeps_the_previous_snapshot() -> None:
    failing = False

    def builder() -> ModelSnapshot:
        if failing:
            raise NoOpportunitiesError
        return _snapshot()

    store = ModelStore(builder)
    first = store.get()

    failing = True
    with pytest.raises(NoOpportunitiesError):
        store.rebuild()
    assert store.snapshot is first
    assert store.status().ready


def test_status_tracks_writes_including_ones_that_land_during_a_build() -> None:
    write_during_build = False
    holder: list[ModelStore] = []

    def builder() -> ModelSnapshot:
        if write_during_build:
            holder[0].mark_stale()
        return _snapshot()

    store = ModelStore(builder)
    holder.append(store)
    assert not store.status().ready
    store.get()
    assert not store.status().stale

    store.mark_stale()
    assert store.status().stale
    store.rebuild()
    assert not store.status().stale

    write_during_build = True
    store.rebuild()
    assert store.status().stale  # the write is not in the snapshot that was just built


# --- recommendation service -------------------------------------------------------------------
def test_service_seeds_builds_lazily_and_recommends(service: RecommendationService) -> None:
    assert not service.status().ready
    recommendations = service.recommend(user_id=1, k=3)

    status = service.status()
    assert (status.ready, status.opportunities, status.interactions) == (True, 20, 53)
    assert recommendations
    assert {1, 2, 3, 4, 9}.isdisjoint(r.opportunity.opportunity_id for r in recommendations)
    assert all(r.reason in RecommendationReason for r in recommendations if r.reason)


def test_writes_mark_the_models_stale_until_reload(service: RecommendationService) -> None:
    service.recommend(k=1)
    service.upsert_opportunity(
        Opportunity(99, "Rust Developer", "systems programming in rust", ("rust",))
    )
    service.upsert_user(UserProfile(77, profile_text="rust systems programming"))
    service.record_interaction(Interaction(77, 99))
    assert service.status().stale

    ids_before = {r.opportunity.opportunity_id for r in service.recommend(query="rust", k=20)}
    assert 99 not in ids_before

    service.reload()
    assert not service.status().stale
    assert service.recommend(query="rust", k=1)[0].opportunity.opportunity_id == 99


def test_service_errors_are_domain_errors(service: RecommendationService, tmp_path: Any) -> None:
    with pytest.raises(NotFoundError):
        service.record_interaction(Interaction(1, 4242))
    with pytest.raises(NoOpportunitiesError):
        RecommendationService(Database(tmp_path / "empty.db")).recommend(k=1)


def test_seeding_can_be_switched_off(settings: Settings) -> None:
    off = RecommendationService.from_settings(
        settings.model_copy(update={"seed_on_startup": False})
    )
    with pytest.raises(NoOpportunitiesError):
        off.recommend(k=1)


# --- API: health and readiness ---------------------------------------------------------------
def test_health_endpoints_and_readiness(client: TestClient) -> None:
    assert client.get("/").json() == {"status": "OK", "message": "Recommender API is running"}
    assert client.get("/healthz").json()["status"] == "OK"

    ready = client.get("/readyz")
    assert ready.status_code == 200
    body = ready.json()
    assert (body["ready"], body["stale"], body["opportunities"], body["interactions"]) == (
        True,
        False,
        20,
        53,
    )


def test_an_empty_database_starts_but_is_not_ready_until_data_is_added_and_reloaded(
    settings: Settings,
) -> None:
    empty = settings.model_copy(update={"seed_on_startup": False})
    with TestClient(create_app(empty)) as client:
        assert client.get("/healthz").status_code == 200  # liveness is unaffected
        assert client.get("/readyz").status_code == 503
        response = client.post("/recommend", json={"k": 1})
        assert response.status_code == 503
        assert "No opportunities" in response.json()["detail"]
        assert client.post("/reload").status_code == 503

        added = client.post(
            "/opportunities", json={"opportunity_id": 1, "title": "Only", "description": "one"}
        )
        assert added.status_code == 200
        assert client.post("/reload").status_code == 200
        assert client.get("/readyz").status_code == 200
        assert (
            client.post("/recommend", json={"query": "one", "k": 1}).json()["results"][0][
                "opportunity_id"
            ]
            == 1
        )


# --- API: recommendations -----------------------------------------------------------------
def test_recommendation_response_shape_and_exclusion_of_seen_items(client: TestClient) -> None:
    response = client.post("/v1/recommend", json={"user_id": 5, "k": 4, "alpha": 0.6})
    assert response.status_code == 200
    results = response.json()["results"]
    assert 0 < len(results) <= 4
    assert set(results[0]) == {"opportunity_id", "title", "description", "score", "reason"}
    assert {6, 7, 8, 9}.isdisjoint(item["opportunity_id"] for item in results)  # user 5 saw these
    assert all(item["reason"] in REASONS for item in results)


def test_original_unversioned_paths_give_identical_answers(client: TestClient) -> None:
    payload = {"user_id": 2, "k": 3, "alpha": 0.4}
    assert (
        client.post("/recommend", json=payload).json()
        == client.post("/v1/recommend", json=payload).json()
    )


def test_queries_users_and_explanations(client: TestClient) -> None:
    by_query = client.post("/recommend", json={"query": "sql dashboards", "k": 3}).json()["results"]
    assert by_query[0]["reason"] == RecommendationReason.CONTENT.value
    assert "Analyst" in by_query[0]["title"] or "Intelligence" in by_query[0]["title"]

    assert (
        client.post(
            "/recommend", json={"query": "python", "k": 2, "include_reasons": False}
        ).json()["results"][0]["reason"]
        is None
    )
    assert (
        client.post("/recommend", json={"k": 2}).json()["results"][0]["reason"]
        == RecommendationReason.POPULAR.value
    )


@pytest.mark.parametrize(
    "payload", [{"k": 0}, {"k": 51}, {"alpha": -0.1}, {"alpha": 1.5}, {"query": "x" * 2001}]
)
def test_out_of_range_recommendation_inputs_are_rejected(
    client: TestClient, payload: dict[str, Any]
) -> None:
    assert client.post("/recommend", json=payload).status_code == 422


# --- API: writing data ----------------------------------------------------------------------
def test_writes_become_visible_after_reload(client: TestClient) -> None:
    opportunity = {
        "opportunity_id": 50,
        "title": "Rust Dev",
        "description": "systems rust",
        "skills_required": ["rust"],
    }
    created = client.post("/opportunities", json=opportunity).json()
    assert created["status"] == "OK"
    assert created["opportunity_id"] == 50
    assert "POST /reload" in created["note"]
    assert client.post("/users", json={"user_id": 90, "profile_text": "rust systems"}).json() == {
        "status": "OK",
        "user_id": 90,
    }
    assert (
        client.post("/interactions", json={"user_id": 90, "opportunity_id": 50}).json()["status"]
        == "OK"
    )
    assert client.get("/readyz").json()["stale"] is True

    reloaded = client.post("/reload").json()
    assert (reloaded["status"], reloaded["opportunities"]) == ("OK", 21)
    ready = client.get("/readyz").json()
    assert (ready["stale"], ready["opportunities"], ready["interactions"]) == (False, 21, 54)
    assert (
        client.post("/v1/recommend", json={"query": "rust", "k": 1}).json()["results"][0][
            "opportunity_id"
        ]
        == 50
    )


def test_invalid_writes_are_reported_precisely(client: TestClient) -> None:
    unknown = client.post("/interactions", json={"user_id": 1, "opportunity_id": 4242})
    assert unknown.status_code == 404
    assert "4242" in unknown.json()["detail"]

    assert (
        client.post(
            "/v1/interactions", json={"user_id": 1, "opportunity_id": 1, "weight": 0}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/interactions", json={"user_id": 1, "opportunity_id": 1, "event_type": "bogus"}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/opportunities", json={"opportunity_id": 6, "title": "", "description": "x"}
        ).status_code
        == 422
    )


def test_documentation_lists_only_the_versioned_routes(client: TestClient) -> None:
    paths = set(client.get("/openapi.json").json()["paths"])
    assert paths == {
        "/", "/healthz", "/readyz",
        "/v1/recommend", "/v1/users", "/v1/opportunities", "/v1/interactions", "/v1/reload",
    }  # fmt: skip
    assert client.get("/docs").status_code == 200


# --- API: authentication -----------------------------------------------------------------
@pytest.fixture
def protected_client(settings: Settings) -> Any:
    keyed = settings.model_copy(update={"api_key": SecretStr("s3cret")})
    with TestClient(create_app(keyed)) as test_client:
        yield test_client


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/users", {"user_id": 1}),
        ("/v1/users", {"user_id": 1}),
        ("/opportunities", {"opportunity_id": 70, "title": "t", "description": "d"}),
        ("/interactions", {"user_id": 1, "opportunity_id": 1}),
        ("/reload", None),
        ("/v1/reload", None),
    ],
)
def test_write_endpoints_require_the_key_when_one_is_configured(
    protected_client: TestClient, path: str, body: dict[str, Any] | None
) -> None:
    assert protected_client.post(path, json=body).status_code == 401
    assert protected_client.post(path, json=body, headers={"X-API-Key": "wrong"}).status_code == 401
    assert (
        protected_client.post(path, json=body, headers={"X-API-Key": "s3cret"}).status_code == 200
    )


def test_reads_stay_open_and_the_error_does_not_reveal_the_key(
    protected_client: TestClient,
) -> None:
    assert protected_client.post("/recommend", json={"k": 1}).status_code == 200
    assert protected_client.get("/readyz").status_code == 200
    denied = protected_client.post("/users", json={"user_id": 1})
    assert denied.json() == {"detail": "Invalid or missing API key."}


# --- API: request IDs and unexpected errors ---------------------------------------------
def test_request_ids_are_echoed_when_safe_and_replaced_when_not(client: TestClient) -> None:
    assert client.get("/healthz").headers[REQUEST_ID_HEADER]
    assert (
        client.get("/healthz", headers={REQUEST_ID_HEADER: "abc-123"}).headers[REQUEST_ID_HEADER]
        == "abc-123"
    )

    hostile = client.get("/healthz", headers={REQUEST_ID_HEADER: "bad id\twith spaces"})
    assert hostile.headers[REQUEST_ID_HEADER] != "bad id\twith spaces"
    assert len(hostile.headers[REQUEST_ID_HEADER]) == 32


def test_the_request_id_is_visible_inside_handlers_and_in_access_logs(settings: Settings) -> None:
    app = create_app(settings.model_copy(update={"log_json": True}))
    app.add_api_route("/rid", lambda: {"id": request_id_var.get()})

    with TestClient(app) as client:
        stream = io.StringIO()
        logging.getLogger().handlers[0].stream = stream  # type: ignore[attr-defined]
        response = client.get("/rid", headers={REQUEST_ID_HEADER: "trace-42"})

    assert response.json() == {"id": "trace-42"}
    lines = [json.loads(line) for line in stream.getvalue().splitlines() if line.startswith("{")]
    assert any(
        line["request_id"] == "trace-42" and "GET /rid -> 200" in line["message"] for line in lines
    )
    assert request_id_var.get() == "-"


def test_unexpected_errors_return_a_generic_500_without_leaking_details(settings: Settings) -> None:
    app = create_app(settings)

    def boom() -> None:
        raise RuntimeError("secret internal detail")

    app.add_api_route("/boom", boom)
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/boom")

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert "secret" not in response.text
    assert response.headers[REQUEST_ID_HEADER]


def test_a_missing_service_gives_503_not_a_crash(settings: Settings) -> None:
    client = TestClient(create_app(settings), raise_server_exceptions=False)  # lifespan not started
    assert client.post("/recommend", json={}).status_code == 503
    assert client.get("/healthz").status_code == 200


def test_parallel_requests_and_reloads_do_not_interfere(client: TestClient) -> None:
    def call(index: int) -> int:
        if index % 10 == 0:
            return client.post("/reload").status_code
        return client.post("/recommend", json={"user_id": 1 + index % 12, "k": 3}).status_code

    with ThreadPoolExecutor(max_workers=8) as pool:
        codes = list(pool.map(call, range(60)))
    assert set(codes) == {200}
