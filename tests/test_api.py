"""The web service with a stand-in for the model."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from conftest import FakeEncoder
from kadry.api import create_app
from kadry.assistant import Assistant
from kadry.gaps import GapLog
from kadry.knowledge import KnowledgeBase
from kadry.law import LockedAct
from kadry.policy import Policy
from kadry.settings import DEFAULT, create, load_settings


@pytest.fixture
def log(tmp_path: Path) -> GapLog:
    return GapLog(tmp_path / "gaps.jsonl")


@pytest.fixture
def client(base: KnowledgeBase, locked: dict[str, LockedAct], log: GapLog) -> TestClient:
    method = create(DEFAULT, load_settings()[DEFAULT].parameters, FakeEncoder())
    policy = Policy(answer_at=0.6, lead=0.05, ask_at=0.3)  # the stand-in has other scores
    return TestClient(create_app(Assistant(base, locked, method, policy, log)))


def ask(client: TestClient, company: str, question: str) -> dict[str, object]:
    response = client.post("/api/ask", json={"company": company, "question": question})
    assert response.status_code == 200
    reply: dict[str, object] = response.json()
    return reply


def test_the_page_loads_nothing_from_elsewhere(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "default-src 'none'" in response.headers["content-security-policy"]
    assert not re.search(r"(?:src|href)=[\"']?(?:https?:)?//", response.text)
    assert "@import" not in response.text


def test_health_and_companies(client: TestClient, base: KnowledgeBase) -> None:
    assert client.get("/api/health").json() == {"entries": sum(1 for _ in base.entries())}
    companies = client.get("/api/companies").json()
    assert [company["id"] for company in companies] == ["latarnia", "zawias"]
    assert all("wymyśl" in company["about"] for company in companies)  # the page says so


def test_an_answer(client: TestClient) -> None:
    reply = ask(client, "zawias", "Ile dni urlopu na żądanie mam w roku?")
    assert reply["action"] == "answer"
    card = reply["card"]
    assert isinstance(card, dict)
    assert card["id"] == "urlop-na-zadanie"
    assert card["sources"][0]["link"].startswith("https://api.sejm.gov.pl/")


def test_the_entries_of_the_other_company_do_not_exist(
    client: TestClient, base: KnowledgeBase
) -> None:
    for asking, other in (("zawias", "latarnia"), ("latarnia", "zawias")):
        for entry_id in base.companies[other].entries:
            assert client.get(f"/api/companies/{other}/entries/{entry_id}").status_code == 200
            hidden = client.get(f"/api/companies/{asking}/entries/{entry_id}")
            missing = client.get(f"/api/companies/{asking}/entries/nie-ma")
            assert (hidden.status_code, missing.status_code) == (404, 404)
            # The two messages differ only in the id, so nobody learns that the entry exists.
            assert hidden.json()["detail"].replace(entry_id, "nie-ma") == missing.json()["detail"]


def test_none_of_the_options_was_right(client: TestClient, log: GapLog) -> None:
    question = {"company": "latarnia", "question": "czy moge przyjsc z psem?"}
    reply = client.post("/api/none-of-these", json=question).json()
    assert reply["action"] == "decline"
    assert reply["contact"].endswith("@bitowa-latarnia.example.com")
    assert [row.question for row in log.read()] == ["czy moge przyjsc z psem?"]


@pytest.mark.parametrize("question", ["", "a" * 501])
def test_empty_and_endless_questions_are_refused(client: TestClient, question: str) -> None:
    body = {"company": "zawias", "question": question}
    assert client.post("/api/ask", json=body).status_code == 422


def test_an_unknown_company_is_not_found(client: TestClient) -> None:
    body = {"company": "gamma", "question": "Kiedy jest wypłata?"}
    assert client.post("/api/ask", json=body).status_code == 404
