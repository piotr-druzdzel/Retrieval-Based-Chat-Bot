"""The assistant: what an employee is told, and what an editor gets to see."""

from __future__ import annotations

from pathlib import Path

import pytest

from kadry.assistant import EMPTY, NOTED, Assistant
from kadry.gaps import GapLog
from kadry.knowledge import KnowledgeBase, KnowledgeError
from kadry.law import LockedAct, Provision
from kadry.methods import CharNgrams
from kadry.policy import Action, Policy

LOCKED = {
    "KP": LockedAct(
        changed="2026-11-18",
        date="2026-11-18",
        journal="Dz.U. z 2026 r. poz. 1245",
        provisions={"art. 1": Provision(page=7, sha256="0" * 16)},
    )
}


@pytest.fixture
def log(tmp_path: Path) -> GapLog:
    return GapLog(tmp_path / "gaps.jsonl")


@pytest.fixture
def assistant(small: KnowledgeBase, log: GapLog) -> Assistant:
    policy = Policy(answer_at=0.3, lead=0.1, ask_at=0.15)
    return Assistant(small, LOCKED, CharNgrams(), policy, log)


def test_an_answer_comes_with_its_legal_basis(assistant: Assistant) -> None:
    reply = assistant.ask("ile mam dni urlopu", "beta")
    assert reply.action is Action.ANSWER
    assert reply.card is not None
    assert reply.card.answer == "Zatwierdzona odpowiedź na temat urlop."
    assert reply.card.company is None
    source = reply.card.sources[0]
    assert (source.act, source.place) == ("Kodeks", "art. 1")
    assert source.link.endswith("/DU/1974/141/text/U/D19740141Lj.pdf#page=7")


def test_the_rule_of_a_company_shows_the_law_behind_it(assistant: Assistant) -> None:
    card = assistant.ask("kiedy jest wypłata?", "alfa").card
    assert card is not None
    assert (card.id, card.company, card.sources) == ("alfa-wyplata", "Alfa", ())
    assert card.general is not None
    assert (card.general.id, card.general.company) == ("wyplata", None)
    assert card.general.sources


def test_asking_back_offers_three_titles_and_no_answer(assistant: Assistant) -> None:
    reply = assistant.ask("ile płacą za urlop?", "beta")
    assert reply.action is Action.ASK
    assert reply.card is None
    assert len(reply.options) == 3
    assert [option.title for option in reply.options[:2]] == ["Tytuł urlop", "Tytuł choroba"]


def test_a_chosen_option_is_shown(assistant: Assistant) -> None:
    card = assistant.show("choroba", "beta").card
    assert card is not None
    assert card.title == "Tytuł choroba"


@pytest.mark.parametrize("hidden", ["beta-autobus", "wyplata", "nie-ma"])
def test_entries_a_company_may_not_see_cannot_be_shown(assistant: Assistant, hidden: str) -> None:
    with pytest.raises(KnowledgeError, match="alfa has no entry"):
        assistant.show(hidden, "alfa")


def test_declining_names_a_person_and_notes_the_question(assistant: Assistant, log: GapLog) -> None:
    reply = assistant.ask("pogoda w Gdyni?", "alfa")
    assert reply.action is Action.DECLINE
    assert reply.contact == "pokój 1"
    assert NOTED in reply.message
    assert not reply.options
    assert [(row.company, row.question) for row in log.read()] == [("alfa", "pogoda w Gdyni?")]


def test_without_a_log_nothing_is_promised(small: KnowledgeBase) -> None:
    reply = Assistant(small, LOCKED, CharNgrams(), Policy(2, 0, 2)).ask("Kiedy wypłata?", "alfa")
    assert reply.action is Action.DECLINE
    assert NOTED not in reply.message


def test_answers_and_empty_questions_are_not_noted(assistant: Assistant, log: GapLog) -> None:
    assistant.ask("ile mam dni urlopu", "beta")
    assert assistant.ask("  ?! ", "beta").message == EMPTY
    assert log.read() == []
