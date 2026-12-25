"""The command line on the real knowledge base, with the classifier, which needs no model."""

from __future__ import annotations

import builtins
from collections.abc import Callable
from pathlib import Path
from urllib.error import URLError

import pytest

from conftest import ROOT
from kadry import cli
from kadry.gaps import GapLog
from kadry.law import Change

Run = Callable[..., int]


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Run:
    monkeypatch.chdir(ROOT)

    def command(*arguments: str) -> int:
        noting = arguments[0] in ("ask", "chat", "gaps")
        log = ["--log", str(tmp_path / "gaps.jsonl")] if noting else []
        return cli.main([*arguments, *log])

    return command


def test_check(run: Run, capsys: pytest.CaptureFixture[str]) -> None:
    assert run("check") == 0
    assert capsys.readouterr().out.endswith("articles of the law: OK\n")


def test_ask_prints_the_answer_and_its_source(run: Run, capsys: pytest.CaptureFixture[str]) -> None:
    question = "przepadnie mi zalegly urlop?"
    assert run("ask", "--method", "classifier", question) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("Zaległy urlop z poprzedniego roku\n")
    assert "Kodeks pracy, art. 291 § 1: https://api.sejm.gov.pl/eli/acts/DU/1974/141/" in printed
    assert "nie porada prawna" in printed


def test_the_same_question_in_two_companies(run: Run, capsys: pytest.CaptureFixture[str]) -> None:
    answers = []
    for company in ("zawias", "latarnia"):
        run("ask", "--method", "classifier", "--company", company, "czy moge pracowac zdalnie?")
        answers.append(capsys.readouterr().out)
    assert "(Zielony Zawias)" in answers[0]
    assert "(Bitowa Latarnia)" in answers[1]
    law = [answer.split("Co mówi prawo:")[1] for answer in answers]
    assert law[0] == law[1]


def test_chat(
    run: Run,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    question = "dziecko ma goraczke, moge zostac w domu?"
    typed = iter([question, "1", question, "0", ""])
    monkeypatch.setattr(builtins, "input", lambda prompt: next(typed))
    assert run("chat", "--method", "classifier") == 0
    printed = capsys.readouterr().out
    assert printed.count("O który chodzi?") == 2
    assert printed.count("Zasiłek opiekuńczy na chore dziecko lub bliskiego\n") == 3  # and chosen
    assert printed.count("nie będę zgadywać") == 1
    assert [row.question for row in GapLog(tmp_path / "gaps.jsonl").read()] == [question]


@pytest.mark.parametrize(("ending", "code"), [(EOFError, 0), (KeyboardInterrupt, 130)])
def test_chat_can_be_left_at_any_time(
    run: Run, monkeypatch: pytest.MonkeyPatch, ending: type[BaseException], code: int
) -> None:
    def leave(prompt: str) -> str:
        raise ending

    monkeypatch.setattr(builtins, "input", leave)
    assert run("chat", "--method", "ngrams") == code


def test_gaps(run: Run, capsys: pytest.CaptureFixture[str]) -> None:
    assert run("gaps", "--method", "ngrams") == 0
    assert capsys.readouterr().out.startswith("No questions without an answer")
    for question in ("czy dostane trzynastke?", "kiedy trzynastka?"):
        run("ask", "--method", "classifier", question)
    capsys.readouterr()
    assert run("gaps", "--method", "ngrams") == 0
    assert "czy dostane trzynastke?" in capsys.readouterr().out


def test_law_check_names_the_entries(
    run: Run, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "changes", lambda base, locked: [])
    assert run("law", "check") == 0
    assert capsys.readouterr().out == "No cited article has changed.\n"
    change = Change("KP", "art. 94^3 has changed", ("mobbing",))
    monkeypatch.setattr(cli, "changes", lambda base, locked: [change])
    assert run("law", "check") == 1
    assert capsys.readouterr().out == (
        "Kodeks pracy: art. 94^3 has changed\n    read again: mobbing\n"
    )


def test_mistakes_end_with_a_message_and_not_with_a_traceback(
    run: Run, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    assert run("ask", "--method", "classifier", "--company", "gamma", "kiedy wypłata?") == 2
    assert "choose one of: latarnia, zawias" in capsys.readouterr().err
    assert cli.main(["check", "--knowledge", str(tmp_path)]) == 2
    assert capsys.readouterr().err.startswith("kadry: cannot read ")


def test_law_check_without_a_connection(
    run: Run, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreachable(*arguments: object, **options: object) -> None:
        raise URLError("no connection")

    monkeypatch.setattr("kadry.law.urlopen", unreachable)
    assert run("law", "check") == 2
    error = capsys.readouterr().err
    assert error.startswith("kadry: cannot read https://api.sejm.gov.pl/eli/acts/DU/")
    assert "no connection" in error


def test_serve_says_where_the_page_is(
    run: Run, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[object] = []
    monkeypatch.setattr("uvicorn.run", lambda app, **options: started.append(options["port"]))
    assert run("serve", "--method", "ngrams", "--port", "8123") == 0
    assert started == [8123]
    assert capsys.readouterr().out.startswith("http://127.0.0.1:8123 ")
