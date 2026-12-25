"""Every number of the README comes from the results, and every transcript from a real run."""

from __future__ import annotations

import re
from datetime import date
from inspect import signature
from pathlib import Path
from typing import Any

import pytest
import yaml

from benchmark import load_result
from conftest import ROOT
from kadry import cli
from kadry.encoder import MODELS
from kadry.evaluation import COSTS, Outcome, bootstrap
from kadry.knowledge import KnowledgeBase
from kadry.law import LockedAct
from kadry.settings import DEFAULT, load_settings

README = (ROOT / "README.md").read_text(encoding="utf-8")
NAMES = {
    "bm25": "BM25",
    "ngrams": "Character n-grams",
    "classifier": "Classifier on n-grams",
    "minilm": "MiniLM",
    "minilm+ngrams": "MiniLM + n-grams",
    "e5-small": "E5 small",
    "e5-small+ngrams": "E5 small + n-grams",
    "mmlw-e5-small": "MMLW E5 small",
    "mmlw-e5-small+ngrams": "MMLW E5 small + n-grams",
    "mmlw-roberta-base": "MMLW RoBERTa",
    "mmlw-roberta-base+ngrams": "MMLW RoBERTa + n-grams",
}
MODEL = "mmlw-roberta-base"
SMALLER = "mmlw-e5-small+ngrams"

BENCHMARK: Any = load_result("benchmark.json")
EXPERIMENTS: Any = load_result("experiments.json")
LAW: Any = load_result("law.json")
METHODS = BENCHMARK["methods"]
TIMES = EXPERIMENTS["speed"]["methods"]


def points(share: float) -> int:
    """A share in whole percent, with halves rounded up."""
    return int(100 * share + 0.5 + 1e-9)


def percent(share: float) -> str:
    return f"{points(share)}%"


def between(interval: list[float]) -> str:
    return f"{interval[0]:.2f} to {interval[1]:.2f}"


def summary() -> list[str]:
    default, classifier = METHODS[DEFAULT], METHODS["classifier"]
    asking = BENCHMARK["asking_back"]
    reached = {
        name: asking[name]["outcomes"]["entry"]["right"]
        + asking[name]["outcomes"]["entry"]["offered"]
        for name in ("with", "without")
    }
    added = EXPERIMENTS["additions"]
    gains = [METHODS[f"{name}+ngrams"]["first"] - METHODS[name]["first"] for name in MODELS]
    with_ngrams = [row["among"] for name, row in METHODS.items() if "ngrams" in name]
    with_ngrams.append(classifier["among"])
    four = EXPERIMENTS["examples"][DEFAULT]["4"]["first"]
    assert TIMES["classifier"]["median_ms"] < 1
    return [
        "needs no model, takes less than 1 ms and",
        f"first for {percent(default['first'])} of the test questions and among the first three "
        f"for {percent(default['among'])}",
        f"The model alone reaches {percent(METHODS[MODEL]['first'])}, the n-grams alone "
        f"{percent(METHODS['ngrams']['first'])}",
        f"a question takes {TIMES[DEFAULT]['median_ms']:.0f} ms on a laptop",
        f"It answers {percent(default['answered'])} of the questions directly, and "
        f"{default['wrong_answers']} of these {default['direct_answers']} answers are wrong "
        f"({percent(default['wrong_of_answered'])})",
        f"If it had to answer every question, {percent(default['curve'][-1][1])} of the answers",
        f"{percent(reached['with'])} of the questions that have an answer get it directly or "
        "among three topics to choose from. Without asking back it would be "
        f"{percent(reached['without'])}",
        f"{percent(asking['with']['outcomes']['near']['vain'])} of the HR questions that the base "
        "does not cover get three topics",
        f" puts the right entry first for {percent(classifier['first'])}. With eight example "
        f"questions per entry it beats the best model with four ({percent(four)})",
        f"{added['milliseconds_to_add'][DEFAULT]:.0f} ms after it is added, "
        f"{percent(added['after']['right'] + added['after']['offered'])} of its questions get it",
        f"a model of {MODELS[MODEL].megabytes} MB",
        f"Right entry first for {percent(default['first'])}, among three for "
        f"{percent(default['among'])}",
        f"{percent(classifier['first'])} and {percent(classifier['among'])}, and half a second",
        f"{points(min(gains))} to {points(max(gains))} points more in first place",
        f"{percent(min(with_ngrams))} to {percent(max(with_ngrams))} among three",
    ]


def finding_1() -> list[str]:
    versus = BENCHMARK["against_the_default"]
    difference, interval = versus[SMALLER]["first"].values()
    behind = [name for name, row in versus.items() if row["first"]["interval"][1] < 0]
    assert set(behind) == set(METHODS) - {DEFAULT, SMALLER}
    gain = METHODS["minilm+ngrams"]["first"] - METHODS["minilm"]["first"]
    default = METHODS[DEFAULT]
    rows = [
        f"eleven methods with 95% intervals. The default, MMLW RoBERTa with n-grams, leads with "
        f"{percent(default['first'])} in first place and {percent(default['among'])} among three",
        f"MiniLM gains {points(gain)} points",
        f"n-grams is {points(-difference)} points behind, its interval ({100 * interval[0]:.1f} to "
        f"+{100 * interval[1]:.1f} points) includes zero, and it needs "
        f"{TIMES[SMALLER]['median_ms']:.0f} ms instead of {TIMES[DEFAULT]['median_ms']:.0f}",
    ]
    for name, label in NAMES.items():
        numbers = METHODS[name]
        shares = (numbers[key] for key in ("first", "among", "answered", "wrong_of_answered"))
        cells = [label, *map(percent, shares), f"{numbers['cost']:.2f}"]
        if name == DEFAULT:
            cells = [f"**{cell}**" for cell in cells]
        rows.append(f"| {' | '.join([*cells, f'{TIMES[name]["median_ms"]} ms'])} |")
    return rows


def finding_2() -> list[str]:
    default = METHODS[DEFAULT]
    test = BENCHMARK["questions"]["splits"]["test"]
    without = 1 - test["kinds"]["entry"] / test["questions"]
    always = percent(default["curve"][-1][1])
    wrong = BENCHMARK["mistakes"]
    assert len(wrong) == 9
    assert sum(bool(row["right"]) for row in wrong) == 4
    assert sum(not row["right"] and row["given"] != row["written_for"] for row in wrong) == 2
    assert sum(row["given"] == row["written_for"] for row in wrong) == 3
    return [
        f"up to {always} for the default. The chosen thresholds answer "
        f"{percent(default['answered'])} directly with {percent(default['wrong_of_answered'])}",
        f"no answer to {percent(without)} of the test questions",
        f"In fact it is {always}",
        f"if {default['direct_answers']} answers were chosen by the score alone, "
        f"{default['wrong_answers_by_score_alone']} would be wrong instead of "
        f"{default['wrong_answers']}",
        f"the {percent(default['wrong_of_answered'])} is only a rough figure; its 95% interval "
        f"runs from {' to '.join(map(percent, default['wrong_of_answered_interval']))}",
        f"scores higher than one of them in {percent(default['auroc_far'])} of all pairs",
        f"just not covered it is {percent(default['auroc_near'])}",
        "Of the nine wrong answers, four mix up neighbouring entries, two concern subjects that "
        "the base does not have, and three show the right subject",
    ]


def finding_3() -> list[str]:
    asking = BENCHMARK["asking_back"]
    entry, near = (asking["with"]["outcomes"][kind] for kind in ("entry", "near"))
    alone, change = asking["without"], asking["without_minus_with"]
    return [
        f"{percent(entry['right'])} of the covered questions get the right answer and "
        f"{percent(entry['offered'])} get three topics",
        f'"I don\'t know" to {percent(alone["outcomes"]["entry"]["declined"])} of the questions',
        f"{percent(entry['right'])} get the answer directly and {percent(entry['offered'])} after "
        f"one click, while {percent(entry['missed'])} see three topics without the right one",
        f"{100 * asking['with']['wrong']:.1f}% of all questions, against "
        f"{100 * alone['wrong']:.1f}% without",
        f"{percent(near['vain'])} of them get three useless topics",
        f"falls from {alone['cost']:.2f} to {asking['with']['cost']:.2f}, a difference of "
        f"{change['cost']:.2f} with a 95% interval of {between(change['cost_interval'])}",
    ]


def finding_4() -> list[str]:
    test = BENCHMARK["questions"]["splits"]["test"]
    first = EXPERIMENTS["typing"]["first"]
    heavy = "no diacritics, slips in 40% of the words"
    raw, repaired, model = (
        first[name] for name in (f"{DEFAULT}, raw", f"{DEFAULT}, repaired", f"{MODEL}, raw")
    )
    assert raw["as typed"] == repaired["as typed"]
    return [
        f"the model alone falls from {percent(model['correct'])} to {percent(model[heavy])}, the "
        f"default from {percent(repaired['correct'])} to {percent(repaired[heavy])}",
        f"Of the {test['questions']} test questions, {test['typed_unlike_correct']} are not typed "
        f"correctly: {test['without_their_polish_letters']} lack their Polish letters and "
        f"{test['misspelt']} have wrong, missing or extra ones",
        f"It costs the default {100 * (raw['correct'] - repaired['correct']):.0f} point when "
        f"everything is spelt correctly ({percent(raw['correct'])} to "
        f"{percent(repaired['correct'])}), changes nothing for the questions as they were typed "
        f"({percent(raw['as typed'])} both ways), and gains "
        f"{points(repaired[heavy]) - points(raw[heavy])} points when two of five words contain a "
        f"slip ({percent(raw[heavy])} to {percent(repaired[heavy])})",
    ]


def finding_5() -> list[str]:
    default = {size: row["first"] for size, row in EXPERIMENTS["examples"][DEFAULT].items()}
    return [
        f"first for {percent(default['1'])} of the questions, with four for "
        f"{percent(default['4'])}, with all eight for {percent(default['8'])}",
        f"from four to eight examples gains {points(default['8'] - default['4'])} points",
        "from the classifier to the default gains "
        f"{points(METHODS[DEFAULT]['first'] - METHODS['classifier']['first'])}",
    ]


def finding_6() -> list[str]:
    added, gaps = EXPERIMENTS["additions"], EXPERIMENTS["gaps"]
    before, after = added["before"], added["after"]
    groups = gaps[DEFAULT]
    declined = after["declined"] + after.get("honest", 0)
    return [
        f"Each of {added['entries']} entries",
        f"| What the {added['questions']} questions get |",
        f"| The right answer | 0% | {percent(after['right'])} |",
        f"| Three topics, the right one among them | 0% | {percent(after['offered'])} |",
        f"| Three topics, none of them right | {percent(before['vain'])} | "
        f"{percent(after['missed'])} |",
        f'| "I don\'t know" | {percent(before["honest"])} | {percent(declined)} |',
        f"| A wrong answer | {percent(before['wrong'])} | {percent(after['wrong'])} |",
        f"takes {added['milliseconds_to_add'][DEFAULT]:.0f} ms with the default",
        f"which takes {added['milliseconds_to_add']['classifier'] / 1000:.1f} s",
        f"On the {groups['questions']} test questions without an answer, "
        f"{percent(groups['purity'])} of a question's group is about the same subject on average, "
        f"and the group holds {percent(groups['completeness'])} of the questions",
        gaps["example"],
    ]


def findings_7_and_8(base: KnowledgeBase) -> list[str]:
    own = [entry for company in base.companies.values() for entry in company.entries.values()]
    replacing = sum(entry.overrides is not None for entry in own)
    start, end = (date.fromisoformat(LAW[key]) for key in ("from", "to"))
    named = {entry for change in LAW["changed"].values() for entry in change["entries"]}
    assert named <= set(base.shared)
    assert all(change["amended_by"] for change in LAW["changed"].values())
    assert len(LAW["amending_acts"]) == 7
    return [
        f"{len(base.shared) + len(own)} entries: {len(base.shared)} answers on Polish labour law "
        f"and {len(own)} rules of two companies",
        f"Of the {len(own)} company entries, {replacing} replace a shared entry",
        f"all {BENCHMARK['questions']['splits']['test']['questions']} test questions in both",
        f"{len(LAW['changed'])} of {LAW['cited_articles']} articles in "
        f"{12 * (end.year - start.year) + end.month - start.month} months",
        f"Seven acts changed the Labour Code between {start.day} {start:%B %Y} and "
        f"{end.day} {end:%B %Y}",
        f"found {len(LAW['changed'])} changed articles among the {LAW['cited_articles']} that are "
        f"cited, and named {len(named)} of the {len(base.shared)} shared answers. Each of the "
        f"{len(LAW['changed'])} articles",
        f"{LAW['acts']} acts, {LAW['all_cited_articles']} cited articles",
        f"{len(base.shared)} answers are not all of labour law",
    ]


def method_and_data() -> list[str]:
    splits, labels = BENCHMARK["questions"]["splits"], BENCHMARK["labels"]
    kinds = splits["test"]["kinds"]
    weight = float(load_settings()[DEFAULT].parameters["weight"])
    two = next(row for row in EXPERIMENTS["steps"] if row["step"] == "two examples")
    voices = BENCHMARK["development"][DEFAULT]
    default = METHODS[DEFAULT]
    everything = BENCHMARK["asking_back"]["with"]["outcomes"]["all"]
    asked_back = sum(everything[name] for name in ("offered", "missed", "vain"))
    for costs in BENCHMARK["robustness"]["cost_of_a_wrong_answer"].values():
        assert min(costs, key=lambda name: float(costs[name])) == DEFAULT
    assert set(BENCHMARK["robustness"]["cost_of_a_wrong_answer"]) == {"5", "10", "20"}
    look, message, wrong = (COSTS[o] for o in (Outcome.OFFERED, Outcome.DECLINED, Outcome.WRONG))
    draws = signature(bootstrap).parameters["samples"].default
    speed = EXPERIMENTS["speed"]
    assert speed["threads"] == 4
    rows = [
        f"{look} for a look at three topics, {message} for a needless message to the HR "
        f"department, {wrong} for a wrong answer",
        f"prices: {look}, {message} and {wrong}",
        f"95% intervals come from drawing whole subjects {draws:,} times",
        f"an {speed['machine']} with four threads",
        f'Embedding model<br/>weight {weight}"',
        f'Character n-grams<br/>weight {1 - weight:.1f}"',
        f"For the model alone it lowers the cost per question by {two['saved']:.2f} (95% interval "
        f"{between(two['saved_interval'])})",
        f"tuned on {splits['dev']['questions']} development questions | The "
        f"{splits['test']['questions']} test questions were frozen",
        f"answers {percent(voices['answered'])} directly, on the test questions, written in other "
        f"voices, {percent(default['answered'])}. The share of wrong answers stays small in both "
        f"({percent(voices['wrong_of_answered'])} and {percent(default['wrong_of_answered'])})",
        f"{percent(asked_back)} of all test questions end with three topics",
        f"has {splits['dev']['questions']} questions, `evaluation/test.jsonl` "
        f"{splits['test']['questions']}",
        f"{kinds['entry']} have an answer, {kinds['near']} are HR questions that the base does not "
        f"cover, {kinds['other']} can be answered only in the other company, and {kinds['far']}",
        f"each of the {labels['questions']:,} questions",
        f"the same entry in {percent(labels['share'])} of the cases, and "
        f"{labels['third_reader']} doubtful questions",
    ]
    rows += [
        f"| {NAMES[name]} | [{spec.repository}](https://huggingface.co/{spec.repository}) | "
        f"{spec.licence} | {spec.megabytes} MB |"
        for name, spec in MODELS.items()
    ]
    return rows


def test_every_number_comes_from_the_results(base: KnowledgeBase) -> None:
    facts = [
        *summary(),
        *finding_1(),
        *finding_2(),
        *finding_3(),
        *finding_4(),
        *finding_5(),
        *finding_6(),
        *findings_7_and_8(base),
        *method_and_data(),
    ]
    missing = [fact for fact in facts if fact not in README]
    assert missing == []
    rest = README.split("**It finds")[1]  # without the badges
    for fact in sorted(facts, key=len, reverse=True):
        rest = rest.replace(fact, "")
    unit = r"(?:%|points?|ms|MB|questions|answers|articles|entries|acts)\b"
    unexplained = re.findall(rf".{{0,30}}\b\d[\d.,]*(?:%|\s{unit}).{{0,20}}", rest)
    assert unexplained == []


def test_the_first_command_prints_what_the_readme_shows(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(ROOT)
    match = re.search(r'uv run kadry (ask --method classifier) "(.+)"\n```\n\n```text\n', README)
    assert match is not None
    cli.main([*match[1].split(), match[2], "--log", str(tmp_path / "gaps.jsonl")])
    assert README[match.end() :].startswith(capsys.readouterr().out + "```\n")


def test_the_mistakes_are_quoted_correctly(base: KnowledgeBase) -> None:
    rows = re.findall(r"^\| (.+?) \| .+? \| .+? \| .+? \|$", README, flags=re.MULTILINE)
    assert len({row["text"] for row in BENCHMARK["mistakes"]} & set(rows)) == 3


def test_the_example_entry_is_a_real_one(base: KnowledgeBase) -> None:
    block = README.split("```yaml\n")[1].split("```")[0]
    shown = yaml.safe_load(block)[0]
    real = base.shared[shown["id"]]
    for key in ("title", "scope", "answer"):
        assert shown[key] == getattr(real, key)
    assert tuple(shown["basis"]) == real.basis
    assert tuple(shown["questions"]) == real.questions[: len(shown["questions"])]


def test_the_structure_and_the_commands_exist() -> None:
    tree = README.split("## Project structure")[1].split("```")[1]
    modules = set(re.findall(r"\b(\w+\.(?:py|html))\b", tree))
    present = {path.name for path in (ROOT / "src" / "kadry").glob("*.*")}
    assert modules == present - {"__init__.py", "py.typed", "settings.json"}
    for folder in re.findall(r"^([\w/]+)/ ", tree, flags=re.MULTILINE):
        assert (ROOT / folder).is_dir(), folder
    targets = set(re.findall(r"^([a-z]+):", (ROOT / "Makefile").read_text(), flags=re.MULTILINE))
    assert set(re.findall(r"\bmake ([a-z]+)", README)) <= targets


def test_every_picture_and_link_target_exists() -> None:
    links = re.findall(r"\]\((?!https?://)([^)#]+)\)", README)
    assert len(links) >= 7
    assert all((ROOT / link).is_file() for link in links)
    assert {path.name for path in (ROOT / "images").iterdir()} == {
        Path(link).name for link in links if link.startswith("images/")
    }


def test_the_date_of_the_law_is_the_one_in_the_lock_file(locked: dict[str, LockedAct]) -> None:
    assert locked["KP"].date == LAW["to"]
