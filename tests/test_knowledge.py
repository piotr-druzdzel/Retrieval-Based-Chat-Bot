"""The knowledge base: what each company may see, and which mistakes of an editor are caught."""

from __future__ import annotations

import re
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from conftest import ROOT, entry
from kadry.knowledge import Citation, KnowledgeBase, KnowledgeError, check, load

FILES = {
    "acts.yaml": """\
KP: {name: Kodeks pracy, act: DU/1974/141, text: DU/1974/141/text/U/D19740141Lj.pdf}
""",
    "shared/urlopy.yaml": """\
category: Urlopy
entries:
  - id: urlop
    title: Wymiar urlopu
    scope: ile dni w roku
    answer: Masz 20 albo 26 dni urlopu w roku.
    basis: [KP art. 154]
    questions:
      - Ile mam dni urlopu?
""",
    "companies/alfa.yaml": """\
id: alfa
name: Alfa
about: firma do testów
contact: pokój 1
entries: []
""",
}


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """The files of a knowledge base with one entry and one company."""
    for name, text in FILES.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    return tmp_path


def test_a_company_sees_the_shared_entries_and_its_own(small: KnowledgeBase) -> None:
    assert set(small.view("alfa")) == {"alfa-wyplata", "urlop", "choroba"}
    assert set(small.view("beta")) == {"wyplata", "urlop", "choroba", "beta-autobus"}


def test_the_views_of_the_real_companies_share_only_shared_entries(base: KnowledgeBase) -> None:
    views = {company: set(base.view(company)) for company in base.companies}
    assert len(views) == 2
    assert set.intersection(*views.values()) <= set(base.shared)
    for company, view in views.items():
        assert set(base.companies[company].entries) <= view
        assert not view & set(base.replaced(company))


def test_the_law_stays_next_to_the_rule_of_a_company(small: KnowledgeBase) -> None:
    own = small.view("alfa")["alfa-wyplata"]
    assert small.general_rule(own) == small.shared["wyplata"]
    assert small.general_rule(small.shared["urlop"]) is None


def test_an_unknown_company_is_an_error(small: KnowledgeBase) -> None:
    with pytest.raises(KnowledgeError, match="choose one of: alfa, beta"):
        small.view("gamma")


def test_with_and_without(small: KnowledgeBase) -> None:
    grown = small.with_entry(entry("premia", "Kiedy jest premia?"))
    assert "premia" in grown.view("alfa")
    assert "premia" not in small.view("alfa")
    reduced = small.without(["wyplata"])
    assert "wyplata" not in reduced.shared
    assert "alfa-wyplata" not in reduced.view("alfa")  # it replaced the entry that is gone


def test_every_contradiction_is_named(small: KnowledgeBase) -> None:
    alfa = small.companies["alfa"]
    twice = entry("alfa-pensja", "Kiedy pensja w Alfie?", company="alfa", overrides="wyplata")
    lost = entry("alfa-obiad", "Gdzie jest obiad?", company="alfa", overrides="obiad")
    broken = replace(
        small,
        shared={
            **small.shared,
            "alfa-wyplata": entry("alfa-wyplata", "Kto to jest?"),
            "bez-podstawy": entry("bez-podstawy", "Skąd to wiadomo?", basis=()),
            "obcy-akt": entry("obcy-akt", "Jaki to akt?", basis=("XX art. 5",)),
            "nieczytelne": entry("nieczytelne", "Jaki artykuł?", basis=("art. 5 KP",)),
        },
        companies={
            **small.companies,
            "alfa": replace(alfa, entries={**alfa.entries, twice.id: twice, lost.id: lost}),
        },
    )
    with pytest.raises(KnowledgeError) as error:
        check(broken)
    for expected in (
        "alfa-wyplata is used by the shared base and by alfa",
        "bez-podstawy has no legal basis",
        "obcy-akt cites an unknown act: XX art. 5",
        "nieczytelne: cannot read the citation 'art. 5 KP'",
        "alfa replaces an unknown entry: obiad",
        "alfa replaces wyplata twice",
    ):
        assert expected in str(error.value)


def test_two_entries_may_not_share_an_example_question(small: KnowledgeBase) -> None:
    with pytest.raises(KnowledgeError, match="share the question 'ile mam dni urlopu'"):
        small.with_entry(entry("dni-wolne", "ile mam dni urlopu"))


def test_different_companies_may_have_the_same_question(small: KnowledgeBase) -> None:
    same = entry("alfa-autobus", "Gdzie staje autobus?", company="alfa")
    assert "alfa-autobus" in small.with_entry(same).view("alfa")


def test_an_entry_knows_its_category_and_company(folder: Path) -> None:
    base = load(folder)
    assert (base.shared["urlop"].category, base.shared["urlop"].company) == ("Urlopy", None)
    assert base.view("alfa") == base.shared


@pytest.mark.parametrize(
    ("file", "old", "new", "message"),
    [
        ("shared/urlopy.yaml", "answer:", "anwser:", "urlopy.yaml, urlop: answer: Field required"),
        ("shared/urlopy.yaml", "answer:", "anwser:", "; anwser: Extra inputs are not permitted"),
        ("shared/urlopy.yaml", "- id:", "- nr:", "urlopy.yaml, entry 1: id: Field required"),
        ("shared/urlopy.yaml", "- id: urlop", "- urlop\n  -", "urlopy.yaml, entry 1: "),
        ("shared/urlopy.yaml", "    title:", "\ttitle:", 'urlopy.yaml", line 4, column 1'),
        ("companies/alfa.yaml", "contact:", "kontakt:", "alfa.yaml has no contact"),
        ("companies/alfa.yaml", FILES["companies/alfa.yaml"], "alfa", "alfa.yaml is not a mapping"),
        ("acts.yaml", "act: DU/", "act: Dz.U. ", "acts.yaml, KP: act: String should match pattern"),
    ],
)
def test_a_mistake_is_named_with_its_place(
    folder: Path, file: str, old: str, new: str, message: str
) -> None:
    text = (folder / file).read_text(encoding="utf-8")
    assert old in text
    (folder / file).write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(KnowledgeError) as error:
        load(folder)
    assert message in str(error.value)


@pytest.mark.parametrize("file", ["shared/urlopy.yaml", "companies/alfa.yaml"])
def test_a_copied_file_does_not_replace_the_other(folder: Path, file: str) -> None:
    shutil.copy(folder / file, folder / file.replace(".yaml", "-2.yaml"))
    with pytest.raises(KnowledgeError, match=r"^(urlop|alfa) appears twice, the second time in"):
        load(folder)


def test_a_missing_folder_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(KnowledgeError, match=r"cannot read .*acts\.yaml"):
        load(tmp_path)


def test_citations() -> None:
    citation = Citation.parse("KP art. 154^1 § 1 pkt 2")
    assert (citation.act, citation.unit, citation.detail) == ("KP", "art. 154^1", "§ 1 pkt 2")
    assert citation.label() == "art. 154¹ § 1 pkt 2"
    assert Citation.parse("BADANIA § 6").label() == "§ 6"
    assert Citation.parse("KP art. 148a").unit == "art. 148a"
    with pytest.raises(KnowledgeError):
        Citation.parse("Kodeks pracy, art. 5")


def test_people_in_the_knowledge_base_can_be_reached_only_at_example_com() -> None:
    texts = [path.read_text(encoding="utf-8") for path in (ROOT / "knowledge").rglob("*.yaml")]
    hosts = {host for text in texts for host in re.findall(r"@([\w.-]+\w)", text)}
    assert hosts
    assert all(host.endswith(".example.com") for host in hosts)
    assert not re.search(r"\d{3}[ -]?\d{3}[ -]?\d{3}", "\n".join(texts))  # no telephone numbers
