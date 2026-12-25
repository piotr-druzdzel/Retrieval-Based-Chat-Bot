"""The knowledge base: approved answers on labour law for everybody, plus the rules of each company.

The files are plain YAML, so an editor can change them without touching the code. `load` reads and
checks them, and `KnowledgeBase.view` gives the entries that an employee of one company may see.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from kadry.text import fold

SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
CITATION = re.compile(
    r"(?P<act>[A-Z][A-Z0-9-]*) (?P<unit>(?:art\.|§) \d+[a-z]*(?:\^\d+[a-z]*)?)\b ?(?P<detail>.*)"
)


class KnowledgeError(ValueError):
    """The knowledge base cannot be used as it is. The message says where and why."""


class Strict(BaseModel):
    """A record that refuses unknown keys, so that a misspelt key is an error, not a silent gap."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Act(Strict):
    """A statute or regulation and the address of its official text."""

    name: str
    act: str = Field(pattern=r"^DU/\d{4}/\d+$")
    text: str = Field(pattern=r"^DU/\d{4}/\d+/text/[A-Z]/\w+\.pdf$")


class Entry(Strict):
    """One approved answer with the questions that lead to it."""

    id: str = Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    title: str = Field(min_length=3)
    scope: str = Field(min_length=3)
    answer: str = Field(min_length=20)
    questions: tuple[str, ...] = Field(min_length=1)
    basis: tuple[str, ...] = ()
    overrides: str | None = None
    category: str = ""
    company: str | None = None


@dataclass(frozen=True)
class Citation:
    """A place in an act, for example article 154¹ § 1 of the Labour Code."""

    act: str
    unit: str
    detail: str

    @classmethod
    def parse(cls, text: str) -> Citation:
        """Read `KP art. 154^1 § 1`, where `^` starts a superscript."""
        match = CITATION.fullmatch(text)
        if match is None:
            raise KnowledgeError(f"cannot read the citation {text!r}")
        return cls(match["act"], match["unit"], match["detail"])

    def label(self) -> str:
        """The place as it is printed in Poland, with real superscripts."""
        text = f"{self.unit} {self.detail}".strip()
        return re.sub(r"\^(\d+)", lambda match: match[1].translate(SUPERSCRIPT), text)


@dataclass(frozen=True)
class Company:
    """A company, whom its employees should contact, and its own entries."""

    id: str
    name: str
    about: str
    contact: str
    entries: Mapping[str, Entry]


@dataclass(frozen=True)
class KnowledgeBase:
    """Everything the assistant may say."""

    shared: Mapping[str, Entry]
    companies: Mapping[str, Company]
    acts: Mapping[str, Act] = field(default_factory=dict)

    def company(self, company: str) -> Company:
        """Find a company by its id."""
        try:
            return self.companies[company]
        except KeyError:
            known = ", ".join(sorted(self.companies))
            raise KnowledgeError(f"unknown company {company!r}, choose one of: {known}") from None

    def replaced(self, company: str) -> dict[str, str]:
        """The shared entries that a company replaces, each with the id of the company's entry."""
        own = self.company(company).entries.values()
        return {entry.overrides: entry.id for entry in own if entry.overrides}

    def view(self, company: str) -> dict[str, Entry]:
        """The entries an employee of this company may see, and nothing else."""
        hidden = self.replaced(company)
        shared = {key: entry for key, entry in self.shared.items() if key not in hidden}
        return shared | dict(self.company(company).entries)

    def general_rule(self, entry: Entry) -> Entry | None:
        """The shared entry behind a company's own rule, for readers who want to see the law."""
        return self.shared[entry.overrides] if entry.overrides else None

    def entries(self) -> Iterable[Entry]:
        """All entries of the shared base and of every company."""
        yield from self.shared.values()
        for company in self.companies.values():
            yield from company.entries.values()

    def with_entry(self, entry: Entry) -> KnowledgeBase:
        """A copy with one more entry, checked like the rest."""
        if entry.company is None:
            changed = replace(self, shared={**self.shared, entry.id: entry})
        else:
            company = self.company(entry.company)
            grown = replace(company, entries={**company.entries, entry.id: entry})
            changed = replace(self, companies={**self.companies, company.id: grown})
        check(changed)
        return changed

    def without(self, entry_ids: Iterable[str]) -> KnowledgeBase:
        """A copy without some entries, and without what companies put in their place."""
        gone = set(entry_ids)

        def kept(entries: Mapping[str, Entry]) -> dict[str, Entry]:
            return {
                key: entry
                for key, entry in entries.items()
                if key not in gone and entry.overrides not in gone
            }

        companies = {k: replace(c, entries=kept(c.entries)) for k, c in self.companies.items()}
        return replace(self, shared=kept(self.shared), companies=companies)


def load(folder: Path) -> KnowledgeBase:
    """Read `acts.yaml`, `shared/*.yaml` and `companies/*.yaml` and check that they fit together."""
    acts = {
        code: _record(Act, fields, f"acts.yaml, {code}")
        for code, fields in _read(folder / "acts.yaml").items()
    }
    shared: dict[str, Entry] = {}
    for path in sorted((folder / "shared").glob("*.yaml")):
        document = _read(path, "category", "entries")
        for entry in _entries(path, document, category=document["category"], company=None):
            _put(shared, entry.id, entry, path)
    companies: dict[str, Company] = {}
    for path in sorted((folder / "companies").glob("*.yaml")):
        document = _read(path, "id", "name", "about", "contact", "entries")
        company_id, name = document["id"], document["name"]
        own: dict[str, Entry] = {}
        for entry in _entries(path, document, category=name, company=company_id):
            _put(own, entry.id, entry, path)
        company = Company(company_id, name, document["about"], document["contact"], own)
        _put(companies, company_id, company, path)
    base = KnowledgeBase(shared, companies, acts)
    check(base)
    return base


def check(base: KnowledgeBase) -> None:
    """Raise `KnowledgeError` with every contradiction in the base."""
    problems: list[str] = []
    seen: dict[str, str] = {}
    for entry in base.entries():
        owner = entry.company or "the shared base"
        if entry.id in seen:
            problems.append(f"{entry.id} is used by {seen[entry.id]} and by {owner}")
        seen[entry.id] = owner
        if entry.company is None and base.acts and not entry.basis:
            problems.append(f"{entry.id} has no legal basis")
        for text in entry.basis:
            try:
                if Citation.parse(text).act not in base.acts:
                    problems.append(f"{entry.id} cites an unknown act: {text}")
            except KnowledgeError as error:
                problems.append(f"{entry.id}: {error}")
    for company in base.companies.values():
        targets = [entry.overrides for entry in company.entries.values() if entry.overrides]
        problems += [
            f"{company.id} replaces an unknown entry: {t}" for t in targets if t not in base.shared
        ]
        problems += [
            f"{company.id} replaces {t} twice" for t in sorted(set(targets)) if targets.count(t) > 1
        ]
    if not problems:
        problems = [p for company in base.companies for p in _repeated_questions(base, company)]
    if problems:
        raise KnowledgeError("; ".join(dict.fromkeys(problems)))


def _repeated_questions(base: KnowledgeBase, company: str) -> list[str]:
    """Example questions that lead to two different entries of the same company."""
    owner: dict[str, str] = {}
    problems = []
    for entry in base.view(company).values():
        general = base.general_rule(entry)
        for question in {fold(q) for q in entry.questions + (general.questions if general else ())}:
            if question in owner:
                problems.append(f"{owner[question]} and {entry.id} share the question {question!r}")
            owner[question] = entry.id
    return problems


def _read(path: Path, *keys: str) -> dict[str, Any]:
    """Read a YAML file that must have these keys."""
    try:
        with path.open(encoding="utf-8") as lines:
            document = yaml.safe_load(lines)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise KnowledgeError(f"cannot read {path}: {error}") from error
    if not isinstance(document, dict):
        raise KnowledgeError(f"{path.name} is not a mapping")
    missing = [key for key in keys if key not in document]
    if missing:
        raise KnowledgeError(f"{path.name} has no {', '.join(missing)}")
    return document


def _entries(path: Path, document: Mapping[str, Any], **more: str | None) -> Iterator[Entry]:
    """The entries of a file, with what the file says about all of them."""
    for number, fields in enumerate(document["entries"] or (), start=1):
        name = f"entry {number}"
        if isinstance(fields, dict):
            name, fields = fields.get("id", name), fields | more
        yield _record(Entry, fields, f"{path.name}, {name}")


def _record[R: Strict](kind: type[R], fields: object, place: str) -> R:
    """Build a record. If it has mistakes, name the place and every one of them."""
    try:
        return kind.model_validate(fields)
    except ValidationError as error:
        problems = [f"{'.'.join(map(str, p['loc']))}: {p['msg']}" for p in error.errors()]
        raise KnowledgeError(f"{place}: {'; '.join(problems)}") from error


def _put[T](known: dict[str, T], key: str, value: T, path: Path) -> None:
    if key in known:
        raise KnowledgeError(f"{key} appears twice, the second time in {path.name}")
    known[key] = value
