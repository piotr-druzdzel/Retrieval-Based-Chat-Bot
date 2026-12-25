"""Tie every answer to the exact text of the law it was checked against.

The ELI service of the Polish parliament publishes each act as a PDF. `knowledge/law.lock.json`
records, for every article the knowledge base cites, the page and a fingerprint of its text. When
the law changes, the fingerprints differ, and the entries citing those articles are the ones to
read again.
"""

from __future__ import annotations

import hashlib
import json
import re
import ssl
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from kadry.knowledge import Citation, Entry, KnowledgeBase, KnowledgeError, Strict

ELI = "https://api.sejm.gov.pl/eli/acts"
LOCK = "law.lock.json"
MISSING = "Reading the official texts needs two more libraries. Run `uv sync --extra law`."

PRINTED_ON = re.compile(r"\d{4}-\d{2}-\d{2}")
JOURNAL = re.compile(r"podstawie: ?t\.j\. ?Dz\. ?U\. z (\d{4}) ?r\. ?poz\. (\d+)")
RUNNING_HEAD = re.compile(r"©Kancelaria Sejmu.*|\d{4}-\d{2}-\d{2}|Dziennik Ustaw – \d+ – .*")
HEADING = re.compile(r"(?:DZIAŁ|Dział|ROZDZIAŁ|Rozdział|ODDZIAŁ|Oddział|TYTUŁ|KSIĘGA) \w+")
UNIT = re.compile(r"[<\[]?(Art\.|§) (\d+[a-z]*(?:\^\d+[a-z]*)?)\.(?= |$)")

PUBLISHED = re.compile(r"\(Dz\. ?U\. [^()]*\)")

Fetch = Callable[[str], bytes]


class Provision(Strict):
    """Where an article stands in the official PDF, and a fingerprint of its text."""

    page: int
    sha256: str


class LockedAct(Strict):
    """An act as it was when the answers were checked."""

    changed: str  # when the parliament's record of the act last changed
    date: str  # the day the text shows: of the running text, or of its publication
    journal: str  # the Journal of Laws the text is based on
    provisions: dict[str, Provision]


@dataclass(frozen=True)
class Source:
    """A citation that a reader can follow."""

    act: str
    place: str
    link: str
    journal: str
    date: str


@dataclass(frozen=True)
class Change:
    """A difference between the lock file and the law today, and the entries it concerns."""

    act: str
    what: str
    entries: tuple[str, ...]


def fetch(path: str) -> bytes:
    """Download a document of the ELI service.

    Its certificate comes from a Polish authority that some systems do not know, so the list of
    authorities kept by Mozilla is used next to that of the system.
    """
    try:
        import certifi
    except ImportError as error:
        raise KnowledgeError(MISSING) from error
    context = ssl.create_default_context()
    context.load_verify_locations(certifi.where())
    request = Request(f"{ELI}/{path}", headers={"User-Agent": "kadry"})
    try:
        with urlopen(request, timeout=60, context=context) as response:
            content: bytes = response.read()
    except OSError as error:
        raise KnowledgeError(f"cannot read {request.full_url}: {error}") from error
    return content


def load_lock(folder: Path) -> dict[str, LockedAct]:
    """Read the lock file that lies next to the knowledge base."""
    try:
        document = json.loads((folder / LOCK).read_text(encoding="utf-8"))
        return {code: LockedAct(**fields) for code, fields in document.items()}
    except (OSError, ValueError, TypeError) as error:
        raise KnowledgeError(f"cannot read {folder / LOCK}: {error}") from error


def save_lock(folder: Path, locked: Mapping[str, LockedAct]) -> None:
    """Write the lock file."""
    document = {code: act.model_dump() for code, act in locked.items()}
    text = json.dumps(document, ensure_ascii=False, indent=1)
    (folder / LOCK).write_text(text + "\n", encoding="utf-8")


def cited(entries: Iterable[Entry]) -> dict[str, dict[str, list[str]]]:
    """For every act and article, the ids of the entries that cite it."""
    result: dict[str, dict[str, list[str]]] = {}
    for entry in entries:
        for citation in map(Citation.parse, entry.basis):
            ids = result.setdefault(citation.act, {}).setdefault(citation.unit, [])
            if entry.id not in ids:
                ids.append(entry.id)
    return result


def sources(entry: Entry, base: KnowledgeBase, locked: Mapping[str, LockedAct]) -> list[Source]:
    """The legal basis of an entry, each with a link to the page of the official text."""
    result = []
    for citation in map(Citation.parse, entry.basis):
        act, text = base.acts[citation.act], locked[citation.act]
        page = text.provisions[citation.unit].page
        result.append(
            Source(
                act=act.name,
                place=citation.label(),
                link=f"{ELI}/{act.text}#page={page}",
                journal=text.journal,
                date=text.date,
            )
        )
    return result


def lock(base: KnowledgeBase, fetch: Fetch = fetch) -> dict[str, LockedAct]:
    """Read the official text of every cited act and note what the lock file needs."""
    result = {}
    wanted = cited(base.entries())
    for code, act in base.acts.items():
        record = json.loads(fetch(act.act))
        pdf = fetch(act.text)
        date, journal = _edition(act.text, pdf, fetch)
        found = read_provisions(pdf)
        units = sorted(wanted.get(code, {}), key=_natural)
        missing = [unit for unit in units if unit not in found]
        if missing:
            raise KnowledgeError(f"{act.text} has no {', '.join(missing)}")
        result[code] = LockedAct(
            changed=record["changeDate"],
            date=date,
            journal=journal,
            provisions={unit: found[unit] for unit in units},
        )
    return result


def changes(
    base: KnowledgeBase, locked: Mapping[str, LockedAct], fetch: Fetch = fetch
) -> list[Change]:
    """Compare the law today with the lock file.

    The parliament's record of an act says when it last changed, so an act is downloaded again only
    if that date differs from the lock file.
    """
    result = []
    for code, units in cited(base.entries()).items():
        act, old = base.acts[code], locked[code]
        everyone = tuple(dict.fromkeys(entry for ids in units.values() for entry in ids))
        record = json.loads(fetch(act.act))
        if record.get("inForce") != "IN_FORCE":
            result.append(Change(code, "is no longer in force", everyone))
        elif record["changeDate"] != old.changed:
            if "/U/" not in act.text:  # not a running text: a change means a new document
                result.append(Change(code, f"has a new record of {record['changeDate']}", everyone))
                continue
            result += [
                Change(code, f"{unit} has changed", tuple(units[unit]))
                for unit in changed_units(old.provisions, read_provisions(fetch(act.text)))
            ]
    return result


def changed_units(old: Mapping[str, Provision], new: Mapping[str, Provision]) -> list[str]:
    """The articles whose text is not the same, or which are gone."""
    return [unit for unit in old if unit not in new or new[unit].sha256 != old[unit].sha256]


def read_provisions(pdf: bytes) -> dict[str, Provision]:
    """Split an official PDF into articles, or into paragraphs if it is a regulation.

    An act under change prints an article twice, as it was and as it will be, and a consolidated
    regulation quotes some paragraphs before it begins. The fingerprint covers every copy, and the
    page is that of the last one.
    """
    lines = list(_lines(pdf))
    mark = "Art." if any(text.startswith("Art. ") for _, text in lines) else "§"
    texts: dict[str, list[str]] = {}
    pages: dict[str, int] = {}
    unit = ""
    for page, text in lines:
        start = UNIT.match(text)
        if start and start[1] == mark:
            unit = f"{mark.lower()} {start[2]}"
            pages[unit] = page
        elif HEADING.fullmatch(text):
            unit = ""
        if unit:
            texts.setdefault(unit, []).append(text)
    return {
        unit: Provision(page=pages[unit], sha256=fingerprint("\n".join(parts)))
        for unit, parts in texts.items()
    }


def fingerprint(text: str) -> str:
    """A hash of what an article says, not of how it is printed.

    Left out are spaces, line breaks and hyphens, the brackets that announce a change, and the
    references to the Journal of Laws, which are updated whenever a quoted act is published again.
    """
    text = PUBLISHED.sub("", " ".join(text.split()))
    plain = re.sub(r"[\s\x00-\x1f\u00ad\u2010-\u2014<>^\[\]-]+", "", text)
    return hashlib.sha256(plain.encode()).hexdigest()[:16]


def body_text(pdf: bytes) -> str:
    """The text of an official PDF without footnotes and page headers."""
    return re.sub(r"\x02 ?", "", " ".join(text for _, text in _lines(pdf)))


def _lines(pdf: bytes) -> Iterator[tuple[int, str]]:
    """The lines of the body text with their page numbers; `^` marks a superscript.

    The size of the letters tells the parts of a page apart: footnotes and page headers are smaller
    than the body, superscripts and footnote marks are smaller still.
    """
    pages = _characters(pdf)
    sizes = Counter(size for page in pages for char, size in page if not char.isspace())
    body = sizes.most_common(1)[0][0]
    for number, page in enumerate(pages, start=1):
        text = "".join(_body_text(page, body))
        for line in re.sub(r"(\^\w+)\n+ ?\.", r"\1.", text).split("\n"):
            line = " ".join(line.split())
            if line and not RUNNING_HEAD.fullmatch(line):
                yield number, line


def _body_text(page: list[tuple[str, float]], body: float) -> Iterator[str]:
    line: list[tuple[str, float]] = []
    for char, size in [*page, ("\n", 0.0)]:
        if char != "\n":
            line.append((char, size))
            continue
        largest = max((s for c, s in line if not c.isspace()), default=0.0)
        if largest >= body or largest < 0.75 * body:
            small = ""
            for c, s in line:
                if s < 0.75 * body and not c.isspace():
                    small += c
                else:
                    yield _superscript(small) + c
                    small = ""
            yield _superscript(small) + "\n"
        line = []


def _superscript(text: str) -> str:
    """Write `[1]` and a raised `1` as `^1`, and drop footnote marks such as `13)`."""
    match = re.fullmatch(r"\[?(\d+[a-z]*)\]?", text)
    if match:
        return f"^{match[1]}"
    return "" if text.endswith(")") else text


def _characters(pdf: bytes) -> list[list[tuple[str, float]]]:
    """Every character of every page with the size of its font."""
    try:
        import pypdfium2
        from pypdfium2 import raw
    except ImportError as error:
        raise KnowledgeError(MISSING) from error
    result = []
    document: Any = pypdfium2.PdfDocument(pdf)
    for page in document:
        text = page.get_textpage()
        result.append(
            [
                (
                    chr(raw.FPDFText_GetUnicode(text.raw, i)).replace("\r", ""),
                    round(raw.FPDFText_GetFontSize(text.raw, i), 1),
                )
                for i in range(text.count_chars())
            ]
        )
    return result


def _edition(path: str, pdf: bytes, fetch: Fetch) -> tuple[str, str]:
    """The date of a text and the Journal of Laws it is based on."""
    if "/U/" in path:
        page = "".join(char for char, _ in _characters(pdf)[0])
        date, journal = PRINTED_ON.search(page), JOURNAL.search(" ".join(page.split()))
        if date is None or journal is None:
            raise KnowledgeError(f"{path} does not say which state of the law it shows")
        return date[0], f"Dz.U. z {journal[1]} r. poz. {journal[2]}"
    act = path.split("/text/")[0]
    _, year, position = act.split("/")
    return json.loads(fetch(act))["promulgation"], f"Dz.U. z {year} r. poz. {position}"


def _natural(unit: str) -> list[int | str]:
    """Sort article 9 before article 10, and 29 before 29^1."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", unit)]
