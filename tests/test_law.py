"""The law check, tried on a small act that is printed for the test."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from datetime import date

import pytest

from conftest import entry
from kadry.knowledge import KnowledgeBase, KnowledgeError
from kadry.law import (
    ELI,
    LockedAct,
    changed_units,
    changes,
    cited,
    fingerprint,
    lock,
    read_provisions,
    sources,
)

ACT, TEXT = "DU/1974/141", "DU/1974/141/text/U/D19740141Lj.pdf"
HEAD = "©Kancelaria Sejmu s. 1/2\n2026-11-18\nna podstawie: t.j.\nDz. U. z 2026 r. poz. 1245"
FIRST = "Art. 1. Pracownik ma prawo do urlopu.\n§ 2. Urlop trwa 20 dni.\nArt. 2. Drugi przepis."
SECOND = "Art. 2^1. Przepis dodany.\nArt. 10. Ostatni przepis."


def piece(text: str, x: float, y: float, size: int) -> bytes:
    code = text.encode("cp1252", "replace").replace(b"(", rb"\(").replace(b")", rb"\)")
    return f"/F1 {size} Tf 1 0 0 1 {x} {y} Tm (".encode() + code + b") Tj "


def drawn(line: str, y: float, size: int) -> bytes:
    """A line of Courier, whose letters are all 0.6 wide. A digit after `^` is small and raised."""
    result, x = b"", 50.0
    for i, part in enumerate(line.split("^")):
        for text, scale, raised in (
            [(part[0], 7, 4), (part[1:], size, 0)] if i else [(part, size, 0)]
        ):
            result += piece(text, x, y + raised, scale)
            x += 0.6 * scale * len(text)
    return result


def pdf(*pages: str, note: str = "1) Zmieniony przez art. 5 innej ustawy.") -> bytes:
    """Write a PDF by hand, with the text in size 12 and a footnote in size 9 on every page."""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"",  # the list of pages, when their numbers are known
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>",
    ]
    for page in pages:
        lines = [drawn(line, 780 - 20 * i, 12) for i, line in enumerate(page.split("\n"))]
        stream = b"BT " + b"".join([*lines, drawn(note, 60, 9)]) + b"ET"
        objects.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream))
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents %d 0 R "
            b"/Resources << /Font << /F1 3 0 R >> >> >>" % len(objects)
        )
    kids = b" ".join(b"%d 0 R" % (5 + 2 * i) for i in range(len(pages)))
    objects[1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(pages))
    document, table = b"%PDF-1.4\n", b"0000000000 65535 f \n"
    for number, body in enumerate(objects, start=1):
        table += b"%010d 00000 n \n" % len(document)
        document += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    size = len(objects) + 1
    trailer = b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF"
    return document + b"xref\n0 %d\n%s" % (size, table) + trailer % (size, len(document))


class Service:
    """Stands in for the ELI service and remembers what was asked for."""

    def __init__(self, documents: Mapping[str, bytes]) -> None:
        self.documents = documents
        self.asked: list[str] = []

    def __call__(self, path: str) -> bytes:
        self.asked.append(path)
        return self.documents[path]


def service(text: bytes, changed: str = "2026-11-18", status: str = "IN_FORCE") -> Service:
    record = {"changeDate": changed, "inForce": status, "promulgation": "1974-07-05"}
    return Service({ACT: json.dumps(record).encode(), TEXT: text})


@pytest.fixture
def citing(small: KnowledgeBase) -> KnowledgeBase:
    shared = {
        "urlop": entry("urlop", "Ile mam dni urlopu?", basis=("KP art. 1 § 2", "KP art. 2^1")),
        "wyplata": entry("wyplata", "Kiedy jest wypłata?", basis=("KP art. 10",)),
    }
    return replace(small, shared=shared)


def test_an_act_is_split_into_articles_with_their_pages() -> None:
    found = read_provisions(pdf(f"{HEAD}\n{FIRST}", SECOND))
    assert {unit: provision.page for unit, provision in found.items()} == {
        "art. 1": 1,
        "art. 2": 1,
        "art. 2^1": 2,
        "art. 10": 2,
    }


def test_only_the_article_that_changed_differs() -> None:
    before = read_provisions(pdf(f"{HEAD}\n{FIRST}", SECOND))
    after = read_provisions(pdf(f"{HEAD}\n{FIRST.replace('20 dni', '26 dni')}", SECOND))
    assert changed_units(before, after) == ["art. 1"]


def test_footnotes_page_breaks_and_line_breaks_do_not_count() -> None:
    before = read_provisions(pdf(f"{HEAD}\n{FIRST}", SECOND))
    moved = f"{HEAD}\n{FIRST}\n{SECOND}".replace("Ostatni przepis", "Ostatni\nprzepis")
    after = read_provisions(pdf(moved, note="2) Inny przypis."))
    assert after["art. 10"].page == 1
    assert changed_units(before, after) == []


def test_an_article_that_is_gone_counts_as_changed() -> None:
    before = read_provisions(pdf(f"{HEAD}\n{FIRST}", SECOND))
    after = read_provisions(pdf(f"{HEAD}\n{FIRST}", "Art. 10. Ostatni przepis."))
    assert changed_units(before, after) == ["art. 2^1"]


def test_an_article_printed_twice_leads_to_its_last_copy() -> None:
    """An announced change stands next to the text in force, each in brackets of its own."""
    now, later = f"{HEAD}\nArt. 1. Przepis.\n[Art. 3. Urlop trwa 20 dni.]", "<Art. 3. Trwa 26 dni.>"
    both = read_provisions(pdf(now, later))
    assert both["art. 3"].page == 2
    for other in (pdf(now), pdf(now, later.replace("26", "27"))):
        assert changed_units(both, read_provisions(other)) == ["art. 3"]


def test_the_fingerprint_sees_words_and_not_typesetting() -> None:
    text = "Art. 5. Pracodawca wypłaca wynagrodzenie do 10. dnia miesiąca."
    assert fingerprint(text) == fingerprint(
        "Art. 5. Praco-\ndawca  wypłaca wynagro\u00addzenie do 10. dnia miesiąca."
    )
    quoted = "ustawy z dnia 1 marca 2020 r. {} stosuje się"
    assert fingerprint(quoted.format("(Dz. U. z 2024 r. poz. 1)")) == fingerprint(
        quoted.format("(Dz. U. z 2026 r. poz. 99)")
    )
    assert fingerprint(text) != fingerprint(text.replace("10.", "20."))


def test_the_lock_notes_the_state_of_the_text(citing: KnowledgeBase) -> None:
    locked = lock(citing, service(pdf(f"{HEAD}\n{FIRST}", SECOND)))["KP"]
    assert (locked.date, locked.journal) == ("2026-11-18", "Dz.U. z 2026 r. poz. 1245")
    assert list(locked.provisions) == ["art. 1", "art. 2^1", "art. 10"]


def test_an_article_that_does_not_exist_cannot_be_locked(citing: KnowledgeBase) -> None:
    with pytest.raises(KnowledgeError, match=r"has no art\. 2\^1, art\. 10"):
        lock(citing, service(pdf(f"{HEAD}\n{FIRST}")))


def test_sources_lead_to_the_page(citing: KnowledgeBase) -> None:
    locked = lock(citing, service(pdf(f"{HEAD}\n{FIRST}", SECOND)))
    first, second = sources(citing.shared["urlop"], citing, locked)
    assert first.place == "art. 1 § 2"
    assert first.link == f"{ELI}/{TEXT}#page=1"
    assert (second.place, second.link) == ("art. 2¹", f"{ELI}/{TEXT}#page=2")


def test_an_act_with_the_same_date_is_not_downloaded(citing: KnowledgeBase) -> None:
    text = pdf(f"{HEAD}\n{FIRST}", SECOND)
    locked = lock(citing, service(text))
    today = service(text)
    assert changes(citing, locked, today) == []
    assert today.asked == [ACT]


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("Drugi przepis", "Drugi, nowy przepis", []),  # nobody cites article 2
        ("20 dni", "26 dni", [("art. 1 has changed", ("urlop",))]),
        ("Ostatni przepis", "Nowy przepis", [("art. 10 has changed", ("wyplata",))]),
    ],
)
def test_a_new_text_names_the_entries_to_read_again(
    citing: KnowledgeBase, old: str, new: str, expected: list[tuple[str, tuple[str, ...]]]
) -> None:
    locked = lock(citing, service(pdf(f"{HEAD}\n{FIRST}", SECOND)))
    newer = pdf(f"{HEAD}\n{FIRST}".replace(old, new), SECOND.replace(old, new))
    found = changes(citing, locked, service(newer, changed="2027-01-01"))
    assert [(change.what, change.entries) for change in found] == expected


def test_an_act_that_lost_its_force_concerns_every_entry(citing: KnowledgeBase) -> None:
    text = pdf(f"{HEAD}\n{FIRST}", SECOND)
    found = changes(citing, lock(citing, service(text)), service(text, status="NOT_IN_FORCE"))
    assert [(change.what, change.entries) for change in found] == [
        ("is no longer in force", ("urlop", "wyplata"))
    ]


def test_every_citation_of_the_knowledge_base_is_in_the_lock_file(
    base: KnowledgeBase, locked: dict[str, LockedAct]
) -> None:
    wanted = {act: set(units) for act, units in cited(base.entries()).items()}
    assert {act: set(record.provisions) for act, record in locked.items()} == wanted
    assert all(date.fromisoformat(act.date) <= date.today() for act in locked.values())
    assert all(place.page > 0 for act in locked.values() for place in act.provisions.values())


def test_every_shared_answer_has_a_source(
    base: KnowledgeBase, locked: dict[str, LockedAct]
) -> None:
    for shared in base.shared.values():
        links = [source.link for source in sources(shared, base, locked)]
        assert links
        assert all(link.startswith("https://api.sejm.gov.pl/eli/acts/DU/") for link in links)
