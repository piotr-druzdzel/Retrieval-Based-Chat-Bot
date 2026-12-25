"""Try the law check on real amendments and write results/law.json.

The Journal of Laws printed the whole Labour Code as it stood on 7 February 2025, and seven acts
have changed it since. The check compares that text with the lock file and should name exactly the
cited articles that these acts changed. Needs the network, but no model.
"""

from __future__ import annotations

import json
import re

from benchmark import ROOT, save
from kadry.knowledge import load
from kadry.law import body_text, changed_units, cited, fetch, load_lock, read_provisions

BEFORE = "DU/2025/277"


def journal_text(act: str) -> bytes:
    _, year, position = act.split("/")
    return fetch(f"{act}/text/O/D{year}{int(position):04d}.pdf")


def amends(text: str, unit: str) -> bool:
    """Whether an act changes an article (`w art. 94`) or writes it anew (`„Art. 94`).

    A raised number, as in article 302^2, cannot be the number of an article of the act itself.
    """
    number = re.escape(unit.removeprefix("art. "))
    new = "Art" if "^" in unit else "„Art"
    return re.search(rf"(?:\bw art|{new})\. {number}(?!\w|\^)", text) is not None


if __name__ == "__main__":
    base, locked = load(ROOT / "knowledge"), load_lock(ROOT / "knowledge")
    now = locked["KP"]
    since = json.loads(fetch(BEFORE))["legalStatusDate"]
    before = read_provisions(journal_text(BEFORE))
    changed = [unit for unit in now.provisions if unit not in before]
    changed += changed_units(
        {unit: before[unit] for unit in before if unit in now.provisions}, now.provisions
    )
    record = json.loads(fetch(base.acts["KP"].act))
    amending = {
        row["id"]: body_text(journal_text(row["id"]))
        for row in record["references"]["Akty zmieniające"]
        if since < row["date"] <= now.date
    }
    entries = cited(base.entries())["KP"]
    save(
        "law.json",
        {
            "act": base.acts["KP"].name,
            "from": since,
            "to": now.date,
            "cited_articles": len(now.provisions),
            "amending_acts": sorted(amending),
            "changed": {
                unit: {
                    "entries": entries[unit],
                    "amended_by": [act for act in sorted(amending) if amends(amending[act], unit)],
                }
                for unit in now.provisions
                if unit in changed
            },
            "acts": len(locked),
            "all_cited_articles": sum(len(act.provisions) for act in locked.values()),
        },
    )
