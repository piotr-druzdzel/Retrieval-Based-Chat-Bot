"""The assistant: a question goes in, an answer, three options or "I don't know" comes out."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from kadry.gaps import GapLog
from kadry.index import Index
from kadry.knowledge import Entry, KnowledgeBase, KnowledgeError
from kadry.law import LockedAct, Source, sources
from kadry.methods import Method
from kadry.policy import Action, Policy
from kadry.text import fold

ASK = "Mam kilka podobnych tematów. O który chodzi?"
DECLINE = "Nie znam odpowiedzi na to pytanie i nie będę zgadywać."
NOTED = "Zapisuję treść pytania, bez informacji o tym, kto pyta, żeby uzupełnić bazę."
EMPTY = "Napisz, proszę, o co chcesz zapytać."
NOT_ADVICE = "To ogólna informacja, a nie porada prawna."


@dataclass(frozen=True)
class Card:
    """An approved answer, ready to be shown."""

    id: str
    title: str
    answer: str
    company: str | None  # whose rule this is, or nothing if it is the law for everybody
    sources: tuple[Source, ...]
    general: Card | None  # what the law says, next to a company's own rule


@dataclass(frozen=True)
class Option:
    """An entry the assistant offers when it asks back."""

    id: str
    title: str


@dataclass(frozen=True)
class Reply:
    """What the assistant says to one question."""

    action: Action
    message: str = ""
    card: Card | None = None
    options: tuple[Option, ...] = ()
    contact: str = ""


class Assistant:
    """Answers questions of employees from the entries their company may see."""

    def __init__(
        self,
        base: KnowledgeBase,
        locked: Mapping[str, LockedAct],
        method: Method,
        policy: Policy,
        log: GapLog | None = None,
    ) -> None:
        self.locked = locked
        self.index = Index(base, method)
        self.policy = policy
        self.log = log

    @property
    def base(self) -> KnowledgeBase:
        """The knowledge base with everything that was added since the start."""
        return self.index.base

    def ask(self, question: str, company: str) -> Reply:
        """Answer, ask back or decline."""
        if not fold(question):
            return Reply(Action.DECLINE, EMPTY)
        decision = self.policy.decide(self.index.rank(question, company))
        if decision.action is Action.ANSWER:
            return Reply(Action.ANSWER, card=self._card(decision.hits[0].entry))
        if decision.action is Action.ASK:
            options = tuple(Option(hit.entry.id, hit.entry.title) for hit in decision.hits)
            return Reply(Action.ASK, ASK, options=options)
        return self.decline(question, company)

    def show(self, entry_id: str, company: str) -> Reply:
        """The answer that the employee chose from the options."""
        entry = self.base.view(company).get(entry_id)
        if entry is None:
            raise KnowledgeError(f"{company} has no entry {entry_id!r}")
        return Reply(Action.ANSWER, card=self._card(entry))

    def decline(self, question: str, company: str) -> Reply:
        """Admit not knowing, name a person to ask, and note the question for the editor."""
        contact = self.base.company(company).contact
        if self.log is None:
            return Reply(Action.DECLINE, DECLINE, contact=contact)
        closest = self.index.rank(question, company, top=1)[0].entry.id
        self.log.add(company, question, closest)
        return Reply(Action.DECLINE, f"{DECLINE} {NOTED}", contact=contact)

    def _card(self, entry: Entry) -> Card:
        general = self.base.general_rule(entry)
        return Card(
            id=entry.id,
            title=entry.title,
            answer=entry.answer.strip(),
            company=self.base.company(entry.company).name if entry.company else None,
            sources=tuple(sources(entry, self.base, self.locked)),
            general=self._card(general) if general else None,
        )
