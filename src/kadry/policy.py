"""Answer, ask back or admit not knowing: the decision that keeps wrong answers rare."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from kadry.index import Hit

OPTIONS = 3


class Action(StrEnum):
    """What the assistant does with a question."""

    ANSWER = "answer"
    ASK = "ask"
    DECLINE = "decline"


@dataclass(frozen=True)
class Decision:
    """The action and the entries it needs: one for an answer, three to choose from, or none."""

    action: Action
    hits: tuple[Hit, ...]


@dataclass(frozen=True)
class Policy:
    """Three thresholds on the scores of the ranked entries.

    The best entry is the answer if it scores at least `answer_at` and leads the second one by at
    least `lead`. Otherwise the assistant shows the best three entries and asks which one is meant,
    as long as the best scores at least `ask_at`. Below that it says that it does not know.
    """

    answer_at: float
    lead: float
    ask_at: float

    def decide(self, hits: Sequence[Hit]) -> Decision:
        """Decide on the ranked entries of one question."""
        if not hits:
            return Decision(Action.DECLINE, ())
        second = hits[1].score if len(hits) > 1 else float("-inf")
        action = self.action(hits[0].score, second)
        shown = {Action.ANSWER: 1, Action.ASK: OPTIONS, Action.DECLINE: 0}[action]
        return Decision(action, tuple(hits[:shown]))

    def action(self, best: float, second: float) -> Action:
        """The same decision from the two highest scores."""
        if best >= self.answer_at and best - second >= self.lead:
            return Action.ANSWER
        return Action.ASK if best >= self.ask_at else Action.DECLINE
