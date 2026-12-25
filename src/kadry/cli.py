"""The command line: ask, chat, serve the web page, read the gaps, check the law."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from kadry.assistant import NOT_ADVICE, Assistant, Card, Reply
from kadry.encoder import MissingModels
from kadry.gaps import ALIKE, GapLog, report
from kadry.knowledge import KnowledgeBase, KnowledgeError, load
from kadry.law import changes, cited, load_lock, lock, save_lock
from kadry.policy import Action
from kadry.settings import DEFAULT, METHODS, create, load_settings


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command and return the exit code."""
    arguments = _parser().parse_args(argv)
    try:
        code: int = arguments.run(arguments, load(arguments.knowledge))
    except (KnowledgeError, MissingModels) as error:
        print(f"kadry: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:  # Ctrl+C is a normal way to leave a conversation
        print()
        return 130
    return code


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--knowledge",
        type=Path,
        default=Path("knowledge"),
        help="folder of the knowledge base (default: ./knowledge)",
    )
    answering = argparse.ArgumentParser(add_help=False)
    answering.add_argument(
        "--method", choices=METHODS, default=DEFAULT, help=f"how to search (default: {DEFAULT})"
    )
    answering.add_argument(
        "--log",
        type=Path,
        default=Path("data/gaps.jsonl"),
        help="where questions without an answer are kept (default: ./data/gaps.jsonl)",
    )
    company = argparse.ArgumentParser(add_help=False)
    company.add_argument("--company", default="zawias", help="whose employee asks")

    parser = argparse.ArgumentParser(
        prog="kadry", description="Answers HR questions in Polish from an approved knowledge base."
    )
    commands = parser.add_subparsers(required=True, metavar="command")

    ask = commands.add_parser("ask", parents=[common, answering, company], help="ask one question")
    ask.add_argument("question")
    ask.set_defaults(run=_ask)

    chat = commands.add_parser("chat", parents=[common, answering, company], help="keep asking")
    chat.set_defaults(run=_chat)

    serve = commands.add_parser("serve", parents=[common, answering], help="start the web page")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(run=_serve)

    gaps = commands.add_parser(
        "gaps", parents=[common], help="group the questions that got no answer"
    )
    gaps.add_argument("--log", type=Path, default=Path("data/gaps.jsonl"))
    gaps.add_argument("--method", choices=ALIKE, default=DEFAULT)
    gaps.set_defaults(run=_gaps)

    check = commands.add_parser(
        "check", parents=[common], help="look for contradictions in the knowledge base"
    )
    check.set_defaults(run=_check)

    law = commands.add_parser(
        "law", parents=[common], help="compare the answers with the law as it is today"
    )
    law.add_argument(
        "action",
        choices=("check", "update"),
        help="check: name the answers to read again; update: note the text of today",
    )
    law.set_defaults(run=_law)
    return parser


def _assistant(arguments: argparse.Namespace, base: KnowledgeBase) -> Assistant:
    setting = load_settings()[arguments.method]
    return Assistant(
        base,
        load_lock(arguments.knowledge),
        create(arguments.method, setting.parameters),
        setting.policy,
        GapLog(arguments.log),
    )


def _ask(arguments: argparse.Namespace, base: KnowledgeBase) -> int:
    base.company(arguments.company)
    reply = _assistant(arguments, base).ask(arguments.question, arguments.company)
    print(render(reply))
    return 0


def _chat(arguments: argparse.Namespace, base: KnowledgeBase) -> int:
    company = base.company(arguments.company)
    assistant = _assistant(arguments, base)
    print(f"{company.name}. Napisz pytanie; pusta linia kończy rozmowę.")
    while question := _read("\n> "):
        reply = assistant.ask(question, company.id)
        print(render(reply))
        if reply.action is Action.ASK:
            choice = _read("numer: ")
            if choice in {str(i) for i in range(1, len(reply.options) + 1)}:
                reply = assistant.show(reply.options[int(choice) - 1].id, company.id)
            else:
                reply = assistant.decline(question, company.id)
            print("\n" + render(reply))
    return 0


def _read(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


def render(reply: Reply) -> str:
    """A reply as plain text."""
    if reply.card is not None:
        return f"{_card(reply.card)}\n\n{NOT_ADVICE}"
    lines = [reply.message]
    lines += [f"  {i}  {option.title}" for i, option in enumerate(reply.options, start=1)]
    if reply.options:
        lines.append("  0  Żaden z nich")
    if reply.contact:
        lines.append(f"Zapytaj człowieka: {reply.contact}")
    return "\n".join(lines)


def _card(card: Card) -> str:
    lines = [card.title + (f" ({card.company})" if card.company else ""), card.answer]
    if card.sources:
        lines.append("")
        lines += [f"{source.act}, {source.place}: {source.link}" for source in card.sources]
    if card.general:
        lines += ["", "Co mówi prawo:", _card(card.general)]
    return "\n".join(lines)


def _serve(arguments: argparse.Namespace, base: KnowledgeBase) -> int:
    import uvicorn

    from kadry.api import create_app

    app = create_app(_assistant(arguments, base))
    print(f"http://{arguments.host}:{arguments.port} (Ctrl+C stops it)", flush=True)
    uvicorn.run(app, host=arguments.host, port=arguments.port, log_level="warning")
    return 0


def _gaps(arguments: argparse.Namespace, base: KnowledgeBase) -> int:
    rows = GapLog(arguments.log).read()
    if not rows:
        print(f"No questions without an answer in {arguments.log}.")
        return 0
    method = create(arguments.method, load_settings()[arguments.method].parameters)
    print(report(rows, method, ALIKE[arguments.method]))
    return 0


def _check(arguments: argparse.Namespace, base: KnowledgeBase) -> int:
    locked = load_lock(arguments.knowledge)
    wanted = cited(base.entries())
    missing = [
        f"{act} {unit}"
        for act, units in wanted.items()
        for unit in units
        if act not in locked or unit not in locked[act].provisions
    ]
    if missing:
        raise KnowledgeError(f"run `kadry law update`, not in the lock file: {', '.join(missing)}")
    entries = list(base.entries())
    questions = sum(len(entry.questions) for entry in entries)
    places = sum(len(units) for units in wanted.values())
    print(
        f"{len(entries)} entries, {questions} example questions, {places} articles of the law: OK"
    )
    return 0


def _law(arguments: argparse.Namespace, base: KnowledgeBase) -> int:
    if arguments.action == "update":
        save_lock(arguments.knowledge, lock(base))
        print("Noted the text of every cited article as it is today.")
        return 0
    found = changes(base, load_lock(arguments.knowledge))
    for change in found:
        print(f"{base.acts[change.act].name}: {change.what}")
        print(f"    read again: {', '.join(change.entries)}")
    if not found:
        print("No cited article has changed.")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
