"""A small web service around the assistant, with one page to talk to it."""

from __future__ import annotations

from importlib.resources import files

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from kadry.assistant import Assistant, Reply
from kadry.knowledge import KnowledgeError

# The page brings everything it needs, so the browser may load nothing from elsewhere.
POLICY = (
    "default-src 'none'; connect-src 'self'; img-src data:; "
    "style-src 'unsafe-inline'; script-src 'unsafe-inline'"
)


class Question(BaseModel):
    """What an employee typed, and where the employee works."""

    company: str
    question: str = Field(min_length=1, max_length=500)


class CompanyInfo(BaseModel):
    """What the page shows about a company."""

    id: str
    name: str
    about: str
    contact: str


def create_app(assistant: Assistant) -> FastAPI:
    """Build the service for one assistant."""
    app = FastAPI(title="kadry", docs_url="/api/docs", openapi_url="/api/openapi.json")
    page = (files("kadry") / "page.html").read_text(encoding="utf-8")

    @app.exception_handler(KnowledgeError)
    def not_found(_: Request, error: KnowledgeError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=404)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def show_page() -> HTMLResponse:
        return HTMLResponse(page, headers={"Content-Security-Policy": POLICY})

    @app.get("/api/health")
    def health() -> dict[str, int]:
        return {"entries": sum(1 for _ in assistant.base.entries())}

    @app.get("/api/companies")
    def companies() -> list[CompanyInfo]:
        return [
            CompanyInfo(id=c.id, name=c.name, about=c.about, contact=c.contact)
            for c in assistant.base.companies.values()
        ]

    @app.post("/api/ask")
    def ask(asked: Question) -> Reply:
        """Answer, ask back with three options, or decline."""
        return assistant.ask(asked.question, asked.company)

    @app.get("/api/companies/{company}/entries/{entry_id}")
    def show(company: str, entry_id: str) -> Reply:
        """The answer behind an option. Entries of other companies do not exist here."""
        return assistant.show(entry_id, company)

    @app.post("/api/none-of-these")
    def none_of_these(asked: Question) -> Reply:
        """None of the options was right: note the question and name a person to ask."""
        return assistant.decline(asked.question, asked.company)

    return app
