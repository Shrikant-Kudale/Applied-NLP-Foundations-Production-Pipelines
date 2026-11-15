"""FastAPI endpoints for the ticket-triage platform.  Run: uvicorn api:app --port 8000"""
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from triage.engine import TriageEngine

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["engine"] = TriageEngine()
    state["english_corpus"] = []
    yield


app = FastAPI(title="Customer Intelligence & Ticket Triage", version="1.0.0", lifespan=lifespan)


class Ticket(BaseModel):
    ticket_id: str = Field(min_length=1)
    text: str = Field(min_length=3, max_length=5000)


class BatchRequest(BaseModel):
    tickets: List[Ticket] = Field(min_length=1, max_length=100)


@app.get("/health")
def health():
    return {"status": "ok", "indexed_tickets": len(state["engine"].dups.ids)}


@app.post("/triage")
def triage(ticket: Ticket):
    result = state["engine"].process(ticket.ticket_id, ticket.text)
    state["english_corpus"].append(result["english_text"])
    return result


@app.post("/triage/batch")
def triage_batch(req: BatchRequest):
    results = state["engine"].process_batch([t.model_dump() for t in req.tickets])
    state["english_corpus"].extend(r["english_text"] for r in results)
    return {"count": len(results), "results": results}


@app.post("/duplicates")
def duplicates(ticket: Ticket):
    return {"matches": state["engine"].dups.find(ticket.text, k=5)}


@app.get("/trends")
def trends(min_docs: int = 12):
    corpus = state["english_corpus"]
    if len(corpus) < min_docs:
        raise HTTPException(status_code=400, detail=f"Need at least {min_docs} processed tickets, have {len(corpus)}.")
    return {"topics": TriageEngine.trend_report(corpus)}
