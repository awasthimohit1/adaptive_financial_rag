import json
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
from src.agent.graph import crag_app
from src.config import OLLAMA_MODEL, EMBEDDING_MODEL, RERANKER_MODEL
from src.retrieval.hybrid_search import get_indexed_catalog

app = FastAPI(title="LedgerLens API")


class ChatRequest(BaseModel):
    question: str


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return Path("frontend/index.html").read_text(encoding="utf-8")


@app.get("/api/meta")
def get_meta():
    samples = []
    eval_path = Path("data/eval_set.json")
    if eval_path.exists():
        samples = json.loads(eval_path.read_text(encoding="utf-8"))[:6]
    return {
        "models": {
            "llm": OLLAMA_MODEL,
            "embedder": EMBEDDING_MODEL.split("/")[-1],
            "reranker": RERANKER_MODEL.split("/")[-1],
        },
        "catalog": get_indexed_catalog(),
        "samples": samples,
    }


@app.post("/api/chat")
def chat_stream(req: ChatRequest):
    def event_stream():
        state_acc = {
            "question": req.question,
            "intent": "",
            "direct_response": "",
            "target_company": None,
            "target_year": None,
            "sub_queries": [],
            "documents": [],
            "rewrite_count": 0,
            "generation": "",
        }
        try:
            for update in crag_app.stream(state_acc, stream_mode="updates"):
                for node_name, node_out in update.items():
                    state_acc.update(node_out)
                    payload = {
                        "type": "node",
                        "node": node_name,
                        "sub_queries": state_acc["sub_queries"],
                        "rewrite_count": state_acc["rewrite_count"],
                        "doc_count": len(state_acc["documents"]),
                    }
                    yield f"data: {json.dumps(payload)}\n\n"

            final_payload = {
                "type": "done",
                "generation": state_acc["generation"],
                "sub_queries": state_acc["sub_queries"],
                "rewrite_count": state_acc["rewrite_count"],
                "documents": state_acc["documents"],
            }
            yield f"data: {json.dumps(final_payload)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )