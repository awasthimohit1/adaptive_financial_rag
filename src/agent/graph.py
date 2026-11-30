from typing import TypedDict, List
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from phoenix.otel import register
from openinference.instrumentation.langchain import LangChainInstrumentor

from src.config import OLLAMA_MODEL, PHOENIX_PROJECT_NAME
from src.retrieval.hybrid_search import retrieve_and_rerank

# Initialize Arize Phoenix tracing (viewable at http://localhost:6006)
tracer_provider = register(project_name=PHOENIX_PROJECT_NAME)
LangChainInstrumentor().instrument(tracer_provider=tracer_provider)

llm = ChatOllama(model=OLLAMA_MODEL, temperature=0)


class AgentState(TypedDict):
    question: str
    sub_queries: List[str]
    documents: List[str]
    rewrite_count: int
    generation: str


class SubQueries(BaseModel):
    queries: List[str] = Field(description="1 to 3 focused sub-queries to answer the financial question")


def decompose_query(state: AgentState):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Decompose complex financial questions into 1-3 atomic search queries. Preserve company names, years, and metrics."),
        ("human", "{question}"),
    ])
    chain = prompt | llm.with_structured_output(SubQueries)
    result = chain.invoke({"question": state["question"]})
    queries = result.queries if result and result.queries else [state["question"]]
    return {"sub_queries": queries, "rewrite_count": state.get("rewrite_count", 0)}


def retrieve_node(state: AgentState):
    docs = []
    seen = set()
    for q in state["sub_queries"]:
        hits = retrieve_and_rerank(q, top_k=3)
        for h in hits:
            if h["score"] >= 0.35 and h["text"] not in seen:
                seen.add(h["text"])
                docs.append(h["text"])
    return {"documents": docs}


def route_after_grading(state: AgentState):
    if len(state["documents"]) == 0 and state["rewrite_count"] < 2:
        return "rewrite"
    return "generate"


def rewrite_query(state: AgentState):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "The previous retrieval returned low relevance. Rewrite the financial query using formal SEC 10-K accounting terms. Return only the rewritten query."),
        ("human", "Original question: {question}\nPrevious queries: {sub_queries}"),
    ])
    rewritten = (prompt | llm).invoke({
        "question": state["question"],
        "sub_queries": ", ".join(state["sub_queries"]),
    }).content.strip()
    return {"sub_queries": [rewritten], "rewrite_count": state["rewrite_count"] + 1}


def generate_answer(state: AgentState):
    if not state["documents"]:
        return {"generation": "Insufficient relevant context found in the indexed SEC filings to answer this question."}

    context = "\n\n---\n\n".join([f"[Source {i + 1}]\n{doc}" for i, doc in enumerate(state["documents"])])
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the financial question strictly using the provided SEC filing excerpts. Cite [Source X] for every figure. Do not guess or extrapolate."),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ])
    response = (prompt | llm).invoke({"context": context, "question": state["question"]})
    return {"generation": response.content}


builder = StateGraph(AgentState)
builder.add_node("decompose", decompose_query)
builder.add_node("retrieve", retrieve_node)
builder.add_node("rewrite", rewrite_query)
builder.add_node("generate", generate_answer)

builder.add_edge(START, "decompose")
builder.add_edge("decompose", "retrieve")
builder.add_conditional_edges("retrieve", route_after_grading, {"rewrite": "rewrite", "generate": "generate"})
builder.add_edge("rewrite", "retrieve")
builder.add_edge("generate", END)

crag_app = builder.compile()