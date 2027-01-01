from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class State(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    # Frozen once per turn: requested/effective local dates and permitted documents.
    temporal: dict[str, Any]
    intent: str
    rewritten_query: str
    sub_queries: list[str]
    plan: dict[str, Any]
    retrieval_attempts: int
    retrieve_chunks: list[dict[str, Any]]
    documents: list[dict[str, Any]]
    context_docs: list[dict[str, Any]]
    evidence: str
    answer: str
    citations: list[dict[str, str]]
    grounded: bool
    refused: bool
    unsupported_claims: list[str]
    last_error: str
    # User-facing reason when the model service (not the evidence) failed.
    model_error: str
    # What failed (services.model_clients.ERROR_KINDS): decides whether the UI offers a retry.
    error_kind: str
    # The fact check could not run (rate limit, network); the answer is shown unverified.
    check_skipped: bool
    # How the answer was checked: "cited" (cited statements vs. the passages they cite),
    # "full" (whole answer vs. all evidence), "citations" (fast mode: citations only),
    # "nli" (local ONNX NLI verifier) or "<mode>+insufficient".
    check_mode: str
    # What the multi-document answer steps did (rag_agent/multidoc_answer.py): "dated"
    # (passages with a file date), "conclusion" (model / derived / asked / missing / …),
    # "short_citations" (expanded numeric evidence markers).
    answer_steps: dict[str, Any]
    # "fact" | "multi" | "explain" | "compare" ("summary" for a whole file): how many passages
    # are kept, the context budget and the answer length (answering.PROFILES).
    answer_profile: str
    # "Ask within this file/folder": retrieval is limited to these documents (empty = all).
    # Sent with every request, never carried over from an earlier turn.
    scope_doc_ids: list[str]
    # Result of a find_file question: ranked files with their best passages.
    files: list[dict[str, Any]]
    file_search: dict[str, Any]
    # A question about one file as a whole (rag_agent/document_nodes.py): the file; what was
    # read of it; and a question waiting for the reply on the next turn ("哪一份？").
    target_file: dict[str, Any]
    coverage: dict[str, Any]
    pending_file: dict[str, Any]
    # The node already wrote the whole reply (a question back, or why it cannot read the file).
    turn_done: bool
    # Replies offered as follow-ups for a question this turn asked back.
    choices: list[str]
    table_query: dict[str, Any]
    table_fallback: bool
    # Files the previous turn cited, found or summarized: a follow-up question searches them
    # as well and slightly prefers them (settings.history_prior; retrieval/multipart.py).
    recent_doc_ids: list[str]
