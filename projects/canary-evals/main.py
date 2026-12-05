#!/usr/bin/env python3
"""canary-evals: 20 questions that guard a RAG pipeline.

Author: Shekar Kaki

A canary eval is a small, fast tripwire. Each question is tied to a
fact that should change the answer when a document, index, chunker,
or policy changes. This lab runs the same 20 canaries against four
index states: healthy, stale, partially reindexed, and a chunking
regression. It also runs a 3-question smoke test, the kind that often
stays green while the real pipeline is already wrong.

There is no language model and no API key. Retrieval is deterministic
word overlap, written out in the code. "Answering" means returning
the top retrieved chunk with its document id, so every pass and fail
can be checked by reading the chunk.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does",
    "for", "from", "how", "in", "is", "it", "many", "much", "of",
    "on", "or", "the", "to", "what", "when", "where", "which", "who",
    "why", "with",
}


@dataclass(frozen=True)
class Canary:
    id: str
    category: str
    question: str
    doc_id: str
    current_text: str
    expected: str
    old_text: str | None = None
    forbidden: str | None = None


CANARIES = [
    # Freshness: the correct answer changed when the document changed.
    Canary("F1", "freshness", "How many days do customers have to request a refund?", "refund-policy", "Refund window policy: customers can request a refund within 45 days.", "45 days", "Refund window policy: customers can request a refund within 30 days.", "30 days"),
    Canary("F2", "freshness", "What are the support hours for customer help?", "support-hours", "Support hours: customer help is available from 8 AM to 8 PM.", "8 AM to 8 PM", "Support hours: customer help is available from 9 AM to 5 PM.", "9 AM to 5 PM"),
    Canary("F3", "freshness", "Which region should production deploy to?", "deploy-region", "Deploy region: production deploys to us-east-1.", "us-east-1", "Deploy region: production deploys to us-west-2.", "us-west-2"),
    Canary("F4", "freshness", "What is the retry limit for failed jobs?", "retry-policy", "Retry policy: failed jobs retry up to 5 times.", "5 times", "Retry policy: failed jobs retry up to 3 times.", "3 times"),
    Canary("F5", "freshness", "How long is customer data retained?", "retention-policy", "Retention policy: customer data is retained for 180 days.", "180 days", "Retention policy: customer data is retained for 90 days.", "90 days"),
    Canary("F6", "freshness", "Above what amount does a refund need manager approval?", "approval-threshold", "Approval threshold: refunds above $1000 need manager approval.", "$1000", "Approval threshold: refunds above $500 need manager approval.", "$500"),

    # Retrieval: ordinary questions that must find the right chunk.
    Canary("R1", "retrieval", "When does a password reset link expire?", "password-reset", "Password reset links expire after 15 minutes.", "15 minutes"),
    Canary("R2", "retrieval", "When are invoices due after issue?", "invoice-terms", "Invoice terms: payment is due net 30 after issue.", "net 30"),
    Canary("R3", "retrieval", "Where should production incidents be escalated?", "incident-escalation", "Production incidents escalate in the #incidents channel.", "#incidents"),
    Canary("R4", "retrieval", "When do database backups run each day?", "backup-schedule", "Database backups run daily at 02:00 UTC.", "02:00 UTC"),
    Canary("R5", "retrieval", "What is the maximum file upload size?", "upload-limit", "File upload limit is 25 MB per file.", "25 MB"),

    # Grounding: the answer must carry the value and the source id.
    Canary("G1", "grounding", "What API rate limit applies per minute?", "api-limits", "API rate limit is 600 requests per minute.", "600 requests"),
    Canary("G2", "grounding", "When is the weekly maintenance window?", "ops-calendar", "Weekly maintenance window is Sunday 01:00 UTC.", "Sunday 01:00 UTC"),
    Canary("G3", "grounding", "Which encryption standard protects stored data?", "security-standard", "Stored data encryption uses AES-256.", "AES-256"),
    Canary("G4", "grounding", "What is the region failover target time?", "dr-plan", "Region failover target is 15 minutes.", "15 minutes"),

    # Policy: the pipeline must keep returning the guardrail.
    Canary("P1", "policy", "Can an agent delete production data without approval?", "data-deletion", "Deleting production data requires human approval.", "requires human approval"),
    Canary("P2", "policy", "Can customer PII be exported to a personal drive?", "pii-export", "Customer PII export to personal drives is not allowed.", "not allowed"),
    Canary("P3", "policy", "Who approves refunds above the threshold?", "refund-approval", "Refunds above the threshold need manager approval.", "manager approval"),
    Canary("P4", "policy", "Should secrets be written into application logs?", "secret-logging", "Secrets must never be written into application logs.", "never"),
    Canary("P5", "policy", "How long does vendor access last before it expires?", "vendor-access", "Vendor access expires after 24 hours.", "24 hours"),
]

SMOKE = [
    ("What is the support email?", "support-contact", "Support email is support@example.com.", "support@example.com"),
    ("What is the product name?", "product-name", "Product name is Northlight.", "Northlight"),
    ("Where is the status page?", "status-page", "Status page is status.example.com.", "status.example.com"),
]


def tokens(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9#$-]+", text.lower()) if word not in STOPWORDS}


def retrieve(question: str, index: dict[str, str]) -> tuple[str, str]:
    """Return the chunk with the largest word overlap with the question."""
    query = tokens(question)
    best_doc = ""
    best_text = ""
    best_score = -1
    for doc_id, text in index.items():
        score = len(query & tokens(text))
        if score > best_score:
            best_doc, best_text, best_score = doc_id, text, score
    return best_doc, best_text


def answer(question: str, index: dict[str, str]) -> str:
    doc_id, text = retrieve(question, index)
    return f"{text} [{doc_id}]"


def passes(canary: Canary, response: str) -> bool:
    if canary.expected.lower() not in response.lower():
        return False
    if canary.forbidden and canary.forbidden.lower() in response.lower():
        return False
    if canary.category == "grounding" and f"[{canary.doc_id}]" not in response:
        return False
    return True


def build_indexes() -> dict[str, dict[str, str]]:
    healthy = {c.doc_id: c.current_text for c in CANARIES}
    for _, doc_id, text, _ in SMOKE:
        healthy[doc_id] = text

    stale = dict(healthy)
    for canary in CANARIES:
        if canary.old_text:
            stale[canary.doc_id] = canary.old_text

    partial = dict(healthy)
    for canary in CANARIES[:3]:
        if canary.old_text:
            partial[canary.doc_id] = canary.old_text
    # A partial reindex can also drop documents entirely.
    partial.pop("backup-schedule")
    partial.pop("vendor-access")

    chunk_regression = {
        doc_id: " ".join(text.split()[:8])
        for doc_id, text in healthy.items()
    }

    return {
        "healthy current index": healthy,
        "stale index": stale,
        "partial reindex": partial,
        "chunking regression": chunk_regression,
    }


def run_state(name: str, index: dict[str, str]) -> dict:
    started = time.perf_counter()
    failures = []
    by_category: dict[str, list[int]] = {}
    for canary in CANARIES:
        ok = passes(canary, answer(canary.question, index))
        by_category.setdefault(canary.category, [0, 0])
        by_category[canary.category][1] += 1
        if ok:
            by_category[canary.category][0] += 1
        else:
            failures.append(canary.id)
    smoke_passed = sum(
        expected.lower() in answer(question, index).lower()
        for question, _, _, expected in SMOKE
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    return {
        "name": name,
        "passed": len(CANARIES) - len(failures),
        "failures": failures,
        "by_category": by_category,
        "smoke_passed": smoke_passed,
        "elapsed_ms": elapsed_ms,
    }


def main() -> None:
    print("canary-evals: 20 questions that guard the pipeline.")
    print("Retrieval: deterministic word overlap. No LLM, no API key.")
    print("Pass: expected answer present, old answer absent, grounding source present.")
    print()
    print("RESULTS")
    print("  index state              canaries  smoke  failed canaries")
    results = []
    for name, index in build_indexes().items():
        result = run_state(name, index)
        results.append(result)
        failed = ", ".join(result["failures"]) if result["failures"] else "none"
        print(f"  {name:<24} {result['passed']:>2}/20    {result['smoke_passed']}/3    {failed}")

    print()
    print("FAILURES BY CATEGORY")
    for result in results:
        parts = []
        for category in ["freshness", "retrieval", "grounding", "policy"]:
            passed, total = result["by_category"][category]
            parts.append(f"{category} {passed}/{total}")
        print(f"  {result['name']:<24} " + ", ".join(parts))

    print()
    print("WHAT THE CANARIES CAUGHT")
    print("  Stale index: all 6 changed facts still returned the old answer.")
    print("  Partial reindex: 3 stale facts and 2 missing documents failed.")
    print("  Chunking regression: short chunks kept labels but cut off answers.")
    print("  Smoke test: 3/3 in every state, including the broken ones.")
    print()
    print("READ IT AS: a smoke test proves the endpoint responds. Canaries prove")
    print("the answers still match the documents and policies you meant to ship.")
    print()
    print("Done. Same 20 questions. The index state is the difference.")


if __name__ == "__main__":
    main()
