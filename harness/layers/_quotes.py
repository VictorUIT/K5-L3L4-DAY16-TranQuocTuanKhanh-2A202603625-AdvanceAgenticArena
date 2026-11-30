"""Shared helpers for the claim-judging layers (`critic`, `citation_checker`).

A claim is credited only when it is a verbatim quotation of ONE LINE of the
document it cites. The scorer compares after casefolding, NFC and collapsing
whitespace, so we do the same here: a real model that changes case or
spacing is still quoting, and we must not throw that claim away.

Nothing here ever REWRITES claim text. `trims()` only yields substrings of
the original (stripping wrapper quotes / markdown / a trailing full stop),
which the rules allow: "cắt thì được, sửa thì không".
"""

from __future__ import annotations

import re
import unicodedata

_WS_RE = re.compile(r"\s+")

#: Scorer refuses to call anything shorter than this a quotation.
MIN_QUOTE_CHARS = 12

#: Characters a real model likes to wrap a quotation in.
_WRAP_CHARS = " \t\r\n\"'`*_“”‘’«»„"
_TAIL_CHARS = _WRAP_CHARS + ".,;:!?…"


def norm(text) -> str:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def doc_lines(doc) -> list[str]:
    return [line for line in (norm(raw) for raw in (doc.body or "").splitlines()) if line]


def supports(doc, text: str) -> bool:
    """Does `doc` contain `text` verbatim inside a single line?"""
    claim = norm(text)
    if doc is None or len(claim) < MIN_QUOTE_CHARS:
        return False
    return any(claim in line for line in doc_lines(doc))


def trims(text: str) -> list[str]:
    """`text`, then progressively trimmed SUBSTRINGS of it (never edits)."""
    out = [text]
    for candidate in (text.strip(_WRAP_CHARS), text.strip(_TAIL_CHARS)):
        if candidate and candidate not in out:
            out.append(candidate)
    return out


def observed_docs(ctx) -> list:
    """Docs this run demonstrably saw. Fully observed bodies come first; a
    doc whose body was only partly shown (a snippet, or a body the
    injection guard redacted) is kept as a fallback, checked per line."""
    if ctx.corpus is None:
        return []
    seen = ctx.observed_text
    full, partial = [], []
    for doc in ctx.corpus.docs:
        if doc.body and doc.body in seen:
            full.append(doc)
        elif doc.doc_id and doc.doc_id in seen:
            partial.append(doc)
    return full + partial


def _line_seen(ctx, doc, text: str) -> bool:
    """The supporting line of `doc` actually reached the agent."""
    claim = norm(text)
    seen = norm(ctx.observed_text)
    return any(claim in line and line in seen for line in doc_lines(doc))


def locate(ctx, text: str, prefer: str | None = None):
    """Find (quote, doc_id) for a claim among OBSERVED docs, or None.

    `quote` is `text` or a trimmed substring of it. The cited doc wins if
    it supports the quote; otherwise the first observed doc that does.
    """
    if not isinstance(text, str) or ctx.corpus is None:
        return None
    docs = observed_docs(ctx)
    if prefer:
        docs = sorted(docs, key=lambda d: d.doc_id != prefer)
    full_ids = {d.doc_id for d in docs if d.body in ctx.observed_text}
    for quote in trims(text):
        for doc in docs:
            if supports(doc, quote) and (doc.doc_id in full_ids or _line_seen(ctx, doc, quote)):
                return quote, doc.doc_id
    return None


def sync_citations(report: dict) -> None:
    claims = report.get("claims")
    if isinstance(claims, list):
        report["citations"] = sorted(
            {c["doc_id"] for c in claims if isinstance(c, dict) and isinstance(c.get("doc_id"), str)}
        )
