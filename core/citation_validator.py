"""Citation validation: the audit-trail guarantee.

An answer is only released if at least one citation is verified against stored chunks:
  * source_id must be one of the sources that were actually sent to the LLM
  * the quoted text must occur inside that chunk (after whitespace/markdown normalisation)
  * page number, section and excerpt always come from chunk metadata, never from the LLM
Numbers in the answer that appear in no cited chunk are only allowed if the LLM declared the
value as computed.
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from core.models import Answer, Citation, RetrievedChunk
from core.prompts import source_label
from utils.helpers import normalize_text

MIN_QUOTE_CHARS = 4
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_YEAR = re.compile(r"^(19|20)\d{2}$")


def match_form(text: str) -> str:
    """Normalise for comparison: unify unicode, drop table pipes/markdown dashes, lowercase."""
    t = normalize_text(text).replace("\\|", " ").replace("|", " ")
    t = re.sub(r"(?<!\w)-{3,}(?!\w)", " ", t)
    return re.sub(r"\s+", " ", t).strip().lower()


def numbers_in(text: str) -> set[str]:
    out = set()
    for m in _NUMBER.findall(normalize_text(text)):
        n = m.replace(",", "").rstrip(".")
        if len(re.sub(r"\D", "", n)) >= 2 and not _YEAR.match(n):
            out.add(n)
    return out


def parse_llm_json(raw: str) -> Optional[dict]:
    """Extract the JSON object from an LLM reply (tolerates code fences / surrounding prose)."""
    if not raw:
        return None
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    for c in candidates:
        try:
            obj = json.loads(c)
        except (ValueError, TypeError):
            continue
        if isinstance(obj, dict):
            return obj
    return None


def validate_answer(parsed: Optional[dict[str, Any]], retrieved: list[RetrievedChunk]) -> Answer:
    """Turn a parsed LLM reply into a verified Answer, or the exact abstention."""
    if not parsed or parsed.get("found") is not True:
        return Answer.abstain()
    answer_text = parsed.get("answer")
    raw_cites = parsed.get("citations")
    if not isinstance(answer_text, str) or not answer_text.strip() or not isinstance(raw_cites, list):
        return Answer.abstain()

    by_id = {source_label(i): r.chunk for i, r in enumerate(retrieved, 1)}
    verified: list[Citation] = []
    seen = set()
    for item in raw_cites:
        if not isinstance(item, dict):
            continue
        sid, quote = item.get("source_id"), item.get("quote")
        chunk = by_id.get(sid) if isinstance(sid, str) else None
        if chunk is None or not isinstance(quote, str):
            continue
        q = match_form(quote)
        if len(q) < MIN_QUOTE_CHARS or q not in match_form(chunk.text):
            continue
        key = (sid, q)
        if key in seen:
            continue
        seen.add(key)
        verified.append(Citation(source_id=sid, page_number=chunk.page_number,
                                 excerpt=chunk.text, quote=quote.strip(),
                                 section=chunk.section, content_type=chunk.content_type,
                                 doc_name=chunk.doc_name))
    if not verified:
        return Answer.abstain()

    computed = parsed.get("computed") is True
    cited_numbers = set().union(*(numbers_in(c.excerpt) for c in verified))
    unsupported = numbers_in(answer_text) - cited_numbers
    if unsupported and not computed:
        return Answer.abstain()
    return Answer(text=answer_text.strip(), citations=verified, found=True, computed=computed)
