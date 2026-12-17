import json

from core.citation_validator import match_form, numbers_in, parse_llm_json, validate_answer
from core.models import ABSTENTION_MESSAGE, Chunk, RetrievedChunk

TABLE = "| Particulars | FY24 | FY23 |\n|---|---|---|\n| Total borrowings | 1,200 | 1,100 |"
TEXT = "Revenue grew by 12% to Rs 5,000 crore driven by strong demand."


def retrieved():
    return [
        RetrievedChunk(Chunk("p40-t1", "r.pdf", 40, "Balance Sheet", "table", TABLE), 0.9),
        RetrievedChunk(Chunk("p7-x1", "r.pdf", 7, "MD&A", "text", TEXT), 0.8),
    ]


def reply(**kw):
    base = {"found": True, "answer": "Total borrowings were 1,200 in FY24.", "computed": False,
            "citations": [{"source_id": "S1", "quote": "| Total borrowings | 1,200 | 1,100 |"}]}
    base.update(kw)
    return base


def test_valid_citation_uses_metadata_page():
    ans = validate_answer(reply(), retrieved())
    assert ans.found and ans.citations[0].page_number == 40
    assert ans.citations[0].excerpt == TABLE and ans.citations[0].section == "Balance Sheet"


def test_llm_supplied_page_number_ignored():
    r = reply()
    r["citations"][0]["page_number"] = 999
    assert validate_answer(r, retrieved()).citations[0].page_number == 40


def test_quote_reformatting_of_table_row_accepted():
    r = reply(citations=[{"source_id": "S1", "quote": "Total borrowings 1,200 1,100"}])
    assert validate_answer(r, retrieved()).found


def test_fabricated_quote_rejected():
    r = reply(citations=[{"source_id": "S1", "quote": "Total borrowings | 9,999 | 1,100"}])
    assert validate_answer(r, retrieved()).text == ABSTENTION_MESSAGE


def test_unknown_source_id_rejected():
    r = reply(citations=[{"source_id": "S9", "quote": "Total borrowings"}])
    assert not validate_answer(r, retrieved()).found


def test_quote_from_wrong_source_rejected():
    r = reply(citations=[{"source_id": "S2", "quote": "Total borrowings | 1,200"}])
    assert not validate_answer(r, retrieved()).found


def test_partially_valid_citations_keep_only_valid():
    r = reply(citations=[{"source_id": "S1", "quote": "Total borrowings | 1,200"},
                         {"source_id": "S2", "quote": "made up sentence about profits"}])
    ans = validate_answer(r, retrieved())
    assert [c.source_id for c in ans.citations] == ["S1"]


def test_missing_or_empty_citations_abstain():
    assert not validate_answer(reply(citations=[]), retrieved()).found
    assert not validate_answer({"found": True, "answer": "x"}, retrieved()).found


def test_found_false_and_garbage_abstain():
    assert validate_answer({"found": False, "answer": "n/a", "citations": []}, retrieved()).text == ABSTENTION_MESSAGE
    assert not validate_answer(None, retrieved()).found
    assert not validate_answer({"found": "yes", "answer": "x", "citations": []}, retrieved()).found


def test_number_not_in_citation_rejected_unless_computed():
    r = reply(answer="Total borrowings were 1,500 in FY24.")
    assert not validate_answer(r, retrieved()).found
    r = reply(answer="Borrowings rose by 100 (1,200 - 1,100).", computed=True)
    ans = validate_answer(r, retrieved())
    assert ans.found and ans.computed


def test_tiny_quote_rejected():
    assert not validate_answer(reply(citations=[{"source_id": "S1", "quote": "a"}]), retrieved()).found


def test_parse_llm_json_variants():
    obj = {"found": True}
    assert parse_llm_json(json.dumps(obj)) == obj
    assert parse_llm_json("```json\n" + json.dumps(obj) + "\n```") == obj
    assert parse_llm_json("Sure! Here you go: " + json.dumps(obj) + " Hope it helps") == obj
    assert parse_llm_json("not json") is None and parse_llm_json("") is None


def test_helpers():
    assert match_form("| A \\| B | 1 |") == "a b 1"
    assert numbers_in("FY 2024 revenue 1,200.5 and 7") == {"1200.5"}
