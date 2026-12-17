from conftest import ScriptedLLM

from paperpilot.metrics import bootstrap_ci, citation_scores, paired_bootstrap_pvalue, token_f1
from paperpilot.rag import NOT_FOUND, baseline_answer, parse_citations, split_sentences


def test_parse_citations():
    assert parse_citations("A [2]. B [3, 5] and again [2].") == [2, 3, 5]
    assert parse_citations("no cites") == []
    assert parse_citations("x 【2】 y [1–3] z [4][5] w [6,\u202f7]") == [2, 1, 3, 4, 5, 6, 7]
    assert parse_citations("in 2023 [2023]") == [2023]  # harmless: no such evidence number


def test_split_sentences():
    assert split_sentences("It uses 32 queries [1]. MAE masks 75% [3].") == ["It uses 32 queries [1].", "MAE masks 75% [3]."]


def test_retriever_search_and_filter(retriever):
    hits = retriever.search("Q-Former learnable query embeddings", k=1)
    assert hits[0].chunk.paper_name == "BLIP-2" and hits[0].chunk.page == 3
    hits = retriever.search("query embeddings", k=2, paper_id="2111.06377")
    assert all(h.chunk.paper_id == "2111.06377" for h in hits)
    assert retriever.resolve_paper("mae") == "2111.06377"


def test_get_page_removes_overlap():
    from paperpilot.index import Retriever
    from paperpilot.ingest import Chunk

    chunks = [Chunk("p_p1_c0", "p", "P", "T", 1, "a b c d e"), Chunk("p_p1_c1", "p", "P", "T", 1, "d e f g")]
    r = Retriever(chunks, None, None)
    assert r.get_page("p", 1) == "a b c d e f g"


def test_baseline_maps_citations_to_pages(retriever):
    llm = ScriptedLLM(["The Q-Former uses 32 learnable queries [1]."])
    a = baseline_answer("How many learnable queries does the Q-Former use?", retriever, llm, top_k=2)
    assert a.cited_pages() == [("2301.12597", 3)]
    assert a.usage.calls == 1 and not a.abstained()


def test_abstention_detected(retriever):
    a = baseline_answer("Who won the 1998 world cup?", retriever, ScriptedLLM([NOT_FOUND]), top_k=2)
    assert a.abstained() and a.cited_pages() == []


def test_citation_scores():
    s = citation_scores([("a", 1), ("a", 2)], gold=[("a", 2)], seen=[("a", 1), ("a", 2)])
    assert s == {"n_citations": 2, "citation_precision": 0.5, "citation_hit": 1.0, "retrieval_recall": 1.0}
    assert citation_scores([], gold=[("a", 2)], seen=[])["citation_precision"] == 0.0


def test_token_f1_and_stats():
    assert token_f1("75 percent [3]", "75 percent") == 1.0
    lo, hi = bootstrap_ci([0, 1] * 25)
    assert lo < 0.5 < hi
    assert paired_bootstrap_pvalue([0] * 30, [1] * 30) < 0.01


def test_strip_reasoning():
    from paperpilot.llm import strip_reasoning

    assert strip_reasoning("<think>hmm\nok</think>\nThe answer [1].") == "The answer [1]."


def test_json_mode_rejection_falls_back_to_plain_text():
    from types import SimpleNamespace

    from paperpilot.llm import LLM

    class Rejected(Exception):
        status_code = 400

    calls = []

    def create(**kw):
        calls.append(kw)
        if "response_format" in kw:
            raise Rejected("Error code: 400 - Failed to validate JSON. Please adjust your prompt.")
        msg = SimpleNamespace(content='Sure: {"action": "answer", "args": {"text": "ok"}}')
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)

    llm = LLM(model="m", base_url="http://localhost", api_key="k")
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert llm.chat_json([{"role": "user", "content": "x"}])["action"] == "answer"
    assert len(calls) == 2 and "response_format" not in calls[1]
