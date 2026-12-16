from conftest import ScriptedLLM

from paperpilot.agent import PaperAgent
from paperpilot.rag import NOT_FOUND


def test_agent_searches_reads_and_answers(retriever, cfg):
    llm = ScriptedLLM([
        {"thought": "need MAE", "action": "search", "args": {"query": "masking ratio", "paper": "MAE"}},
        {"thought": "read it", "action": "read_page", "args": {"paper": "MAE", "page": 5}},
        {"thought": "done", "action": "answer", "args": {"text": "MAE masks 75 percent of patches [1, 2, 3, 4, 5]."}},
        {"results": [{"i": 1, "supported": True, "reason": "stated"}]},  # verifier
    ])
    a = PaperAgent(retriever, llm, cfg).answer("What masking ratio does MAE use?")
    assert "75" in a.text
    assert ("2111.06377", 5) in a.cited_pages()
    assert any(e.kind == "page" and e.page == 5 for e in a.evidence)
    assert [s["step"] for s in a.trace] == ["search", "search", "read_page", "answer"]
    assert a.usage.calls == 4


def test_self_check_sends_back_then_prunes(retriever, cfg):
    bad = "MAE masks 75 percent of patches [1]. It was trained on 10 billion images [1]."
    llm = ScriptedLLM([
        {"action": "answer", "args": {"text": bad}},
        {"results": [{"i": 1, "supported": True}, {"i": 2, "supported": False, "reason": "not stated"}]},
        {"action": "answer", "args": {"text": bad}},  # agent ignores the feedback
        {"results": [{"i": 1, "supported": True}, {"i": 2, "supported": False, "reason": "not stated"}]},
    ])
    a = PaperAgent(retriever, llm, cfg).answer("What masking ratio does MAE use?")
    assert "10 billion" not in a.text and "75 percent" in a.text
    assert a.trace[-1]["pruned"] == ["It was trained on 10 billion images [1]."]
    # the feedback message told the agent which sentence failed
    assert any("10 billion" in m["content"] for m in llm.sent[2] if m["role"] == "user")


def test_uncited_sentence_fails_without_llm_call(retriever, cfg):
    cfg["agent"]["max_revisions"] = 0
    llm = ScriptedLLM([{"action": "answer", "args": {"text": "MAE is great."}}])
    a = PaperAgent(retriever, llm, cfg).answer("Is MAE good?")
    assert a.text == NOT_FOUND and llm.usage.calls == 1


def test_noverify_ablation_skips_checker(retriever, cfg):
    llm = ScriptedLLM([{"action": "answer", "args": {"text": "Unsupported claim [1]."}}])
    a = PaperAgent(retriever, llm, cfg, verify=False).answer("q")
    assert a.text == "Unsupported claim [1]." and a.system == "agent_noverify"


def test_bad_json_and_budget(retriever, cfg):
    cfg["agent"]["max_steps"] = 2
    llm = ScriptedLLM([
        "not json at all",
        {"action": "search", "args": {"query": "decoder"}},
        {"action": "answer", "args": {"text": "The decoder has 8 blocks [1, 2]."}},  # forced answer
        {"results": [{"i": 1, "supported": True}]},
    ])
    a = PaperAgent(retriever, llm, cfg).answer("How deep is the MAE decoder?")
    assert a.trace[-1]["step"] == "forced_answer" and "8 blocks" in a.text
