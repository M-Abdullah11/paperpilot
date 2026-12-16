from conftest import ScriptedLLM

from paperpilot.agent import PaperAgent
from paperpilot.llm import LLMError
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
        "The decoder has 8 blocks [1, 2].",  # forced answer is a plain-text call
        {"results": [{"i": 1, "supported": True}]},
    ])
    a = PaperAgent(retriever, llm, cfg).answer("How deep is the MAE decoder?")
    steps = [t["step"] for t in a.trace]
    assert "invalid_reply" in steps and "forced_answer" in steps and steps[-1] == "final_check"
    assert "8 blocks" in a.text


def test_api_error_is_reported_not_hidden(retriever, cfg):
    class FailingLLM(ScriptedLLM):
        def chat(self, messages, json_mode=False):
            raise LLMError("Request too large for your API tier")

    a = PaperAgent(retriever, FailingLLM([]), cfg).answer("q")
    assert a.trace[-1]["step"] == "error" and "too large" in a.text


def test_context_budget_forces_compact_answer(retriever, cfg):
    cfg["agent"]["context_budget_tokens"] = 10  # tiny: the first prompt is already over budget
    llm = ScriptedLLM(["MAE masks 75 percent [1, 2, 3].", {"results": [{"i": 1, "supported": True}]}])
    a = PaperAgent(retriever, llm, cfg).answer("What masking ratio does MAE use?")
    forced = [t for t in a.trace if t["step"] == "forced_answer"][0]
    assert forced["reason"] == "context budget reached" and "75" in a.text
    assert len(llm.sent[0]) == 2  # compact call: system + one user message, no history
