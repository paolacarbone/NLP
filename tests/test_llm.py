"""The model client's JSON handling, and the accuracy measurement.

Both are places where a silent fault is expensive. A broken JSON repair throws
away records without saying so; a broken scorer reports an accuracy figure that is
simply wrong, and that number is the project's main claim.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

import llm  # noqa: E402


class TestJsonRepair:
    """Models wrap JSON in prose, in code fences, and cut it off mid-list."""

    def test_clean_json(self):
        assert llm.parse_json('{"records":[{"value":"1"}]}')["records"][0]["value"] == "1"

    @pytest.mark.parametrize("wrapper", [
        '```json\n{"records":[{"value":"1"}]}\n```',
        '```\n{"records":[{"value":"1"}]}\n```',
        'Here is the extraction:\n{"records":[{"value":"1"}]}',
        '{"records":[{"value":"1"}]}\nLet me know if you need more.',
    ])
    def test_prose_and_fences_are_stripped(self, wrapper):
        assert len(llm.parse_json(wrapper)["records"]) == 1

    @pytest.mark.parametrize("truncated,kept", [
        ('{"records":[{"v":"1"},{"v":"2"},{"v":"3"},{"v":"4', 3),
        ('{"records":[{"property":"MVR","value":"0.43"},{"prop', 1),
        ('{"samples":[{"sample_name":"A"}],"records":[{"value":"0.43"},{"value":"0.9', 1),
    ])
    def test_a_cut_off_reply_keeps_the_complete_records(self, truncated, kept):
        """The provider stops mid-answer at its output limit. Discarding the whole
        reply would lose a paper's extraction over its final broken entry."""
        result = llm.parse_json(truncated)
        assert len(result["records"]) == kept
        assert result["_warnings"], "a repaired reply must say so"

    def test_a_brace_inside_a_string_does_not_confuse_the_repair(self):
        raw = '{"records":[{"evidence":"the set {a,b} was used","value":"1"},{"evidence":"oops {'
        assert len(llm.parse_json(raw)["records"]) == 1

    @pytest.mark.parametrize("junk", ["", "   ", "I cannot help with that.", "[1,2,3]", "{{{{"])
    def test_unusable_replies_raise_rather_than_return_nothing(self, junk):
        with pytest.raises(llm.LLMError):
            llm.parse_json(junk)


class TestFatalErrors:
    """Retrying some failures wastes minutes and hides the real cause."""

    @pytest.mark.parametrize("message", [
        "Error code: 413 - Request too large for model",
        "please reduce your message size and try again",
        "invalid api key provided",
        "The model `foo` does not exist",
    ])
    def test_hopeless_errors_are_recognised(self, message):
        assert llm._is_fatal(Exception(message)) is not None

    @pytest.mark.parametrize("message", [
        "Error code: 429 - rate limit reached, try again in 2s",
        "Error code: 503 - service unavailable",
        "connection reset by peer",
    ])
    def test_transient_errors_are_still_retried(self, message):
        assert llm._is_fatal(Exception(message)) is None


class TestRateBudget:
    def test_it_waits_when_the_allowance_is_nearly_spent(self, monkeypatch):
        monkeypatch.setattr(llm.settings, "llm_base_url", "https://api.groq.com/openai/v1")
        monkeypatch.setattr(llm.settings, "llm_tpm_limit", 10_000)
        llm._recent.clear()
        llm._record_usage(9_000)
        slept = []
        monkeypatch.setattr(llm.time, "sleep", lambda s: (slept.append(s),
                                                          llm._recent.clear()))
        llm._spend_budget(4_000)
        assert slept, "should have waited before exceeding the limit"

    def test_no_waiting_when_there_is_room(self, monkeypatch):
        monkeypatch.setattr(llm.settings, "llm_base_url", "https://api.groq.com/openai/v1")
        monkeypatch.setattr(llm.settings, "llm_tpm_limit", 10_000)
        llm._recent.clear()
        llm._record_usage(1_000)
        monkeypatch.setattr(llm.time, "sleep", lambda s: pytest.fail("should not wait"))
        llm._spend_budget(4_000)

    def test_a_local_model_is_never_rationed(self, monkeypatch):
        monkeypatch.setattr(llm.settings, "llm_base_url", "http://localhost:11434/v1")
        llm._recent.clear()
        llm._record_usage(999_999)
        monkeypatch.setattr(llm.time, "sleep", lambda s: pytest.fail("no quota locally"))
        llm._spend_budget(50_000)

    @pytest.mark.parametrize("url,local", [
        ("http://localhost:11434/v1", True),
        ("http://127.0.0.1:11434/v1", True),
        ("https://api.groq.com/openai/v1", False),
        ("https://api.openai.com/v1", False),
    ])
    def test_local_detection(self, monkeypatch, url, local):
        monkeypatch.setattr(llm.settings, "llm_base_url", url)
        assert llm.is_local() is local


class TestTruncationSignal:
    def test_finish_reason_length_means_records_are_missing(self):
        assert llm.Reply(text="{}", model="m", finish_reason="length").was_truncated
        assert not llm.Reply(text="{}", model="m", finish_reason="stop").was_truncated

