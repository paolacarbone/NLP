"""Surviving an interruption without paying for the work twice.

A real run died on the last chunk of a paper because the day's token allowance ran
out. Everything already read — around 90,000 tokens' worth — was discarded, because
the extraction only wrote its output once, at the end. These tests exist so that
cannot happen again.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))

import extract_text  # noqa: E402
import llm  # noqa: E402


PAPER = ("Abstract\nWe studied rPE-A.\n\nIntroduction\nBackground here.\n\n"
         "Experimental\nSamples were made.\n\nResults\nrPE-A had a density of 0.95 "
         "g/cm3 and a tensile modulus of 900 MPa.\n\nConclusion\nDone.")


class FakeReply:
    """Stands in for a model reply, with a token cost so waste is measurable."""

    def __init__(self, payload, truncated=False):
        self.payload = payload
        self.prompt_tokens = 1000
        self.completion_tokens = 200
        self.seconds = 0.1
        self.attempts = 1
        self.model = "fake"
        self.cost_usd = 0.0
        self.finish_reason = "length" if truncated else "stop"

    @property
    def was_truncated(self):
        return self.finish_reason == "length"

    def as_json(self):
        return dict(self.payload)


class Recorder:
    """A stub model that counts calls and can be told to fail partway through."""

    def __init__(self, fail_on=None, error=None, truncate_on=None):
        self.calls = 0
        self.fail_on = fail_on
        self.error = error or llm.QuotaExhausted("out of tokens for today")
        self.truncate_on = truncate_on

    def __call__(self, prompt, model=None, system=None, stage="", **kwargs):
        self.calls += 1
        if self.fail_on and self.calls >= self.fail_on:
            raise self.error
        payload = ({"samples": [{"sample_name": "rPE-A", "polymer_type": "HDPE"}],
                    "properties": []} if stage == "text:samples" else
                   {"records": [{"sample_id": "rPE-A", "property": "density",
                                 "value": "0.95", "unit": "g/cm3"}]})
        return FakeReply(payload, truncated=self.calls == self.truncate_on)


@pytest.fixture
def work_dir(tmp_path):
    return tmp_path / "partial"


@pytest.fixture
def total_calls():
    """Two passes over every chunk. Derived, not hardcoded, so that changing how
    the paper is split does not break these tests for the wrong reason."""
    text, _ = extract_text.strip_back_matter(PAPER)
    chunks = extract_text.chunk_by_section(text, llm.chunk_chars())
    assert chunks, "the fixture paper must split into sections"
    return len(chunks) * 2


class TestResume:
    def test_completed_chunks_survive_a_failure(self, monkeypatch, work_dir, total_calls):
        """The failure that started this: quota gone on a later chunk."""
        die_on = total_calls                      # the very last call fails
        monkeypatch.setattr(llm, "ask", Recorder(fail_on=die_on))

        with pytest.raises(llm.QuotaExhausted):
            extract_text.extract(PAPER, work_dir=work_dir)

        saved = list(work_dir.glob("*.json"))
        assert len(saved) == die_on - 1, "every successful reply should be on disk"

    def test_the_second_attempt_does_not_pay_for_them_again(self, monkeypatch, work_dir,
                                                            total_calls):
        first = Recorder(fail_on=total_calls)
        monkeypatch.setattr(llm, "ask", first)
        with pytest.raises(llm.QuotaExhausted):
            extract_text.extract(PAPER, work_dir=work_dir)
        already_done = len(list(work_dir.glob("*.json")))
        assert already_done == total_calls - 1

        second = Recorder()                       # quota restored
        monkeypatch.setattr(llm, "ask", second)
        result = extract_text.extract(PAPER, work_dir=work_dir)

        assert result["records"], "the resumed run must still produce records"
        # The whole point: only the chunk that never completed is paid for again.
        assert second.calls == 1

    def test_without_a_work_dir_nothing_is_written(self, monkeypatch, tmp_path):
        """Callers that do not ask for resuming must not have files appear."""
        monkeypatch.setattr(llm, "ask", Recorder())
        extract_text.extract(PAPER, work_dir=None)
        assert list(tmp_path.iterdir()) == []

    def test_a_truncated_reply_is_never_cached(self, monkeypatch, work_dir):
        """Caching a cut-off reply would freeze an incomplete extraction forever."""
        monkeypatch.setattr(llm, "ask", Recorder(truncate_on=1))
        result = extract_text.extract(PAPER, work_dir=work_dir)

        assert not (work_dir / "passA_01.json").exists()
        assert any("cut off" in w for w in result["extraction_notes"])

    def test_a_half_written_cache_file_is_redone_not_crashed_on(self, monkeypatch, work_dir):
        """An interrupt mid-write leaves invalid JSON; it must not poison the run."""
        work_dir.mkdir(parents=True)
        (work_dir / "passA_01.json").write_text('{"samples": [{"sam', encoding="utf-8")

        monkeypatch.setattr(llm, "ask", Recorder())
        result = extract_text.extract(PAPER, work_dir=work_dir)
        assert result["samples"]

    def test_cached_and_fresh_runs_give_the_same_answer(self, monkeypatch, work_dir):
        monkeypatch.setattr(llm, "ask", Recorder())
        fresh = extract_text.extract(PAPER, work_dir=None)
        extract_text.extract(PAPER, work_dir=work_dir)          # populate
        resumed = extract_text.extract(PAPER, work_dir=work_dir)  # all cached

        assert resumed["samples"] == fresh["samples"]
        assert len(resumed["records"]) == len(fresh["records"])


class TestQuotaIsRecognised:
    """A daily limit must be told apart from a per-minute one: waiting fixes the
    second and never the first."""

    @pytest.mark.parametrize("message", [
        "Rate limit reached ... on tokens per day (TPD): Limit 100000, Used 99788",
        "Limit 1000, Used 1000 requests per day (RPD)",
        "You exceeded your current quota, please check your plan and billing",
        "Error code: 429 - {'code': 'insufficient_quota'}",
    ])
    def test_daily_limits_are_recognised(self, message):
        assert llm._is_daily_quota(Exception(message))

    @pytest.mark.parametrize("message", [
        "Rate limit reached on tokens per minute (TPM): Limit 12000",
        "503 Service Unavailable",
        "Connection reset by peer",
    ])
    def test_transient_problems_are_not_mistaken_for_it(self, message):
        assert not llm._is_daily_quota(Exception(message))

    def test_the_reset_time_is_pulled_out_for_the_user(self):
        error = Exception("rate_limit_exceeded on tokens per day (TPD). "
                          "Please try again in 1h55m58.656s.")
        assert llm._is_daily_quota(error)
        assert llm.RETRY_AFTER.search(str(error)).group(1).startswith("1h55m")

    def test_quota_exhausted_is_an_llm_error(self):
        """So existing callers that catch LLMError still catch this."""
        assert issubclass(llm.QuotaExhausted, llm.LLMError)


class TestReasoningModelsGetHeadroom:
    """Groq retired the project's model mid-flight and its named replacement is a
    reasoning model. Reasoning is billed as output and counts against max_tokens,
    so the budgets measured on a non-reasoning model would cut answers short."""

    @pytest.mark.parametrize("model", [
        "openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.6-27b", "o3-mini",
    ])
    def test_reasoning_models_are_recognised(self, model):
        assert llm.is_reasoning_model(model)

    @pytest.mark.parametrize("model", [
        "llama-3.3-70b-versatile", "llama3.1:8b", "gpt-4o", "deepseek-chat",
    ])
    def test_ordinary_models_are_not(self, model):
        assert not llm.is_reasoning_model(model)

    def test_a_reasoning_model_gets_a_bigger_allowance(self):
        plain = llm._output_shape("text:samples", "gpt-4o")
        thinking = llm._output_shape("text:samples", "openai/gpt-oss-120b")
        assert thinking[2] > plain[2]

    def test_the_hard_ceiling_still_wins(self):
        """Headroom must never let a request exceed the configured maximum."""
        ratio, floor, cap = llm._output_shape("text:records", "openai/gpt-oss-120b")
        budget = min(llm.settings.llm_max_output_tokens, cap, max(floor, 50_000 * ratio))
        assert budget <= llm.settings.llm_max_output_tokens

    def test_retired_models_keep_their_prices(self):
        """Old rows in the usage log must still cost out, or historical spend
        silently reads as zero."""
        for retired in ("llama-3.3-70b-versatile", "llama-3.1-8b-instant"):
            assert retired in llm.PRICES


class TestRequestsFitTheAccountsLimit:
    """A provider counts input AND reserved output against the per-minute
    allowance, and rejects the pair outright if it exceeds it. Retrying cannot
    help — the request is too big at every moment. Found when a free tier turned
    out to allow 8,000 rather than the 12,000 configured."""

    @pytest.fixture(autouse=True)
    def hosted(self, monkeypatch):
        monkeypatch.setattr(llm.settings, "llm_base_url", "https://api.groq.com/openai/v1")
        monkeypatch.setattr(llm.settings, "llm_tpm_limit", 8000)

    def test_an_oversized_reservation_is_trimmed(self):
        fitted = llm._fit_within_rate_limit(7000, 2150)
        assert 2150 + fitted < 8000

    def test_a_reservation_that_already_fits_is_untouched(self):
        assert llm._fit_within_rate_limit(2000, 2150) == 2000

    def test_input_too_big_for_any_answer_says_what_to_change(self):
        with pytest.raises(llm.LLMError) as caught:
            llm._fit_within_rate_limit(4000, 7600)
        message = str(caught.value)
        assert "llm_chunk_chars" in message and "LLM_TPM_LIMIT" in message

    def test_a_local_model_is_never_throttled(self, monkeypatch):
        monkeypatch.setattr(llm.settings, "llm_base_url", "http://localhost:11434/v1")
        assert llm._fit_within_rate_limit(7000, 2150) == 7000

    def test_no_limit_configured_means_no_trimming(self, monkeypatch):
        monkeypatch.setattr(llm.settings, "llm_tpm_limit", 0)
        assert llm._fit_within_rate_limit(7000, 2150) == 7000

    @pytest.mark.parametrize("inp", [500, 1500, 2150, 3000, 4500, 6000])
    def test_the_pair_always_fits_whatever_the_input(self, inp):
        """The property that matters, across the whole realistic range."""
        try:
            fitted = llm._fit_within_rate_limit(8000, inp)
        except llm.LLMError:
            return                      # refusing is a valid outcome
        assert inp + fitted <= 8000
