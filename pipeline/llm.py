"""The only module that talks to a language model.

Provider-agnostic on purpose: Groq, OpenAI, DeepSeek and Mistral all expose the
same request format, so switching provider is a change of base URL, key and model
name in app/.env — never a code change. That matters because the plan is to build
on a cheap provider and do the final measured runs on whatever will actually ship.

Three things this handles so no caller has to:

* retries with backoff — free tiers are rate-limited, and a batch run that dies
  on the third paper is worse than a slow one
* JSON repair — models occasionally return prose around the JSON, or truncate it;
  one of the Week 1 runs was unparseable and had to be discarded
* a usage log — every call's tokens and cost go to a CSV, because "what does this
  cost per paper" is a question the group will ask
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# Reuse the app's settings so there is one .env for the whole project.
APP_DIR = Path(__file__).resolve().parent.parent / "app"
sys.path.insert(0, str(APP_DIR))

from backend.config import settings  # noqa: E402

USAGE_LOG = Path(__file__).resolve().parent.parent / "experiments" / "llm_usage.csv"

# Prices per million tokens (input, output), USD. Used only to report spend, so a
# missing entry costs nothing but an unknown figure. Update when a model is added.
PRICES: dict[str, tuple[float, float]] = {
    # Groq. Note the churn: llama-3.3-70b-versatile and llama-3.1-8b-instant were
    # decommissioned on 16 August 2026, mid-project, which is a good argument for
    # the pipeline never depending on one particular model. Kept below so old runs
    # in experiments/llm_usage.csv still cost out correctly.
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "qwen/qwen3.6-27b": (0.60, 3.00),
    "llama-3.3-70b-versatile": (0.59, 0.79),      # retired 16 Aug 2026
    "llama-3.1-8b-instant": (0.05, 0.08),         # retired 16 Aug 2026
    # OpenAI
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    # DeepSeek
    "deepseek-chat": (0.14, 0.28),
}


class LLMError(RuntimeError):
    pass


class QuotaExhausted(LLMError):
    """The account's allowance for the day is spent — no retry can help.

    Distinct from an ordinary rate limit. A per-MINUTE limit clears in a minute and
    is worth waiting out; a per-DAY limit does not, and four retries against it
    waste two minutes and tell you nothing. Raised at once so the caller can save
    its work and say when to come back.
    """

    def __init__(self, message: str, retry_after: str = ""):
        super().__init__(message)
        self.retry_after = retry_after


# Groq: "on tokens per day (TPD): Limit 100000". OpenAI: "exceeded your current
# quota". Both mean: stop for now.
DAILY_QUOTA_SIGNS = ("tokens per day", "(tpd)", "requests per day", "(rpd)",
                     "exceeded your current quota", "insufficient_quota")
RETRY_AFTER = re.compile(r"try again in ([\dhms.]+)", re.IGNORECASE)


@dataclass
class Reply:
    """One model response, with what it cost to get it."""

    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    attempts: int = 1
    # "stop" means the model finished; "length" means it was cut off mid-answer and
    # records are missing. Reading this is far more reliable than inferring
    # truncation from a parse failure, because a cut can land somewhere that still
    # parses — which silently loses data.
    finish_reason: str = ""

    @property
    def was_truncated(self) -> bool:
        return self.finish_reason == "length"

    @property
    def cost_usd(self) -> float:
        rate_in, rate_out = PRICES.get(self.model, (0.0, 0.0))
        return (self.prompt_tokens * rate_in + self.completion_tokens * rate_out) / 1_000_000

    def as_json(self) -> dict:
        """The reply parsed as JSON, repairing the usual model mistakes."""
        return parse_json(self.text)


@dataclass
class Usage:
    """Running total for one pipeline run, so a paper's cost is knowable."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0
    per_call: list[Reply] = field(default_factory=list)

    def add(self, reply: Reply) -> None:
        self.calls += 1
        self.prompt_tokens += reply.prompt_tokens
        self.completion_tokens += reply.completion_tokens
        self.cost_usd += reply.cost_usd
        self.seconds += reply.seconds
        self.per_call.append(reply)

    def summary(self) -> str:
        return (f"{self.calls} call(s), {self.prompt_tokens + self.completion_tokens:,} tokens, "
                f"${self.cost_usd:.4f}, {self.seconds:.1f}s")


# --- JSON handling --------------------------------------------------------

FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def parse_json(text: str) -> dict:
    """Parse a model reply that is supposed to be JSON.

    Models wrap JSON in code fences, add a sentence before it, or stop mid-object
    when they hit a token limit. Each of those is recoverable; failing the whole
    paper over a stray backtick is not acceptable.
    """
    if not text or not text.strip():
        raise LLMError("empty reply")

    candidates = []
    fenced = FENCE.search(text)
    if fenced:
        candidates.append(fenced.group(1))
    candidates.append(text.strip())

    # Last resort: the outermost {...} in the reply.
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    # Truncated reply (the model hit its token limit mid-record). Rewind to the
    # last complete record and keep everything before it, rather than throwing away
    # a whole paper's extraction over the final broken entry.
    salvaged = _salvage(text[start:] if start != -1 else text)
    if salvaged is not None:
        salvaged.setdefault("_warnings", []).append(
            "reply was truncated; recovered the complete records and discarded the last partial one")
        return salvaged

    raise LLMError(f"reply was not JSON (first 200 chars): {text[:200]!r}")


def _salvage(text: str, max_attempts: int = 200) -> dict | None:
    """Recover the longest parseable prefix of a truncated JSON object.

    Walks backwards through the closing braces: each one is the end of a complete
    record, so cutting there and re-closing the outer brackets yields valid JSON.
    Correctness is guaranteed by json.loads itself — a wrong guess simply fails and
    the next candidate is tried, so braces inside strings cannot fool it.
    """
    cut = len(text)
    for _ in range(max_attempts):
        cut = text.rfind("}", 0, cut)
        if cut == -1:
            return None
        head = text[:cut + 1]
        # Re-balance whatever is still open at that point.
        opens_curly = head.count("{") - head.count("}")
        opens_square = head.count("[") - head.count("]")
        if opens_curly < 0 or opens_square < 0:
            continue
        candidate = head + "]" * opens_square + "}" * opens_curly
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


# --- the call -------------------------------------------------------------

# --- staying inside the account's rate limit ------------------------------
# Providers cap tokens per minute. Exceeding it wastes calls and, on a free tier,
# stops a batch run dead. Rather than react to failures, the client keeps its own
# ledger of recent usage and waits before it would breach the limit.

_recent: list[tuple[float, int]] = []   # (timestamp, tokens)


def estimate_tokens(text: str) -> int:
    """Rough count: English averages about four characters per token."""
    return max(1, len(text) // 4)


def _spend_budget(tokens: int) -> None:
    """Wait, if sending `tokens` now would exceed the per-minute allowance."""
    if is_local():
        return                      # nothing to ration on your own machine
    limit = settings.llm_tpm_limit
    if limit <= 0:
        return
    while True:
        cutoff = time.monotonic() - 60
        _recent[:] = [(t, n) for t, n in _recent if t > cutoff]
        used = sum(n for _, n in _recent)
        if used + tokens <= limit or not _recent:
            return
        # Wait until the oldest entry ages out of the window.
        wait = max(1.0, 61 - (time.monotonic() - _recent[0][0]))
        print(f"    rate limit: {used:,}/{limit:,} tokens used this minute, "
              f"waiting {wait:.0f}s", file=sys.stderr)
        time.sleep(wait)


def _record_usage(tokens: int) -> None:
    _recent.append((time.monotonic(), tokens))


# Errors where trying again cannot possibly help. Retrying these wastes minutes
# and, worse, hides the real problem behind a generic "all attempts failed".
FATAL_SIGNS = (
    "request too large",
    "reduce your message size",
    "context length",
    "maximum context",
    "invalid api key",
    "incorrect api key",
    "authentication",
    "does not exist",
    "model_not_found",
)


def _is_daily_quota(error: Exception) -> bool:
    message = str(error).lower()
    return any(sign in message for sign in DAILY_QUOTA_SIGNS)


def _is_fatal(error: Exception) -> str | None:
    """Return a human explanation if this error will never succeed on retry."""
    message = str(error).lower()
    for sign in FATAL_SIGNS:
        if sign in message:
            if "too large" in sign or "message size" in sign or "context" in sign:
                return ("the request is larger than the model or account allows — "
                        "send the paper in smaller chunks (see llm_chunk_chars)")
            if "key" in sign or "authentication" in sign:
                return "the API key was rejected — check LLM_API_KEY in app/.env"
            return "the model name was not recognised — check MODEL_* in app/.env"
    return None


def is_local() -> bool:
    """True when pointed at a model running on this machine (Ollama, LM Studio).

    Local models have no quota and no per-minute limit, so the pacing and cost
    accounting that protect a hosted account are pointless overhead.
    """
    url = (settings.llm_base_url or "").lower()
    return "localhost" in url or "127.0.0.1" in url or "0.0.0.0" in url


def _client():
    try:
        from openai import OpenAI
    except ImportError as e:
        raise LLMError("the 'openai' package is required: pip install openai") from e
    # A local server ignores the key but the client library still requires one.
    api_key = settings.llm_api_key or ("local" if is_local() else "")
    if not api_key:
        raise LLMError("LLM_API_KEY is empty — add it to app/.env")
    timeout = (settings.llm_local_timeout_seconds if is_local()
               else settings.llm_timeout_seconds)
    return OpenAI(api_key=api_key, base_url=settings.llm_base_url or None,
                  timeout=timeout)


def chunk_chars() -> int:
    """Text per request, smaller for a model running on this machine."""
    return (settings.llm_local_chunk_chars if is_local()
            else settings.llm_chunk_chars)


# How much output each stage actually produces, as (ratio to input, floor, cap).
#
# These are measured from experiments/llm_usage.csv, not guessed. Providers RESERVE
# the requested output against the rate limit and the daily quota, so asking for
# room you never use is not free — it is the difference between three papers a day
# and one. The previous rule, "twice the input for everything", reserved 2.6x what
# the roster pass has ever produced.
#
# Re-derive after a corpus run with:
#   python pipeline/llm.py --measure-output
#
#   stage           calls  in avg  out avg  out max
#   text:samples       62    3223     1113     2494     <- bounded: a list of materials
#   text:records       41    3417     1917     5372     <- scales with the text
#   verify              1    2017      294      294     <- a verdict, not a list
#   tables             35     957     2218     6870     <- sized explicitly by caller
#
# Caps carry roughly 40% headroom over the largest reply seen, so an unusually rich
# chunk is not cut off. Truncation is detected and reported either way, so an
# underestimate is visible rather than silent.
OUTPUT_SHAPE: dict[str, tuple[float, int, int]] = {
    # (ratio, floor, cap). The allowance is ratio x input, so on these stages it
    # is the RATIO that truncates, not the cap — worth stating because raising the
    # cap alone changes nothing and looks like it should.
    #
    # Measured on the 25-26 August local runs, where the cut-offs land exactly on
    # ratio x input:
    #   text:samples  0.9 x ~2,100-2,500 = 1,887 / 2,078 / 2,140 / 2,281  (5 cut off)
    #   text:records  2.0 x ~1,720-1,950 = 3,440 / 3,750 / 3,892          (11 cut off)
    #
    # A cut-off reply is not a smaller answer, it is a truncated one: records are
    # lost, and the salvage path then produces duplicates. These stages emit JSON
    # lists whose length depends on how much the paper says, not on how long the
    # chunk is, so the ratio has to allow for a dense chunk rather than an average
    # one. With a 16k window and a 2,900-token worst-case prompt, 8,000 of output
    # still leaves room.
    "text:samples": (1.6, 900, 4000),
    "text:records": (3.5, 1200, 8000),
    "verify":       (0.4, 400, 1500),
}
DEFAULT_OUTPUT_SHAPE = (2.0, 1200, 8000)

# These stages pass max_tokens explicitly, because they know something better than
# a ratio can: extract_tables sizes its allowance from how many values the table
# actually prints. Listed so the measuring tool does not report them as misconfigured.
SIZES_ITS_OWN_OUTPUT = {"tables"}


# Models that think before answering. Their reasoning is billed as output and
# counts against max_tokens, so a budget measured from a non-reasoning model will
# cut the real answer short — and the records lost that way look exactly like a
# paper that simply contained fewer values. Headroom is cheaper than that.
REASONING_HINTS = ("gpt-oss", "o1", "o3", "o4", "-thinking", "reasoning", "qwen3")
REASONING_HEADROOM = 2.0


def is_reasoning_model(model: str = "") -> bool:
    name = (model or settings.model_text or "").lower()
    return any(hint in name for hint in REASONING_HINTS)


# Leave a little of the per-minute allowance unused. Token estimates are rough
# (four characters each), and a request that lands one token over is rejected
# outright rather than trimmed.
RATE_LIMIT_SAFETY = 0.88


def _fit_within_rate_limit(max_tokens: int, estimated_input: int, stage: str = "") -> int:
    """Shrink the output reservation so input + output fits the account's limit.

    Returns the allowance to actually request. A local model has no such limit, so
    it is left alone.
    """
    limit = settings.llm_tpm_limit
    if is_local() or limit <= 0:
        return max_tokens

    room = int(limit * RATE_LIMIT_SAFETY) - estimated_input
    if room >= max_tokens:
        return max_tokens

    # Below this an answer is too small to be worth having; the paper needs
    # splitting more finely instead, and saying so is more use than a 413.
    if room < 600:
        raise LLMError(
            f"a single {stage or 'request'} needs about {estimated_input:,} tokens of "
            f"input, leaving no room for an answer inside the account's "
            f"{limit:,}-per-minute limit.\n"
            f"  Reduce llm_chunk_chars in app/.env (currently "
            f"{settings.llm_chunk_chars:,} characters), or raise LLM_TPM_LIMIT if the "
            f"account actually allows more.")

    print(f"    output allowance trimmed {max_tokens:,} -> {room:,} tokens to fit the "
          f"{limit:,}/minute limit", file=sys.stderr)
    return room


def _output_shape(stage: str, model: str = "") -> tuple[float, int, int]:
    ratio, floor, cap = OUTPUT_SHAPE.get(stage, DEFAULT_OUTPUT_SHAPE)
    if is_reasoning_model(model):
        return ratio * REASONING_HEADROOM, int(floor * REASONING_HEADROOM), \
            int(cap * REASONING_HEADROOM)
    return ratio, floor, cap


def ask(
    prompt: str,
    model: str | None = None,
    system: str | None = None,
    images: list[bytes] | None = None,
    json_mode: bool = True,
    temperature: float = 0.0,
    stage: str = "",
    max_tokens: int | None = None,
) -> Reply:
    """Send one prompt (optionally with images) and return the reply.

    temperature defaults to 0: extraction should be as reproducible as the
    provider allows, since the same paper must give the same dataset twice.
    """
    model = model or settings.model_text
    if not model:
        raise LLMError("No model set. Fill MODEL_TEXT / MODEL_TABLES / MODEL_VERIFY in app/.env")

    content: list | str
    if images:
        import base64
        content = [{"type": "text", "text": prompt}]
        for raw in images:
            b64 = base64.b64encode(raw).decode()
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"}})
    else:
        content = prompt

    messages = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": content}]

    kwargs: dict = {"model": model, "messages": messages, "temperature": temperature}
    # Providers apply a modest default output cap (Groq's is 4096) and silently cut
    # the answer at it, so it has to be set explicitly. But it cannot simply be set
    # high: some providers RESERVE the full allowance against the rate limit, so a
    # generous fixed value burns the daily quota on small requests. Scale it to the
    # input instead — extracted records are roughly proportional to the text.
    if max_tokens is None:
        estimated_input = estimate_tokens(prompt)
        ceiling = settings.llm_max_output_tokens
        if is_local():
            # A laptop generates perhaps 20-40 tokens a second, so a large
            # allowance means minutes per call and timeouts. It also has to fit
            # inside the server's context window alongside the prompt.
            ceiling = min(ceiling, settings.llm_local_max_output_tokens)
        ratio, floor, stage_cap = _output_shape(stage, model)
        max_tokens = int(min(ceiling, stage_cap, max(floor, estimated_input * ratio)))

    # A provider counts input + reserved output against the per-minute allowance and
    # rejects the whole request if the pair exceeds it. Waiting does not help: the
    # request is too big at any moment, so this arrives as a hard failure rather
    # than a retryable one.
    #
    # Nothing upstream can know this ceiling — it depends on the account's tier, not
    # the paper or the stage — so it has to be applied here, last, over whatever the
    # caller asked for. Learned when a free-tier limit turned out to be 8,000 rather
    # than the 12,000 configured, and an otherwise reasonable 7,000-token reservation
    # made every request unsendable.
    max_tokens = _fit_within_rate_limit(max_tokens, estimate_tokens(prompt), stage)
    kwargs["max_tokens"] = max_tokens
    if json_mode and not images:
        # Vision requests and JSON mode do not always combine; keep it off there.
        kwargs["response_format"] = {"type": "json_object"}

    client = _client()
    # Count the reserved output against the budget too — that is what the provider
    # charges the rate limit for, and ignoring it is why a daily quota disappears
    # faster than the token counts suggest.
    prompt_estimate = estimate_tokens(prompt) + kwargs["max_tokens"]
    started = time.monotonic()
    last_error: Exception | None = None

    for attempt in range(1, settings.llm_max_retries + 1):
        _spend_budget(prompt_estimate)
        try:
            response = client.chat.completions.create(**kwargs)
            usage = getattr(response, "usage", None)
            choice = response.choices[0]
            reply = Reply(
                text=choice.message.content or "",
                model=model,
                prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                seconds=time.monotonic() - started,
                attempts=attempt,
                finish_reason=getattr(choice, "finish_reason", "") or "",
            )
            if reply.was_truncated:
                print(f"    WARNING: reply cut off at {reply.completion_tokens:,} tokens — "
                      f"records are missing. Use a smaller --chunk-chars.", file=sys.stderr)
            _record_usage((reply.prompt_tokens + reply.completion_tokens) or prompt_estimate)
            _log(reply, stage)
            return reply
        except Exception as e:  # provider SDKs raise many distinct types
            last_error = e

            # The day's allowance, as opposed to the minute's. Nothing to wait for,
            # so stop immediately and let the caller keep what it already has.
            if _is_daily_quota(e):
                when = RETRY_AFTER.search(str(e))
                raise QuotaExhausted(
                    "the account's allowance for today is spent"
                    + (f" — it resets in {when.group(1)}" if when else ""),
                    retry_after=when.group(1) if when else "") from e

            # Some failures can never succeed on retry. Say so at once rather than
            # burning four attempts and hiding the cause.
            explanation = _is_fatal(e)
            if explanation:
                raise LLMError(f"{explanation}\n  provider said: {e}") from e

            # The request was counted against the limit even though it failed.
            _record_usage(prompt_estimate)

            if attempt == settings.llm_max_retries:
                break
            wait = min(2 ** attempt, 30)
            if "rate" in str(e).lower() or "429" in str(e):
                wait = min(2 ** attempt * 3, 60)
            print(f"    call failed ({type(e).__name__}), retrying in {wait}s "
                  f"[{attempt}/{settings.llm_max_retries}]", file=sys.stderr)
            time.sleep(wait)

    raise LLMError(f"all {settings.llm_max_retries} attempts failed: {last_error}")


def _log(reply: Reply, stage: str) -> None:
    """Append one line per call, so cost per paper is measured, not estimated."""
    USAGE_LOG.parent.mkdir(parents=True, exist_ok=True)
    new_file = not USAGE_LOG.exists()
    with open(USAGE_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["timestamp", "stage", "model", "prompt_tokens",
                             "completion_tokens", "cost_usd", "seconds", "attempts"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"), stage, reply.model,
                         reply.prompt_tokens, reply.completion_tokens,
                         f"{reply.cost_usd:.6f}", f"{reply.seconds:.1f}", reply.attempts])


def check_config() -> list[str]:
    """Problems that would stop a run, for a friendly message before spending money."""
    problems = []
    if not settings.llm_base_url:
        problems.append("LLM_BASE_URL is empty in app/.env")
    if not settings.llm_api_key and not is_local():
        problems.append("LLM_API_KEY is empty in app/.env")
    if not settings.model_text:
        problems.append("MODEL_TEXT is not set in app/.env")
    if is_local():
        # A local server that is not running gives a confusing connection error
        # much later, so check now while we can still explain it.
        try:
            import httpx
            root = settings.llm_base_url.rsplit("/v1", 1)[0]
            httpx.get(root, timeout=3.0)
        except Exception:
            problems.append(
                f"no local model server responding at {settings.llm_base_url} — "
                "start it with 'ollama serve' (or check the port)")
        problems += check_context_window()
    return problems


# Roughly the largest prompt the text pass produces, measured over 32 calls on a
# 13-page paper: 2,881 tokens. Used to check the window has room, not to size
# anything.
LARGEST_PROMPT_TOKENS = 3200


def check_context_window() -> list[str]:
    """Refuse to start if the model's window cannot hold a prompt and its reply.

    Worth a network call before every run, because the failure it prevents is
    invisible. Ollama's default window is 4,096 tokens and it does not error when
    a request exceeds it — it evicts tokens from the FRONT of the prompt and keeps
    generating. The front of these prompts is the instructions and the materials
    roster, so the model finishes an answer having forgotten what it was asked.
    The replies look well-formed and are quietly wrong.

    That cost one run 69 of 73 records before anyone noticed, and the only visible
    symptom was a low record count that looked like a difficult paper.

    OLLAMA_CONTEXT_LENGTH does not reliably fix it either: Ollama sizes the window
    from available VRAM and can override the environment variable. A window baked
    into the model with a Modelfile cannot be overridden — see MODEL_TEXT in .env.
    """
    needed = LARGEST_PROMPT_TOKENS + settings.llm_local_max_output_tokens
    try:
        import httpx
        root = settings.llm_base_url.rsplit("/v1", 1)[0]
        reply = httpx.post(f"{root}/api/show",
                           json={"model": settings.model_text}, timeout=5.0)
        info = reply.json()
    except Exception:                                        # noqa: BLE001
        return []            # not Ollama, or too old to ask — not a reason to stop

    window = 0
    for key, value in (info.get("model_info") or {}).items():
        if key.endswith(".context_length") and isinstance(value, int):
            window = max(window, value)
    for line in str(info.get("parameters") or "").splitlines():
        if line.strip().startswith("num_ctx"):
            try:
                window = int(line.split()[-1])
            except ValueError:
                pass
    if not window or window >= needed:
        return []
    return [
        f"{settings.model_text} has a context window of {window:,} tokens, but a "
        f"prompt plus its reply needs about {needed:,}. Ollama will not error — it "
        "silently drops the start of the prompt, so answers come back well-formed "
        "and wrong. Bake a larger window into the model:\n"
        "      printf 'FROM <model>\\nPARAMETER num_ctx 16384\\n' > /tmp/Modelfile\n"
        "      ollama create <model>-ctx -f /tmp/Modelfile\n"
        "    then point MODEL_TEXT at it and check `ollama ps` shows the new CONTEXT."
    ]


def measure_output(log: Path | None = None) -> int:
    """Print what each stage really produced, so OUTPUT_SHAPE can be re-derived.

    The reserved output allowance is charged against the daily quota, so these
    numbers decide how many papers fit in a day. They should be re-checked after a
    corpus run, and whenever the model changes — a chattier model needs more room.
    """
    import collections

    path = log or USAGE_LOG
    if not path.exists():
        print(f"No usage log at {path} — run the pipeline first.")
        return 1

    seen: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                prompt, completion = int(row["prompt_tokens"]), int(row["completion_tokens"])
            except (ValueError, KeyError):
                continue
            if prompt > 0:
                seen[row.get("stage", "")].append((prompt, completion))

    print(f"{'stage':<16}{'calls':>7}{'in avg':>9}{'out avg':>9}{'out max':>9}"
          f"{'now caps at':>13}{'suggest':>9}")
    for stage, calls in sorted(seen.items()):
        ins = [p for p, _ in calls]
        outs = [c for _, c in calls]
        in_avg, out_max = sum(ins) // len(ins), max(outs)
        # 40% headroom over the largest reply ever seen, rounded up to 100.
        suggested = int(-(-int(out_max * 1.4) // 100) * 100)

        if stage in SIZES_ITS_OWN_OUTPUT:
            print(f"{stage:<16}{len(calls):>7}{in_avg:>9}{sum(outs) // len(outs):>9}"
                  f"{out_max:>9}{'per table':>13}{'-':>9}"
                  f"  (sized by the caller from the value count)")
            continue

        ratio, floor, cap = _output_shape(stage)
        current = int(min(cap, max(floor, in_avg * ratio)))
        flag = ""
        if len(calls) < 10:
            flag = "  (too few calls to conclude)"
        elif current > suggested * 1.5:
            flag = "  <- wasteful, lower it"
        elif current < out_max:
            flag = "  <- TOO SMALL, replies are being cut off"
        print(f"{stage:<16}{len(calls):>7}{in_avg:>9}{sum(outs) // len(outs):>9}"
              f"{out_max:>9}{current:>13}{suggested:>9}{flag}")
    print("\nUpdate OUTPUT_SHAPE in this file if a line is marked.")
    print("Reserved output is charged against the daily quota, so an allowance you")
    print("never use costs you papers per day, not just money.")
    return 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Model access helpers.")
    parser.add_argument("--measure-output", action="store_true",
                        help="show real output sizes per stage, from the usage log")
    args = parser.parse_args()
    if args.measure_output:
        raise SystemExit(measure_output())
    parser.print_help()
