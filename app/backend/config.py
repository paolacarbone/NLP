"""Application settings, read once from the .env file.

Every other module imports `settings` from here rather than reading environment
variables itself, so there is exactly one place where configuration is defined.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

APP_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=APP_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Datastore ---
    # A SQLite file next to the project. No credentials, no network, no quota,
    # and it can be backed up by copying it. Replaced Google Sheets, which cost
    # the project a write-quota workaround and an outright failure when
    # re-loading the only paper in the spreadsheet.
    db_path: str = "data/dataset.db"

    # --- Local paths (relative to the app directory unless absolute) ---
    pdf_dir: str = "../corpus/test_pdfs"
    pipeline_output_dir: str = "../experiments"

    # --- Language model (used by the pipeline, not by the web app) ---
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: str = ""
    model_text: str = ""
    model_tables: str = ""
    model_verify: str = ""
    llm_max_retries: int = 4
    llm_timeout_seconds: int = 180
    llm_cost_ceiling: float = 1.0
    # Tokens-per-minute allowance of the account. Groq's free tier is 12000;
    # paid tiers and OpenAI are far higher. The client paces itself to stay under.
    # Tokens per minute the account allows. Measured, not guessed: Groq's free tier
    # for openai/gpt-oss-120b rejected a 9,150-token request against a stated limit
    # of 8,000. Input AND reserved output both count. Raise this only against a
    # provider's actual quoted figure for the tier in use.
    llm_tpm_limit: int = 8000
    # Characters of paper text per request. Roughly 4 characters per token.
    # Kept well below the rate limit because the REPLY also counts: a table-heavy
    # chunk produces more output than input, and an over-large chunk gets its
    # answer truncated, silently losing records.
    llm_chunk_chars: int = 9000
    # Explicit output allowance. Providers default to a low cap (Groq: 4096) and
    # cut the answer at it without erroring.
    llm_max_output_tokens: int = 8000

    # A model running on this machine needs smaller work: it generates far slower
    # than a hosted API, and its context window has to hold the prompt and the
    # reply together. These apply automatically when the base URL is local.
    llm_local_chunk_chars: int = 5000
    # Measured, not guessed, and raised twice as the measurements improved.
    #
    # At 2,500 it cut off 13 of 32 replies on one paper. At 4,200 it still cut off
    # 9: across 32 calls the longest reply came to 3,942 tokens, which is the cap
    # rather than the answer — a reply that stops at the limit has lost records,
    # and the salvage-and-retry path then inflates duplicates.
    #
    # 4,200 was chosen when Ollama's context window was 4,096, so prompt and reply
    # together had nowhere to go. With num_ctx at 16,384 (see MODEL_TEXT in .env)
    # there is room: the largest prompt measured was 2,881 tokens, so 8,000 of
    # output leaves roughly 5,500 spare in the window.
    #
    # The cost is generation time on a laptop, and only for the chunks that
    # actually need the room — most replies are near the 1,400-token median and
    # are unaffected. Losing records is the more expensive problem.
    llm_local_max_output_tokens: int = 8000
    # Long enough for the largest table in the corpus. Root causes' Table 1 holds
    # 56 values, which is roughly 7,700 tokens of JSON; at the ~7 tokens/second an
    # 8B model manages on this laptop that is about 18 minutes, and the previous
    # 900-second limit turned it into an APITimeoutError followed by four retries
    # — each one paying the same 15 minutes again before failing.
    #
    # A timeout that fires on work which would have succeeded is worse than no
    # timeout: it costs the full wait and returns nothing. This is a backstop for
    # a genuinely hung server, so it should sit well above the slowest real call.
    llm_local_timeout_seconds: int = 2400

    # --- Behaviour ---
    cache_ttl_seconds: int = 60
    cors_origins: str = "http://localhost:8000,http://127.0.0.1:8000"
    editor_name: str = "unknown"

    def _resolve(self, raw: str) -> Path:
        p = Path(raw)
        return p if p.is_absolute() else (APP_DIR / p).resolve()

    @property
    def pdf_path(self) -> Path:
        return self._resolve(self.pdf_dir)

    @property
    def pipeline_path(self) -> Path:
        return self._resolve(self.pipeline_output_dir)

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
