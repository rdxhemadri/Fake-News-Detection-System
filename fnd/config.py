"""Runtime configuration.

Every value can be changed with an environment variable, so the app behaves
the same in development, in Docker and on a server. No secret is baked into
the code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .resources import resource_root

DEFAULT_TRUSTED_SOURCES: tuple[str, ...] = (
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "bbc.co.uk",
    "nytimes.com",
    "theguardian.com",
    "washingtonpost.com",
    "npr.org",
    "thehindu.com",
    "indiatimes.com",
    "ndtv.com",
    "aljazeera.com",
)

DEFAULT_FACT_CHECKERS: tuple[str, ...] = (
    "snopes.com",
    "politifact.com",
    "factcheck.org",
    "altnews.in",
    "boomlive.in",
    "fullfact.org",
    "factly.in",
    "vishvasnews.com",
    "pib.gov.in",
    "africacheck.org",
    "dubawa.org",
    "chequeado.com",
    "aosfatos.org",
    "maldita.es",
    "newtral.es",
    "factcheck.afp.com",
)

DEFAULT_CRED1_URL = (
    "https://raw.githubusercontent.com/aloth/cred-1/main/data/cred1_compact.json"
)

DOTENV_PATH = resource_root() / ".env"


def load_dotenv(path: str | os.PathLike | None = None) -> dict[str, str]:
    """Load ``KEY=VALUE`` lines from a ``.env`` file into the environment.

    Existing environment variables are never overwritten. Set
    ``FND_DISABLE_DOTENV=true`` to ignore the file (tests do this).
    Returns only the keys that were loaded.
    """
    disabled = os.environ.get("FND_DISABLE_DOTENV", "").strip().lower()
    if disabled in {"1", "true", "yes", "on"}:
        return {}
    env_path = Path(path) if path is not None else DOTENV_PATH
    if path is None and not env_path.is_file():
        # Installed package: still read a .env from the folder the user runs in.
        cwd_env = Path.cwd() / ".env"
        if cwd_env.is_file():
            env_path = cwd_env
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    loaded: dict[str, str] = {}
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        if not key or not key.replace("_", "").isalnum():
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value.strip() if value and value.strip() else default


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if not raw or not raw.strip():
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _env_float(name: str, default: float, *, minimum: float = 0.1) -> float:
    raw = os.environ.get(name)
    if not raw or not raw.strip():
        return default
    try:
        return max(minimum, float(raw))
    except ValueError:
        return default


def _env_list(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.environ.get(name)
    if not raw or not raw.strip():
        return default
    items = tuple(item.strip().lower() for item in raw.split(",") if item.strip())
    return items or default


def _env_secret_list(name: str) -> tuple[str, ...]:
    """Read a comma-separated list without changing letter case."""
    raw = os.environ.get(name)
    if not raw or not raw.strip():
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    """Immutable settings object handed to every layer of the app."""

    transformer_model: str = "hamzab/roberta-fake-news-classification"
    enable_transformer: bool = True
    enable_legacy: bool = True
    enable_web_check: bool = True
    offline: bool = False

    ai_model: str = "Hello-SimpleAI/chatgpt-detector-roberta"
    enable_ai_check: bool = True
    enable_ai_transformer: bool = True

    # Separate clickbait / sensationalism signal (does not change Real/Fake).
    enable_clickbait: bool = True
    clickbait_model: str = ""

    max_content_chars: int = 20_000
    max_model_chars: int = 1_500
    max_upload_bytes: int = 2_000_000
    max_media_bytes: int = 50_000_000

    url_timeout: float = 10.0
    web_result_count: int = 8
    web_min_similarity: float = 0.25
    cache_ttl_seconds: int = 900

    allow_private_urls: bool = False

    host: str = "127.0.0.1"
    port: int = 5000
    debug: bool = False

    # Production HTTP hardening.
    security_headers: bool = True
    request_logging: bool = True

    # Public research-demo guardrails: banner, memory-only audits, safe rate
    # limit defaults and bounded concurrent analyses (0 = unlimited).
    demo_mode: bool = False
    max_concurrent_analyses: int = 0
    analysis_queue_timeout: float = 20.0

    trusted_sources: tuple[str, ...] = field(default=DEFAULT_TRUSTED_SOURCES)
    fact_checkers: tuple[str, ...] = field(default=DEFAULT_FACT_CHECKERS)

    # Claim-level verification and System 1 gatekeeper.
    enable_claims: bool = True
    max_claims: int = 5
    enable_decision: bool = True
    enable_satire_classifier: bool = True
    satire_model_path: str = ""
    # Optional transformer satire classifier trained with claim hard negatives.
    # Recommended when the ML extras are installed: the compact TF-IDF model
    # marks a noticeable share of short fact-checked claims as satire.
    satire_transformer_model: str = ""
    decision_provider: str = "heuristic"  # heuristic | laya | kev | jev | http
    decision_endpoint: str = ""
    decision_model: str = ""
    decision_api_key: str = ""
    decision_timeout: float = 10.0
    # Free local NLI stance model (needs [ml] extras, no API key). On by
    # default: when torch/transformers or the model are unavailable the
    # gatekeeper falls back to the heuristic rules without failing a check.
    enable_nli: bool = True
    nli_model: str = "cross-encoder/nli-deberta-v3-xsmall"
    # Non-English inputs route through multilingual NLI stance, optional
    # multilingual claim search and an optional multilingual verdict encoder.
    enable_multilingual: bool = True
    multilingual_nli_model: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
    multilingual_transformer_model: str = ""
    # Route English verdicts through the multilingual encoder too. Off by
    # default: the encoder is trained on claim-style text and short articles,
    # while the default RoBERTa model covers English article-style text.
    multilingual_transformer_english: bool = False
    # Temperature-scaling factor for the multilingual encoder confidence.
    # 0 means auto: read calibration.json from a local model folder, else 1.0.
    multilingual_transformer_temperature: float = 0.0

    # Deterministic provenance and OSINT layer.
    enable_provenance: bool = True
    enable_c2pa: bool = True
    # Free and keyless fact-check search is on by default. Setting
    # FND_FACT_CHECK_API_KEY switches to the optional Google Fact Check API.
    enable_fact_check_api: bool = True
    fact_check_api_key: str = ""
    factcheck_index_path: str = ""
    enable_domain_reputation: bool = True
    domain_reputation_url: str = DEFAULT_CRED1_URL
    domain_reputation_file: str = ""
    enable_external_osint: bool = False
    osint_timeout: float = 5.0
    enable_media_check: bool = True
    media_image_model: str = ""
    media_audio_model: str = ""
    media_detector_endpoint: str = ""
    media_detector_api_key: str = ""
    media_reverse_lookup_endpoint: str = ""
    media_reverse_lookup_api_key: str = ""
    media_reverse_lookup_timeout: float = 3.0

    # Optional System 2 agent, used only when confidence is uncertain.
    enable_agent: bool = False
    agent_endpoint: str = ""
    agent_model: str = ""
    agent_api_key: str = ""
    agent_uncertain_low: float = 0.35
    agent_uncertain_high: float = 0.75
    # Model-only verdicts (no evidence) are hints, not proof. When the agent is
    # enabled, ask it for a cited second opinion even if the first-pass score
    # was high; raw softmax confidence is known to be overconfident out of domain.
    agent_escalate_without_evidence: bool = True

    # Model brain (Hermes-style provider runtime, tools and fallback chain).
    # Empty provider means auto: local server first, then a provider with a key.
    brain_provider: str = ""
    brain_model: str = ""
    brain_base_url: str = ""
    brain_api_key: str = ""
    brain_fallback: str = ""
    brain_max_turns: int = 4
    brain_max_retries: int = 2
    brain_timeout: float = 60.0
    brain_session_db: str = ""
    # Some OpenAI-compatible gateways reject the default python-requests
    # User-Agent; set this to the value the gateway expects (sent as-is).
    brain_user_agent: str = ""
    aux_provider: str = ""
    aux_model: str = ""

    # API protection and shared state.
    api_keys: tuple[str, ...] = ()
    api_key_quotas: str = ""
    rate_limit_per_minute: int = 60
    trust_proxy: bool = False
    redis_url: str = ""
    usage_sqlite_path: str = ""

    # Audit bundles and notifications.
    audit_sqlite_path: str = ""
    audit_dir: str = ""
    audit_secret: str = ""
    database_url: str = ""
    webhook_url: str = ""
    slack_webhook_url: str = ""
    webhook_timeout: float = 4.0
    webhook_max_attempts: int = 3
    webhook_retry_backoff: float = 0.5
    webhook_queue_size: int = 100

    # Bounded evidence snapshots attached to audit bundles (optional).
    enable_evidence_snapshots: bool = True
    evidence_snapshot_fetch: bool = False
    evidence_snapshot_max_bytes: int = 256_000
    evidence_snapshot_excerpt_chars: int = 2_000
    evidence_snapshot_timeout: float = 5.0
    evidence_snapshot_wayback: bool = False
    evidence_snapshot_redact: bool = True
    evidence_snapshot_retention_days: int = 365
    evidence_snapshot_store: str = "inline"
    evidence_snapshot_dir: str = ""
    evidence_snapshot_s3_bucket: str = ""
    evidence_snapshot_s3_prefix: str = "fnd-evidence/"
    evidence_snapshot_s3_endpoint: str = ""

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings from ``FND_*`` environment variables and ``.env``."""
        load_dotenv()
        demo_mode = _env_bool("FND_DEMO_MODE", False)
        return cls(
            transformer_model=_env_str(
                "FND_TRANSFORMER_MODEL", "hamzab/roberta-fake-news-classification"
            ),
            enable_transformer=_env_bool("FND_ENABLE_TRANSFORMER", True),
            enable_legacy=_env_bool("FND_ENABLE_LEGACY", True),
            enable_web_check=_env_bool("FND_ENABLE_WEB_CHECK", True),
            offline=_env_bool("FND_OFFLINE", False),
            ai_model=_env_str(
                "FND_AI_MODEL", "Hello-SimpleAI/chatgpt-detector-roberta"
            ),
            enable_ai_check=_env_bool("FND_ENABLE_AI_CHECK", True),
            enable_ai_transformer=_env_bool("FND_ENABLE_AI_TRANSFORMER", True),
            enable_clickbait=_env_bool("FND_ENABLE_CLICKBAIT", True),
            clickbait_model=_env_str("FND_CLICKBAIT_MODEL", ""),
            max_content_chars=_env_int("FND_MAX_CONTENT_CHARS", 20_000, minimum=200),
            max_model_chars=_env_int("FND_MAX_MODEL_CHARS", 1_500, minimum=100),
            max_upload_bytes=_env_int("FND_MAX_UPLOAD_BYTES", 2_000_000, minimum=10_000),
            max_media_bytes=_env_int("FND_MAX_MEDIA_BYTES", 50_000_000, minimum=10_000),
            url_timeout=_env_float("FND_URL_TIMEOUT", 10.0),
            web_result_count=_env_int("FND_WEB_RESULT_COUNT", 8, minimum=1),
            web_min_similarity=_env_float("FND_WEB_MIN_SIMILARITY", 0.25, minimum=0.0),
            cache_ttl_seconds=_env_int("FND_CACHE_TTL", 900, minimum=0),
            allow_private_urls=_env_bool("FND_ALLOW_PRIVATE_URLS", False),
            host=_env_str("FND_HOST", "127.0.0.1"),
            port=_env_int("FND_PORT", 5000),
            debug=_env_bool("FND_DEBUG", False),
            security_headers=_env_bool("FND_SECURITY_HEADERS", True),
            request_logging=_env_bool("FND_REQUEST_LOGGING", True),
            demo_mode=demo_mode,
            max_concurrent_analyses=_env_int(
                "FND_MAX_CONCURRENT_ANALYSES", 2 if demo_mode else 0, minimum=0
            ),
            analysis_queue_timeout=_env_float(
                "FND_ANALYSIS_QUEUE_TIMEOUT", 20.0, minimum=0.0
            ),
            trusted_sources=_env_list("FND_TRUSTED_SOURCES", DEFAULT_TRUSTED_SOURCES),
            fact_checkers=_env_list("FND_FACT_CHECKERS", DEFAULT_FACT_CHECKERS),
            enable_claims=_env_bool("FND_ENABLE_CLAIMS", True),
            max_claims=_env_int("FND_MAX_CLAIMS", 5, minimum=1),
            enable_decision=_env_bool("FND_ENABLE_DECISION", True),
            enable_satire_classifier=_env_bool("FND_ENABLE_SATIRE_CLASSIFIER", True),
            satire_model_path=_env_str("FND_SATIRE_MODEL_PATH", ""),
            satire_transformer_model=_env_str("FND_SATIRE_TRANSFORMER_MODEL", ""),
            decision_provider=_env_str("FND_DECISION_PROVIDER", "heuristic").lower(),
            decision_endpoint=_env_str("FND_DECISION_ENDPOINT", ""),
            decision_model=_env_str("FND_DECISION_MODEL", ""),
            decision_api_key=_env_str("FND_DECISION_API_KEY", ""),
            decision_timeout=_env_float("FND_DECISION_TIMEOUT", 10.0, minimum=0.5),
            enable_nli=_env_bool("FND_ENABLE_NLI", True),
            nli_model=_env_str("FND_NLI_MODEL", "cross-encoder/nli-deberta-v3-xsmall"),
            enable_multilingual=_env_bool("FND_ENABLE_MULTILINGUAL", True),
            multilingual_nli_model=_env_str(
                "FND_MULTILINGUAL_NLI_MODEL",
                "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
            ),
            multilingual_transformer_model=_env_str(
                "FND_MULTILINGUAL_TRANSFORMER_MODEL", ""
            ),
            multilingual_transformer_english=_env_bool(
                "FND_MULTILINGUAL_TRANSFORMER_ENGLISH", False
            ),
            multilingual_transformer_temperature=_env_float(
                "FND_MULTILINGUAL_TRANSFORMER_TEMPERATURE", 0.0, minimum=0.0
            ),
            enable_provenance=_env_bool("FND_ENABLE_PROVENANCE", True),
            enable_c2pa=_env_bool("FND_ENABLE_C2PA", True),
            enable_fact_check_api=_env_bool("FND_ENABLE_FACT_CHECK_API", True),
            fact_check_api_key=_env_str("FND_FACT_CHECK_API_KEY", ""),
            factcheck_index_path=_env_str("FND_FACTCHECK_INDEX", ""),
            enable_domain_reputation=_env_bool("FND_ENABLE_DOMAIN_REPUTATION", True),
            domain_reputation_url=_env_str(
                "FND_DOMAIN_REPUTATION_URL", DEFAULT_CRED1_URL
            ),
            domain_reputation_file=_env_str("FND_DOMAIN_REPUTATION_FILE", ""),
            enable_external_osint=_env_bool("FND_ENABLE_EXTERNAL_OSINT", False),
            osint_timeout=_env_float("FND_OSINT_TIMEOUT", 5.0, minimum=0.5),
            enable_media_check=_env_bool("FND_ENABLE_MEDIA_CHECK", True),
            media_image_model=_env_str("FND_MEDIA_IMAGE_MODEL", ""),
            media_audio_model=_env_str("FND_MEDIA_AUDIO_MODEL", ""),
            media_detector_endpoint=_env_str("FND_MEDIA_DETECTOR_ENDPOINT", ""),
            media_detector_api_key=_env_str("FND_MEDIA_DETECTOR_API_KEY", ""),
            media_reverse_lookup_endpoint=_env_str(
                "FND_MEDIA_REVERSE_LOOKUP_ENDPOINT", ""
            ),
            media_reverse_lookup_api_key=_env_str(
                "FND_MEDIA_REVERSE_LOOKUP_API_KEY", ""
            ),
            media_reverse_lookup_timeout=_env_float(
                "FND_MEDIA_REVERSE_LOOKUP_TIMEOUT", 3.0, minimum=0.1
            ),
            enable_agent=_env_bool("FND_ENABLE_AGENT", False),
            agent_endpoint=_env_str("FND_AGENT_ENDPOINT", ""),
            agent_model=_env_str("FND_AGENT_MODEL", ""),
            agent_api_key=_env_str("FND_AGENT_API_KEY", ""),
            agent_uncertain_low=_env_float("FND_AGENT_UNCERTAIN_LOW", 0.35, minimum=0.0),
            agent_uncertain_high=_env_float("FND_AGENT_UNCERTAIN_HIGH", 0.75, minimum=0.0),
            agent_escalate_without_evidence=_env_bool(
                "FND_AGENT_ESCALATE_WITHOUT_EVIDENCE", True
            ),
            brain_provider=_env_str("FND_BRAIN_PROVIDER", ""),
            brain_model=_env_str("FND_BRAIN_MODEL", ""),
            brain_base_url=_env_str("FND_BRAIN_BASE_URL", ""),
            brain_api_key=_env_str("FND_BRAIN_API_KEY", ""),
            brain_fallback=_env_str("FND_BRAIN_FALLBACK", ""),
            brain_max_turns=_env_int("FND_BRAIN_MAX_TURNS", 4, minimum=1),
            brain_max_retries=_env_int("FND_BRAIN_MAX_RETRIES", 2, minimum=0),
            brain_timeout=_env_float("FND_BRAIN_TIMEOUT", 60.0, minimum=1.0),
            brain_session_db=_env_str("FND_BRAIN_SESSION_DB", ""),
            brain_user_agent=_env_str("FND_BRAIN_USER_AGENT", ""),
            aux_provider=_env_str("FND_AUX_PROVIDER", ""),
            aux_model=_env_str("FND_AUX_MODEL", ""),
            api_keys=_env_secret_list("FND_API_KEYS"),
            api_key_quotas=_env_str("FND_API_KEY_QUOTAS", ""),
            rate_limit_per_minute=_env_int(
                "FND_RATE_LIMIT_PER_MINUTE", 10 if demo_mode else 60, minimum=0
            ),
            trust_proxy=_env_bool("FND_TRUST_PROXY", False),
            redis_url=_env_str("FND_REDIS_URL", ""),
            usage_sqlite_path=_env_str("FND_USAGE_SQLITE_PATH", ""),
            audit_sqlite_path=_env_str("FND_AUDIT_SQLITE_PATH", ""),
            audit_dir=_env_str("FND_AUDIT_DIR", ""),
            audit_secret=_env_str("FND_AUDIT_SECRET", ""),
            database_url=_env_str("FND_DATABASE_URL", ""),
            webhook_url=_env_str("FND_WEBHOOK_URL", ""),
            slack_webhook_url=_env_str("FND_SLACK_WEBHOOK_URL", ""),
            webhook_timeout=_env_float("FND_WEBHOOK_TIMEOUT", 4.0),
            webhook_max_attempts=_env_int("FND_WEBHOOK_MAX_ATTEMPTS", 3, minimum=1),
            webhook_retry_backoff=_env_float(
                "FND_WEBHOOK_RETRY_BACKOFF", 0.5, minimum=0.0
            ),
            webhook_queue_size=_env_int("FND_WEBHOOK_QUEUE_SIZE", 100, minimum=1),
            enable_evidence_snapshots=_env_bool("FND_ENABLE_EVIDENCE_SNAPSHOTS", True),
            evidence_snapshot_fetch=_env_bool("FND_EVIDENCE_SNAPSHOT_FETCH", False),
            evidence_snapshot_max_bytes=_env_int(
                "FND_EVIDENCE_SNAPSHOT_MAX_BYTES", 256_000, minimum=1_000
            ),
            evidence_snapshot_excerpt_chars=_env_int(
                "FND_EVIDENCE_SNAPSHOT_EXCERPT_CHARS", 2_000, minimum=100
            ),
            evidence_snapshot_timeout=_env_float("FND_EVIDENCE_SNAPSHOT_TIMEOUT", 5.0, minimum=0.5),
            evidence_snapshot_wayback=_env_bool("FND_EVIDENCE_SNAPSHOT_WAYBACK", False),
            evidence_snapshot_redact=_env_bool("FND_EVIDENCE_SNAPSHOT_REDACT", True),
            evidence_snapshot_retention_days=_env_int(
                "FND_EVIDENCE_SNAPSHOT_RETENTION_DAYS", 365, minimum=0
            ),
            evidence_snapshot_store=_env_str("FND_EVIDENCE_SNAPSHOT_STORE", "inline").lower(),
            evidence_snapshot_dir=_env_str("FND_EVIDENCE_SNAPSHOT_DIR", ""),
            evidence_snapshot_s3_bucket=_env_str("FND_EVIDENCE_SNAPSHOT_S3_BUCKET", ""),
            evidence_snapshot_s3_prefix=_env_str(
                "FND_EVIDENCE_SNAPSHOT_S3_PREFIX", "fnd-evidence/"
            ),
            evidence_snapshot_s3_endpoint=_env_str("FND_EVIDENCE_SNAPSHOT_S3_ENDPOINT", ""),
        )

    @property
    def web_enabled(self) -> bool:
        """True when live verification may run."""
        return self.enable_web_check and not self.offline

    @property
    def api_auth_enabled(self) -> bool:
        """True when API clients must send one of the configured keys."""
        return bool(self.api_keys)
