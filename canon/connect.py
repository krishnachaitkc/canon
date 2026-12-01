"""Paste a key (or a URL, or a code snippet) and get a working model route.

1. Recognise the key by its shape. That sends the key nowhere.
2. Only if the shape is unknown, ask the big providers one at a time to list their models.
   The first one that accepts the key wins. `probe=False` turns this off.
3. Pick a sensible model from the provider's own model list.

The model calls themselves still go through `canon.llm`; this module only decides the route
(`provider/name`) and the base URL.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable
from urllib.parse import urlparse

import requests

TIMEOUT = 20


@dataclass(frozen=True)
class Provider:
    id: str
    label: str
    kind: str  # the canon.llm provider: openai, anthropic, gemini or deepseek
    base_url: str | None
    prefer: tuple[str, ...] = ()  # model-name fragments, best first


PROVIDERS: dict[str, Provider] = {
    p.id: p
    for p in (
        Provider("anthropic", "Claude (Anthropic)", "anthropic", None, ("sonnet", "haiku", "opus")),
        Provider(
            "openai",
            "OpenAI",
            "openai",
            "https://api.openai.com/v1",
            ("gpt-6-luna", "gpt-6-mini", "gpt-5.5-mini", "gpt-5-mini", "gpt-4.1-mini", "gpt-4o-mini", "mini"),
        ),
        Provider("deepseek", "DeepSeek", "deepseek", "https://api.deepseek.com", ("deepseek-flash", "deepseek-chat")),
        Provider(
            "gemini",
            "Gemini (Google)",
            "gemini",
            None,
            ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "flash-lite", "flash"),
        ),
        Provider(
            "openrouter",
            "OpenRouter",
            "openai",
            "https://openrouter.ai/api/v1",
            ("deepseek/deepseek-flash", "deepseek/deepseek-chat", "anthropic/claude-sonnet", "google/gemini", "openai/gpt"),
        ),
        Provider("groq", "Groq", "openai", "https://api.groq.com/openai/v1", ("gpt-oss-120b", "llama-3.3-70b", "70b")),
        Provider("xai", "xAI", "openai", "https://api.x.ai/v1", ("mini", "fast", "grok")),
        Provider("nvidia", "NVIDIA", "openai", "https://integrate.api.nvidia.com/v1", ("deepseek", "llama-3.3-70b", "70b")),
        Provider("perplexity", "Perplexity", "openai", "https://api.perplexity.ai", ("sonar",)),
        Provider("fireworks", "Fireworks", "openai", "https://api.fireworks.ai/inference/v1", ("deepseek", "llama", "qwen")),
        Provider("together", "Together", "openai", "https://api.together.xyz/v1", ("deepseek", "Llama-3.3-70B", "70B")),
        Provider("cerebras", "Cerebras", "openai", "https://api.cerebras.ai/v1", ("gpt-oss", "llama-3.3-70b", "70b")),
        Provider("huggingface", "Hugging Face", "openai", "https://router.huggingface.co/v1", ("deepseek", "Llama-3.3-70B", "Instruct")),
        Provider("gateway", "your endpoint", "openai", None, ("deepseek", "gpt", "claude", "gemini", "llama", "qwen")),
    )
}

# Order matters: the specific `sk-` shapes come before the plain DeepSeek one.
KEY_SHAPES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"^sk-ant-[A-Za-z0-9_\-]{20,}$"), "anthropic"),
    (re.compile(r"^sk-or-[A-Za-z0-9_\-]{20,}$"), "openrouter"),
    (re.compile(r"^sk-(proj|svcacct|admin)-[A-Za-z0-9_\-]{20,}$"), "openai"),
    (re.compile(r"^sk-[A-Za-z0-9_\-]*T3BlbkFJ[A-Za-z0-9_\-]*$"), "openai"),
    (re.compile(r"^sk-[a-z0-9]{32}$"), "deepseek"),
    (re.compile(r"^(AIza[A-Za-z0-9_\-]{30,}|AQ\.[A-Za-z0-9_\-.]{20,})$"), "gemini"),
    (re.compile(r"^gsk_[A-Za-z0-9]{20,}$"), "groq"),
    (re.compile(r"^xai-[A-Za-z0-9]{20,}$"), "xai"),
    (re.compile(r"^nvapi-[A-Za-z0-9_\-]{20,}$"), "nvidia"),
    (re.compile(r"^pplx-[A-Za-z0-9]{20,}$"), "perplexity"),
    (re.compile(r"^fw_[A-Za-z0-9]{16,}$"), "fireworks"),
    (re.compile(r"^tgp_v1_[A-Za-z0-9_\-]{20,}$"), "together"),
    (re.compile(r"^csk-[A-Za-z0-9]{20,}$"), "cerebras"),
    (re.compile(r"^hf_[A-Za-z0-9]{20,}$"), "huggingface"),
]

# Hosts we know, for a pasted URL.
HOSTS = {
    "api.anthropic.com": "anthropic",
    "api.openai.com": "openai",
    "api.deepseek.com": "deepseek",
    "generativelanguage.googleapis.com": "gemini",
    "openrouter.ai": "openrouter",
    "api.groq.com": "groq",
    "api.x.ai": "xai",
    "integrate.api.nvidia.com": "nvidia",
    "api.perplexity.ai": "perplexity",
    "api.fireworks.ai": "fireworks",
    "api.together.xyz": "together",
    "api.cerebras.ai": "cerebras",
    "router.huggingface.co": "huggingface",
}

# Used when a known provider's model list cannot be read (busy, down, no list): the one tiny
# test call then decides. Only names Canon has used.
DEFAULT_MODEL = {
    "deepseek": "deepseek-flash",
    "gemini": "gemini-3.5-flash-lite",
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-6-luna",
}
RETRY_PAUSE = 2.0

# Asked in this order when a key's shape is unknown.
PROBE_ORDER = ("openai", "deepseek", "anthropic", "gemini", "openrouter")

NOT_CHAT = (
    "embed", "embedding", "tts", "whisper", "dall-e", "image", "audio", "realtime", "moderation",
    "transcribe", "search", "rerank", "vision-preview", "guard", "babbage", "davinci", "veo",
    "imagen", "aqa", "speech", "computer-use", "codex",
)

_URL = re.compile(r"https?://[^\s\"'<>)`,]+")
_MODEL = re.compile(r"""["']?model(?:_name|_id)?["']?\s*[:=]\s*["']([^"'\s]+)["']""", re.I)
_LABELLED_KEY = re.compile(
    r"""(?:api[_-]?key|x-api-key|x-goog-api-key|bearer|token)["']?\s*[:=]?\s*["']?([A-Za-z0-9._\-]{16,})""",
    re.I,
)
_TOKEN = re.compile(r"[A-Za-z0-9._\-]{20,}")
_URL_TAILS = ("/chat/completions", "/completions", "/messages", "/models", "/responses")


@dataclass
class Pasted:
    key: str = ""
    base_url: str | None = None
    model: str | None = None
    provider: str | None = None  # from the key's shape or the URL's host
    how: str = ""  # how the provider was recognised, for the screen


@dataclass
class Connection:
    ok: bool
    message: str
    provider: str | None = None
    label: str = ""
    kind: str | None = None
    base_url: str | None = None
    key: str = ""
    model: str | None = None
    models: list[str] = field(default_factory=list)
    tried: list[tuple[str, bool]] = field(default_factory=list)
    how: str = ""

    @property
    def route(self) -> str | None:
        return f"{self.kind}/{self.model}" if self.kind and self.model else None

    def route_for(self, model: str) -> str:
        return f"{self.kind}/{model}"

    @property
    def tried_line(self) -> str:
        return ", ".join(f"{label} {'✓' if ok else '✗'}" for label, ok in self.tried)


def shape_of(key: str) -> str | None:
    """The provider a key belongs to, from its shape alone."""
    key = (key or "").strip()
    for pattern, provider in KEY_SHAPES:
        if pattern.match(key):
            return provider
    return None


def _clean_base(url: str) -> str:
    url = url.rstrip("/.;")
    for tail in _URL_TAILS:
        if url.endswith(tail):
            url = url[: -len(tail)]
    return url.rstrip("/")


def read_paste(text: str) -> Pasted:
    """A key, an address and a model name from whatever was pasted: a bare key, a URL, or code."""
    text = (text or "").strip()
    out = Pasted()
    if not text:
        return out

    url_match = _URL.search(text)
    if url_match:
        out.base_url = _clean_base(url_match.group(0))
    model_match = _MODEL.search(text)
    if model_match:
        out.model = model_match.group(1)

    rest = _URL.sub(" ", text)
    tokens = [t.strip("\"'`,;") for t in re.split(r"\s+", rest) if t.strip("\"'`,;")]
    # A token with a known shape wins, then a labelled key, then a bare single token.
    shaped = [t for t in tokens if shape_of(t)]
    if not shaped:
        shaped = [m.group(0) for m in _TOKEN.finditer(rest) if shape_of(m.group(0))]
    if shaped:
        out.key = shaped[0]
    else:
        labelled = _LABELLED_KEY.search(rest)
        if labelled:
            out.key = labelled.group(1)
        elif len(tokens) == 1:
            out.key = tokens[0]
        else:
            longest = max(_TOKEN.findall(rest), key=len, default="")
            out.key = longest if longest != out.model else ""

    if out.base_url:
        host = (urlparse(out.base_url).hostname or "").lower()
        known = HOSTS.get(host)
        if known:
            out.provider, out.how = known, f"the address ({host})"
            if known in ("anthropic", "gemini"):
                out.base_url = None  # canon.llm knows these addresses itself
            elif PROVIDERS[known].base_url and out.base_url.rstrip("/") == PROVIDERS[known].base_url.rstrip("/"):
                out.base_url = None
        elif "anthropic" in host or text.find("/messages") >= 0 and "/chat/completions" not in text:
            out.provider, out.how = "anthropic", "the address (Anthropic-style /messages)"
        else:
            out.provider, out.how = "gateway", "the address you pasted"
    if not out.provider and out.key:
        shaped_provider = shape_of(out.key)
        if shaped_provider:
            out.provider, out.how = shaped_provider, "the key's shape"
    return out


# ---- asking a provider for its models (free, sends no script text) ----

Getter = Callable[..., "requests.Response"]


def _models_request(provider: Provider, key: str, base_url: str | None) -> tuple[str, dict]:
    if provider.kind == "anthropic":
        base = (base_url or "https://api.anthropic.com").rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        return base + "/models?limit=100", {"x-api-key": key, "anthropic-version": "2023-06-01"}
    if provider.kind == "gemini":
        return (
            "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
            {"x-goog-api-key": key},
        )
    base = (base_url or provider.base_url or "").rstrip("/")
    return base + "/models", {"Authorization": f"Bearer {key}"}


def _model_names(provider: Provider, data) -> list[str]:
    if provider.kind == "gemini":
        names = []
        for item in (data or {}).get("models", []):
            methods = item.get("supportedGenerationMethods") or []
            if methods and "generateContent" not in methods:
                continue
            names.append(str(item.get("name", "")).removeprefix("models/"))
        return [n for n in names if n]
    items = data.get("data", data) if isinstance(data, dict) else data
    rows = []
    for item in items or []:
        if isinstance(item, dict) and item.get("id"):
            rows.append((item.get("created") or 0, str(item["id"])))
        elif isinstance(item, str):
            rows.append((0, item))
    if any(created for created, _ in rows):
        rows.sort(key=lambda row: -row[0])  # newest first
    return [name for _, name in rows]


def list_models(
    provider_id: str, key: str, base_url: str | None = None, get: Getter = requests.get
) -> tuple[bool, list[str], str]:
    """(accepted, model names, problem). 401/403 means the key is not this provider's."""
    provider = PROVIDERS[provider_id]
    url, headers = _models_request(provider, key, base_url)
    response = None
    for attempt in range(2):  # one quiet retry for a busy or flaky provider
        try:
            response = get(url, headers=headers, timeout=TIMEOUT)
        except requests.RequestException as exc:
            if attempt == 0:
                time.sleep(RETRY_PAUSE)
                continue
            return False, [], f"could not reach {url.split('?')[0]}: {type(exc).__name__}"
        if response.status_code in (429, 500, 502, 503, 504) and attempt == 0:
            time.sleep(RETRY_PAUSE)
            continue
        break
    if response.status_code in (401, 403):
        return False, [], "the key was not accepted"
    if response.status_code >= 400:
        return False, [], f"{url.split('?')[0]} answered HTTP {response.status_code}"
    try:
        return True, _model_names(provider, response.json()), ""
    except ValueError:
        return False, [], f"{url.split('?')[0]} did not answer with JSON"


def chat_models(names: list[str]) -> list[str]:
    return [n for n in names if not any(word in n.lower() for word in NOT_CHAT)]


def pick_model(provider_id: str, names: list[str]) -> str | None:
    """The first model matching the provider's preferences, else the first chat model."""
    usable = chat_models(names) or list(names)
    for fragment in PROVIDERS[provider_id].prefer:
        for name in usable:
            if fragment.lower() in name.lower() and "preview" not in name.lower():
                return name
        for name in usable:
            if fragment.lower() in name.lower():
                return name
    return usable[0] if usable else None


def _gateway_lists(key: str, base_url: str, get: Getter) -> tuple[bool, list[str], str, str]:
    """A private gateway: try {base}/models, then {base}/v1/models. Returns the working base too."""
    ok, names, problem = list_models("gateway", key, base_url, get)
    if ok or base_url.rstrip("/").endswith("/v1"):
        return ok, names, problem, base_url
    with_v1 = base_url.rstrip("/") + "/v1"
    ok2, names2, problem2 = list_models("gateway", key, with_v1, get)
    if ok2:
        return ok2, names2, problem2, with_v1
    return ok, names, problem, base_url


def connect(text: str, probe: bool = True, get: Getter = requests.get) -> Connection:
    """Steps 1-3: recognise, (maybe) probe, pick a model. The caller runs the tiny test call."""
    pasted = read_paste(text)
    if not pasted.key and not pasted.base_url:
        return Connection(False, "Paste an API key first.")
    if not pasted.key:
        return Connection(False, "I found an address but no key. Paste the key too.", base_url=pasted.base_url)

    tried: list[tuple[str, bool]] = []
    if pasted.provider:
        candidates = [pasted.provider]
    elif probe:
        candidates = list(PROBE_ORDER)
    else:
        return Connection(
            False,
            "This key isn't from a provider I recognise by its shape. Ask for the address (URL) "
            "and paste it here too, or allow trying other companies.",
            key=pasted.key,
        )

    problem = ""
    for provider_id in candidates:
        provider = PROVIDERS[provider_id]
        label = provider.label
        base = pasted.base_url
        if provider_id == "gateway":
            ok, names, problem, base = _gateway_lists(pasted.key, base or "", get)
            label = urlparse(base).hostname or "your endpoint"
        else:
            ok, names, problem = list_models(provider_id, pasted.key, base, get)
        tried.append((label, ok))
        if not ok and provider_id == "gateway" and pasted.model and "not accepted" not in problem:
            # Some gateways have no model list. A model name in the paste is enough to try.
            ok, names = True, [pasted.model]
        if (
            not ok
            and provider_id == pasted.provider
            and "not accepted" not in problem
            and (pasted.model or provider_id in DEFAULT_MODEL)
        ):
            # The key's provider is known but its model list could not be read (busy, down).
            # That list only picks a model, so use the usual one; the test call decides.
            ok, names = True, [pasted.model or DEFAULT_MODEL[provider_id]]
        if not ok:
            continue
        model = pasted.model if pasted.model else pick_model(provider_id, names)
        if not model:
            return Connection(
                False,
                f"{label} accepted the key but listed no models. Paste the model name too, "
                'for example model="name-of-model".',
                provider=provider_id, label=label, kind=provider.kind, base_url=base,
                key=pasted.key, tried=tried, how=pasted.how or "asking the provider",
            )
        listed = chat_models(names) or names
        if model not in listed:
            listed = [model, *listed]
        return Connection(
            True,
            f"{label} accepted the key.",
            provider=provider_id,
            label=label,
            kind=provider.kind,
            base_url=base if provider.kind in ("openai", "deepseek", "anthropic") else None,
            key=pasted.key,
            model=model,
            models=listed,
            tried=tried,
            how=pasted.how or "asking the providers one at a time",
        )

    if pasted.provider == "gateway":
        if "not accepted" in problem:
            message = "That server rejected the key. Check the key was copied whole."
        elif "HTTP 404" in problem or "HTTP 405" in problem:
            message = (
                "That server does not share its list of models. Ask them which model to use "
                "and type it in the Model name box."
            )
        else:
            message = (
                f"Canon could not reach that address ({problem}). Check the URL, or paste "
                "their whole code example."
            )
    elif pasted.provider:
        reason = "" if problem == "the key was not accepted" else f" ({problem})"
        message = f"{PROVIDERS[pasted.provider].label} did not accept this key{reason}."
    else:
        message = (
            "None of the big providers accepted this key, so it is probably for a private "
            "company gateway. Ask for the address (URL) and paste it here too."
        )
    return Connection(False, message, key=pasted.key, tried=tried, how=pasted.how)
