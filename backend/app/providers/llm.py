import re

import httpx

from app.core.config import Settings
from app.providers.base import LLMProvider, RetrievedChunk, post_json

_DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
_DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
_DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)
_NO_CONTEXT_MESSAGE = (
    "No relevant context chunks were retrieved to answer this question."
)


def _tokenize_terms(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        tokens.append(raw)
        if "_" in raw:
            tokens.extend(part for part in raw.split("_") if part)
    filtered = [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1]
    return filtered or tokens


def _terms_match(query_term: str, line_tokens: set[str], line_lower: str) -> bool:
    if query_term in line_tokens or query_term in line_lower:
        return True
    if len(query_term) >= 4:
        stem = query_term[:4]
        return any(tok.startswith(stem) for tok in line_tokens)
    return False


def _score_line(
    line: str,
    query_terms: list[str],
    symbol_name: str | None,
) -> float:
    line_lower = line.lower()
    line_tokens = set(_tokenize_terms(line))
    if not line_tokens:
        return 0.0

    matched = sum(
        1 for term in set(query_terms) if _terms_match(term, line_tokens, line_lower)
    )
    score = float(matched) * 2.0
    if symbol_name and symbol_name.lower() in line_lower:
        score += 1.0
    if line.lstrip().startswith(("#", "//", '"""', "'''")):
        score += 0.25
    return score


def _summarize_chunk(
    chunk: RetrievedChunk, query_terms: list[str], max_lines: int = 2
) -> str:
    raw_lines = [line.strip() for line in chunk.content.splitlines()]
    candidates: list[tuple[int, float, str]] = []

    for idx, line in enumerate(raw_lines):
        normalized = " ".join(line.split())
        if not normalized or not _TOKEN_RE.search(normalized):
            continue
        score = _score_line(normalized, query_terms, chunk.symbol_name)
        candidates.append((idx, score, normalized))

    if not candidates:
        snippet = " ".join(chunk.content.split())[:220]
    else:
        ranked = sorted(candidates, key=lambda item: (-item[1], item[0]))
        chosen = sorted(ranked[:max_lines], key=lambda item: item[0])
        snippet = " | ".join(item[2] for item in chosen)
        if len(snippet) > 240:
            snippet = f"{snippet[:237].rstrip()}..."

    if chunk.symbol_name and chunk.symbol_name not in snippet:
        return f"- `{chunk.symbol_name}`: {snippet} {chunk.citation}"
    return f"- {snippet} {chunk.citation}"


def _build_grounded_prompts(
    query: str, chunks: list[RetrievedChunk]
) -> tuple[str, str]:
    system_prompt = (
        "You are a technical code and documentation assistant. "
        "Answer ONLY using the provided context chunks. "
        "Do not invent files, symbols, behavior, or line numbers not present in the context. "
        "Cite every factual claim inline using the exact [file_path:Lstart-Lend] tag of the supporting chunk. "
        "If the context is insufficient, state clearly that the retrieved context does not answer the question."
    )
    context_blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        symbol_suffix = f" (symbol: {chunk.symbol_name})" if chunk.symbol_name else ""
        context_blocks.append(
            f"[{idx}] {chunk.citation}{symbol_suffix}\n{chunk.content}"
        )
    user_prompt = "Context:\n" + "\n\n".join(context_blocks) + f"\n\nQuestion: {query}"
    return system_prompt, user_prompt


class ExtractiveGroundedLLMProvider(LLMProvider):
    """Deterministic offline answer builder grounded strictly in retrieved chunks."""

    def __init__(self, max_chunks: int = 5) -> None:
        self._max_chunks = max_chunks

    @property
    def name(self) -> str:
        """Return the provider identifier."""
        return "extractive"

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        """Select top-scoring lines from retrieved chunks and format cited bullet statements."""
        if not chunks:
            return _NO_CONTEXT_MESSAGE

        query_terms = _tokenize_terms(query)
        bullets = [
            _summarize_chunk(chunk, query_terms) for chunk in chunks[: self._max_chunks]
        ]
        return "\n".join(bullets)


class OpenAICompatibleLLMProvider(LLMProvider):
    """HTTP LLM provider targeting OpenAI-compatible /chat/completions endpoints."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 60.0,
        temperature: float = 0.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url:
            raise ValueError("base_url must not be empty")

        self._endpoint = f"{cleaned_url}/chat/completions"
        self._model = model
        self._api_key = api_key
        self._timeout = timeout
        self._temperature = temperature
        self._transport = transport

    @property
    def name(self) -> str:
        """Return the provider identifier including model name."""
        return f"openai_compatible:{self._model}"

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        """Generate a cited answer from retrieved chunks via /chat/completions."""
        if not chunks:
            return _NO_CONTEXT_MESSAGE

        system_prompt, user_prompt = _build_grounded_prompts(query, chunks)
        headers = (
            {"Authorization": f"Bearer {self._api_key}"} if self._api_key else None
        )
        payload = post_json(
            self._endpoint,
            {
                "model": self._model,
                "temperature": self._temperature,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            headers=headers,
            timeout=self._timeout,
            transport=self._transport,
        )

        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("LLM response missing 'choices'")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("LLM response contained empty message content")
        return content.strip()


class GeminiLLMProvider(LLMProvider):
    """HTTP LLM provider targeting the Google Gemini generateContent REST API."""

    def __init__(
        self,
        api_key: str,
        model: str = _DEFAULT_GEMINI_MODEL,
        base_url: str = _DEFAULT_GEMINI_BASE_URL,
        timeout: float = 60.0,
        temperature: float = 0.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("api_key must not be empty")
        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url:
            raise ValueError("base_url must not be empty")

        self._api_key = api_key.strip()
        self._model = model
        self._endpoint = f"{cleaned_url}/models/{model}:generateContent"
        self._timeout = timeout
        self._temperature = temperature
        self._transport = transport

    @property
    def name(self) -> str:
        """Return the provider identifier including model name."""
        return f"gemini:{self._model}"

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        """Generate a cited answer from retrieved chunks via Gemini generateContent."""
        if not chunks:
            return _NO_CONTEXT_MESSAGE

        system_prompt, user_prompt = _build_grounded_prompts(query, chunks)
        payload = post_json(
            self._endpoint,
            {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": self._temperature},
            },
            headers={"x-goog-api-key": self._api_key},
            timeout=self._timeout,
            transport=self._transport,
        )

        candidates = payload.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise RuntimeError("Gemini response missing 'candidates'")
        content = (
            candidates[0].get("content") if isinstance(candidates[0], dict) else None
        )
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list) or not parts:
            raise RuntimeError("Gemini response missing 'parts'")

        text = "".join(
            part.get("text", "")
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ).strip()
        if not text:
            raise RuntimeError("Gemini response contained empty text")
        return text


def create_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate the configured LLMProvider from application settings."""
    provider = settings.llm_provider.strip().lower()

    if provider == "extractive":
        return ExtractiveGroundedLLMProvider()

    if provider == "auto":
        if settings.llm_base_url or settings.llm_api_key:
            return OpenAICompatibleLLMProvider(
                base_url=settings.llm_base_url or _DEFAULT_OPENAI_BASE_URL,
                model=settings.llm_model or _DEFAULT_OPENAI_MODEL,
                api_key=settings.llm_api_key,
            )
        if settings.gemini_api_key:
            return GeminiLLMProvider(
                api_key=settings.gemini_api_key,
                model=settings.llm_model or _DEFAULT_GEMINI_MODEL,
                base_url=settings.llm_base_url or _DEFAULT_GEMINI_BASE_URL,
            )
        return ExtractiveGroundedLLMProvider()

    if provider in {"openai_compatible", "openai"}:
        if provider == "openai_compatible" and not settings.llm_base_url:
            raise ValueError(
                "LLM_BASE_URL is required for openai_compatible LLM provider"
            )
        return OpenAICompatibleLLMProvider(
            base_url=settings.llm_base_url or _DEFAULT_OPENAI_BASE_URL,
            model=settings.llm_model or _DEFAULT_OPENAI_MODEL,
            api_key=settings.llm_api_key,
        )

    if provider == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required for gemini LLM provider")
        return GeminiLLMProvider(
            api_key=settings.gemini_api_key,
            model=settings.llm_model or _DEFAULT_GEMINI_MODEL,
            base_url=settings.llm_base_url or _DEFAULT_GEMINI_BASE_URL,
        )

    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider!r}")
