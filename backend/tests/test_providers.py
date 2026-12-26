import builtins
import json
import sys
from types import SimpleNamespace

import httpx
import pytest

from app.core.config import Settings
from app.providers import (
    EmbeddingProvider,
    ExtractiveGroundedLLMProvider,
    FastEmbedProvider,
    GeminiLLMProvider,
    LLMProvider,
    OpenAICompatibleEmbeddingProvider,
    OpenAICompatibleLLMProvider,
    RetrievedChunk,
    create_embedding_provider,
    create_llm_provider,
)


def _sample_chunk(
    *,
    chunk_id: str = "c1",
    file_path: str = "app/auth.py",
    start_line: int = 10,
    end_line: int = 22,
    symbol_name: str | None = "verify_token",
    content: str = (
        "def verify_token(token: str):\n"
        "    # Validates JWT signature and expiry.\n"
        "    return decode(token)"
    ),
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        repo_id="r1",
        file_path=file_path,
        start_line=start_line,
        end_line=end_line,
        symbol_name=symbol_name,
        content=content,
        bm25_score=2.1,
        bm25_rank=1,
        vector_score=0.88,
        vector_rank=1,
        rrf_score=0.032,
    )


def test_extractive_llm_includes_exact_citations():
    chunks = [_sample_chunk()]
    llm = ExtractiveGroundedLLMProvider()
    assert isinstance(llm, LLMProvider)
    assert llm.name == "extractive"

    answer = llm.generate("How is the token verified?", chunks)
    assert "[app/auth.py:L10-L22]" in answer
    assert "verify_token" in answer
    lines = [line for line in answer.splitlines() if line.strip()]
    assert lines
    assert all(
        line.startswith("- ") and line.endswith("[app/auth.py:L10-L22]")
        for line in lines
    )


def test_extractive_llm_handles_empty_chunks_and_ranks_matching_lines():
    llm = ExtractiveGroundedLLMProvider()
    empty_answer = llm.generate("Where is retry logic?", [])
    assert "[" not in empty_answer
    assert "no relevant" in empty_answer.lower()

    chunk = _sample_chunk(
        chunk_id="c2",
        file_path="app/client.py",
        start_line=40,
        end_line=55,
        symbol_name="fetch_data",
        content=(
            "def fetch_data(url: str) -> dict:\n"
            "    headers = {'Accept': 'application/json'}\n"
            "    # Retries transient 503 errors with exponential backoff.\n"
            "    return request_with_retry(url, headers=headers)"
        ),
    )
    answer = llm.generate("How does retry backoff work?", [chunk])
    assert "exponential backoff" in answer
    assert answer.strip().endswith("[app/client.py:L40-L55]")


def test_auto_llm_selects_extractive_without_keys():
    s = Settings(
        _env_file=None, llm_provider="auto", llm_api_key=None, gemini_api_key=None
    )
    assert isinstance(create_llm_provider(s), ExtractiveGroundedLLMProvider)


def test_llm_factory_selects_configured_providers_and_validates():
    s_openai_auto = Settings(
        _env_file=None,
        llm_provider="auto",
        llm_api_key="sk-test",
        llm_model="gpt-4o-mini",
    )
    openai_llm = create_llm_provider(s_openai_auto)
    assert isinstance(openai_llm, OpenAICompatibleLLMProvider)
    assert "gpt-4o-mini" in openai_llm.name

    s_ollama_auto = Settings(
        _env_file=None,
        llm_provider="auto",
        llm_base_url="http://localhost:11434/v1",
        llm_api_key=None,
        llm_model="qwen2.5-coder",
    )
    ollama_llm = create_llm_provider(s_ollama_auto)
    assert isinstance(ollama_llm, OpenAICompatibleLLMProvider)

    s_gemini_auto = Settings(
        _env_file=None,
        llm_provider="auto",
        gemini_api_key="gem-key",
    )
    gemini_llm = create_llm_provider(s_gemini_auto)
    assert isinstance(gemini_llm, GeminiLLMProvider)
    assert "gemini" in gemini_llm.name

    s_forced_extractive = Settings(
        _env_file=None,
        llm_provider="extractive",
        llm_api_key="sk-test",
        gemini_api_key="gem-key",
    )
    assert isinstance(
        create_llm_provider(s_forced_extractive), ExtractiveGroundedLLMProvider
    )

    with pytest.raises(ValueError, match="LLM_BASE_URL"):
        create_llm_provider(Settings(_env_file=None, llm_provider="openai_compatible"))

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        create_llm_provider(Settings(_env_file=None, llm_provider="gemini"))

    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        create_llm_provider(Settings(_env_file=None, llm_provider="unknown"))


def test_embedding_factory_selects_configured_providers_and_validates():
    s_default = Settings(_env_file=None)
    emb = create_embedding_provider(s_default)
    assert isinstance(emb, FastEmbedProvider)
    assert isinstance(emb, EmbeddingProvider)
    assert emb.dimension == 384

    s_openai = Settings(
        _env_file=None,
        embedding_provider="openai_compatible",
        embedding_base_url="https://api.example.com/v1",
        embedding_api_key="sk-emb",
        embedding_model="text-embedding-3-small",
        embedding_dim=1536,
    )
    emb_openai = create_embedding_provider(s_openai)
    assert isinstance(emb_openai, OpenAICompatibleEmbeddingProvider)
    assert emb_openai.dimension == 1536

    with pytest.raises(ValueError, match="EMBEDDING_BASE_URL"):
        create_embedding_provider(
            Settings(_env_file=None, embedding_provider="openai_compatible")
        )

    with pytest.raises(ValueError, match="Unsupported embedding provider"):
        create_embedding_provider(
            Settings(_env_file=None, embedding_provider="unknown")
        )


def test_fastembed_provider_imports_lazily_and_embeds(monkeypatch):
    real_import = builtins.__import__
    seen_calls: list[tuple[str, list[str]]] = []

    class _FakeArray:
        def __init__(self, values: list[float]) -> None:
            self._values = values

        def tolist(self) -> list[float]:
            return list(self._values)

    class _FakeTextEmbedding:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def embed(self, texts: list[str]):
            seen_calls.append((self.model_name, list(texts)))
            return [
                _FakeArray([float(idx + 1), 0.5, 0.25]) for idx, _ in enumerate(texts)
            ]

    # Instantiation and empty input must not import fastembed
    def _forbid_fastembed(name, *args, **kwargs):
        if name == "fastembed":
            raise AssertionError("fastembed imported prematurely")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _forbid_fastembed)
    provider = FastEmbedProvider(model_name="BAAI/bge-small-en-v1.5", dimension=3)
    assert provider.dimension == 3
    assert provider.embed_documents([]) == []

    # Now provide fake fastembed module and verify embedding execution
    monkeypatch.setattr(builtins, "__import__", real_import)
    monkeypatch.setitem(
        sys.modules, "fastembed", SimpleNamespace(TextEmbedding=_FakeTextEmbedding)
    )

    docs = provider.embed_documents(["alpha", "beta"])
    assert docs == [[1.0, 0.5, 0.25], [2.0, 0.5, 0.25]]
    query = provider.embed_query("gamma")
    assert query == [1.0, 0.5, 0.25]
    assert seen_calls == [
        ("BAAI/bge-small-en-v1.5", ["alpha", "beta"]),
        ("BAAI/bge-small-en-v1.5", ["gamma"]),
    ]


def test_openai_compatible_embedding_provider_with_mock_transport():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(
            {
                "method": request.method,
                "url": str(request.url),
                "auth": request.headers.get("authorization"),
                "body": body,
            }
        )
        if len(body["input"]) == 1:
            return httpx.Response(
                200, json={"data": [{"index": 0, "embedding": [0.7, 0.8, 0.9]}]}
            )
        # Return out-of-order indices to verify index sorting
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.4, 0.5, 0.6]},
                    {"index": 0, "embedding": [0.1, 0.2, 0.3]},
                ]
            },
        )

    provider = OpenAICompatibleEmbeddingProvider(
        base_url="https://api.example.com/v1/",
        model="text-embedding-3-small",
        dimension=3,
        api_key="sk-emb-123",
        transport=httpx.MockTransport(handler),
    )

    assert provider.dimension == 3
    assert provider.embed_documents([]) == []
    assert captured == []

    vectors = provider.embed_documents(["first", "second"])
    assert vectors == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    assert captured[0]["method"] == "POST"
    assert captured[0]["url"] == "https://api.example.com/v1/embeddings"
    assert captured[0]["auth"] == "Bearer sk-emb-123"
    assert captured[0]["body"] == {
        "model": "text-embedding-3-small",
        "input": ["first", "second"],
    }

    query_vec = provider.embed_query("query text")
    assert query_vec == [0.7, 0.8, 0.9]
    assert captured[1]["body"] == {
        "model": "text-embedding-3-small",
        "input": ["query text"],
    }


def test_http_providers_raise_on_http_error_and_handle_empty_chunks():
    def error_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, json={"error": "bad gateway"})

    emb = OpenAICompatibleEmbeddingProvider(
        base_url="https://api.example.com/v1",
        model="m",
        dimension=3,
        transport=httpx.MockTransport(error_handler),
    )
    with pytest.raises(httpx.HTTPStatusError):
        emb.embed_query("hello")

    openai_llm = OpenAICompatibleLLMProvider(
        base_url="https://llm.example.com/v1",
        model="m",
        transport=httpx.MockTransport(error_handler),
    )
    assert "no relevant" in openai_llm.generate("q", []).lower()
    with pytest.raises(httpx.HTTPStatusError):
        openai_llm.generate("q", [_sample_chunk()])

    gemini_llm = GeminiLLMProvider(
        api_key="gem-key",
        transport=httpx.MockTransport(error_handler),
    )
    assert "no relevant" in gemini_llm.generate("q", []).lower()
    with pytest.raises(httpx.HTTPStatusError):
        gemini_llm.generate("q", [_sample_chunk()])


def test_openai_compatible_llm_provider_with_mock_transport():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "method": request.method,
                "url": str(request.url),
                "auth": request.headers.get("authorization"),
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "Token signature is verified in `verify_token` [app/auth.py:L10-L22]."
                        }
                    }
                ]
            },
        )

    provider = OpenAICompatibleLLMProvider(
        base_url="https://llm.example.com/v1",
        model="gpt-4o-mini",
        api_key="sk-llm-999",
        transport=httpx.MockTransport(handler),
    )

    answer = provider.generate("How is the token verified?", [_sample_chunk()])
    assert "[app/auth.py:L10-L22]" in answer
    assert captured[0]["url"] == "https://llm.example.com/v1/chat/completions"
    assert captured[0]["auth"] == "Bearer sk-llm-999"
    messages = captured[0]["body"]["messages"]
    assert messages[0]["role"] == "system"
    assert "[file_path:Lstart-Lend]" in messages[0]["content"]
    assert "[app/auth.py:L10-L22]" in messages[1]["content"]
    assert "How is the token verified?" in messages[1]["content"]


def test_gemini_llm_provider_with_mock_transport():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "method": request.method,
                "url": str(request.url),
                "api_key": request.headers.get("x-goog-api-key"),
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": "Token validation runs in `verify_token` [app/auth.py:L10-L22]."
                                }
                            ]
                        }
                    }
                ]
            },
        )

    provider = GeminiLLMProvider(
        api_key="gem-secret",
        model="gemini-2.5-flash",
        transport=httpx.MockTransport(handler),
    )

    answer = provider.generate("How is the token verified?", [_sample_chunk()])
    assert "[app/auth.py:L10-L22]" in answer
    assert captured[0]["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    )
    assert captured[0]["api_key"] == "gem-secret"
    body = captured[0]["body"]
    assert "[file_path:Lstart-Lend]" in body["systemInstruction"]["parts"][0]["text"]
    assert "[app/auth.py:L10-L22]" in body["contents"][0]["parts"][0]["text"]
