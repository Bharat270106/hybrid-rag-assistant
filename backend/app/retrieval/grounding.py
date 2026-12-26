import json
import logging
import re
from typing import Literal

import httpx
from pydantic import BaseModel

from app.providers.base import LLMProvider, RetrievedChunk
from app.providers.llm import ExtractiveGroundedLLMProvider

logger = logging.getLogger(__name__)

JudgeMode = Literal["deterministic", "llm"]

_VALID_JUDGE_MODES = frozenset({"deterministic", "llm"})
_CITATION_RE = re.compile(
    r"\[(?P<path>[^\[\]\n:]+?):L(?P<start>\d+)(?:-L(?P<end>\d+))?\]"
)
_BULLET_PREFIX_RE = re.compile(r"^(?:[-*+]|\d+[.)])\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_INLINE_BACKTICK_RE = re.compile(r"`([^`\n]+)`")
_BACKTICK_SYMBOL_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*)(?:\([^()]*\))?$")
_FILE_EXT_RE = re.compile(
    r"\.(?:py|pyi|md|txt|json|ya?ml|toml|sql|tsx?|jsx?|mjs|cjs|sh|bash|css|scss|html|xml|ini|cfg|env|lock|rs|go|java|rb|php|c|cpp|h|hpp)$",
    re.IGNORECASE,
)
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_FENCE_OPEN_RE = re.compile(r"^(`{3,}|~{3,})")
_HORIZONTAL_RULE_RE = re.compile(r"^(?:[-*_]\s*){3,}$")

_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "should",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
    }
)

_ABSTENTION_PHRASES = (
    "no relevant context chunks were retrieved",
    "context does not answer",
    "context does not contain",
    "does not provide enough information",
    "insufficient context",
    "not mentioned in the provided context",
    "cannot answer from the provided context",
    "no information in the retrieved",
)

_CITED_OVERLAP_THRESHOLD = 0.35
_UNCITED_OVERLAP_THRESHOLD = 0.50


class HallucinationCheck(BaseModel):
    """Citation verification and claim-grounding report for a generated answer."""

    judge_mode: JudgeMode
    total_claims: int
    unsupported_claims: int
    fabricated_citations: list[str]
    hallucination_rate: float


def _tokenize_meaningful(text: str, *, expand_compounds: bool = False) -> list[str]:
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        lowered = raw.lower()
        tokens.append(lowered)
        if expand_compounds:
            if "_" in raw:
                for part in raw.split("_"):
                    if part:
                        tokens.append(part.lower())
            camel_parts = _CAMEL_SPLIT_RE.split(raw)
            if len(camel_parts) > 1:
                tokens.extend(part.lower() for part in camel_parts if part)

    deduped = list(dict.fromkeys(tokens))
    filtered = [
        tok for tok in deduped if tok not in _STOPWORDS and (len(tok) > 1 or tok.isdigit())
    ]
    return filtered or deduped


def _find_matching_chunks(
    path: str,
    start_line: int,
    end_line: int,
    chunks: list[RetrievedChunk],
) -> list[RetrievedChunk]:
    if start_line <= 0 or end_line < start_line:
        return []
    return [
        chunk
        for chunk in chunks
        if chunk.file_path == path
        and start_line <= chunk.end_line
        and end_line >= chunk.start_line
    ]


def _inspect_text_citations(
    text: str, chunks: list[RetrievedChunk]
) -> tuple[list[RetrievedChunk], list[str]]:
    cited_chunks: list[RetrievedChunk] = []
    seen_chunk_ids: set[str] = set()
    fabricated: list[str] = []

    for match in _CITATION_RE.finditer(text):
        tag = match.group(0)[1:-1]
        path = match.group("path").strip()
        start_line = int(match.group("start"))
        end_str = match.group("end")
        end_line = int(end_str) if end_str is not None else start_line

        matched = _find_matching_chunks(path, start_line, end_line, chunks)
        if not matched:
            if tag not in fabricated:
                fabricated.append(tag)
            continue
        for chunk in matched:
            if chunk.chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(chunk.chunk_id)
                cited_chunks.append(chunk)

    return cited_chunks, fabricated


def _is_citation_only_fragment(text: str) -> bool:
    stripped = _CITATION_RE.sub("", text)
    return not bool(_TOKEN_RE.search(stripped))


def _is_abstention(text: str) -> bool:
    stripped = _CITATION_RE.sub("", text).strip().lower()
    return any(phrase in stripped for phrase in _ABSTENTION_PHRASES)


def _split_claims(answer: str) -> list[str]:
    claims: list[str] = []
    fence_char: str | None = None
    fence_len = 0

    for raw_line in answer.splitlines():
        line = raw_line.strip()
        if fence_char is not None:
            if len(line) >= fence_len and set(line) == {fence_char}:
                fence_char = None
                fence_len = 0
            continue

        fence_match = _FENCE_OPEN_RE.match(line)
        if fence_match:
            fence_token = fence_match.group(1)
            fence_char = fence_token[0]
            fence_len = len(fence_token)
            continue

        if not line:
            continue
        if _HORIZONTAL_RULE_RE.match(line):
            continue
        if line.startswith("#"):
            continue

        bullet_match = _BULLET_PREFIX_RE.match(line)
        if bullet_match:
            candidate = line[bullet_match.end() :].strip()
            if candidate and not _is_citation_only_fragment(candidate):
                claims.append(candidate)
            continue

        for fragment in _SENTENCE_SPLIT_RE.split(line):
            part = fragment.strip()
            if not part:
                continue
            if _is_citation_only_fragment(part):
                if claims and _CITATION_RE.search(part):
                    claims[-1] = f"{claims[-1]} {part}"
                continue
            claims.append(part)

    return [claim for claim in claims if not _is_abstention(claim)]


def _extract_backticked_symbols(claim_text: str) -> list[str]:
    symbols: list[str] = []
    for raw_span in _INLINE_BACKTICK_RE.findall(claim_text):
        span = raw_span.strip()
        if not span or _FILE_EXT_RE.search(span):
            continue
        sym_match = _BACKTICK_SYMBOL_RE.match(span)
        if sym_match:
            symbols.append(sym_match.group(1))
    return list(dict.fromkeys(symbols))


def _chunk_exact_identifiers(chunk: RetrievedChunk) -> set[str]:
    corpus_text = f"{chunk.file_path}\n{chunk.symbol_name or ''}\n{chunk.content}"
    return {ident.lower() for ident in _IDENT_RE.findall(corpus_text)}


def _symbols_present_in_chunks(
    symbols: list[str], target_chunks: list[RetrievedChunk]
) -> bool:
    if not symbols:
        return True
    identifiers: set[str] = set()
    for chunk in target_chunks:
        identifiers.update(_chunk_exact_identifiers(chunk))
    for sym in symbols:
        parts = [part.lower() for part in sym.split(".") if part]
        if not parts or not all(part in identifiers for part in parts):
            return False
    return True


def _token_matches_chunk(claim_tok: str, chunk_tokens: set[str]) -> bool:
    if claim_tok in chunk_tokens:
        return True
    if len(claim_tok) >= 4:
        stem = claim_tok[:4]
        return any(tok.startswith(stem) for tok in chunk_tokens)
    return False


def _chunk_overlap_score(
    claim_tokens: list[str], chunk: RetrievedChunk
) -> float:
    if not claim_tokens:
        return 1.0
    corpus_text = f"{chunk.file_path}\n{chunk.symbol_name or ''}\n{chunk.content}"
    chunk_tokens = set(_tokenize_meaningful(corpus_text, expand_compounds=True))
    if not chunk_tokens:
        return 0.0
    matched = sum(
        1 for tok in claim_tokens if _token_matches_chunk(tok, chunk_tokens)
    )
    return matched / len(claim_tokens)


def _evaluate_claim_deterministic(
    claim: str,
    chunks: list[RetrievedChunk],
) -> tuple[bool, bool]:
    cited_chunks, fabricated = _inspect_text_citations(claim, chunks)
    if fabricated:
        return False, True
    if not chunks:
        return False, False

    claim_text = _CITATION_RE.sub("", claim).strip()
    backticked_symbols = _extract_backticked_symbols(claim_text)
    target_chunks = cited_chunks if cited_chunks else chunks
    if not _symbols_present_in_chunks(backticked_symbols, target_chunks):
        return False, False

    claim_tokens = _tokenize_meaningful(claim_text)
    if not claim_tokens:
        return True, False

    if cited_chunks:
        best_overlap = max(
            _chunk_overlap_score(claim_tokens, chunk) for chunk in cited_chunks
        )
        return best_overlap >= _CITED_OVERLAP_THRESHOLD, False

    best_overlap = max(_chunk_overlap_score(claim_tokens, chunk) for chunk in chunks)
    return best_overlap >= _UNCITED_OVERLAP_THRESHOLD, False


def _parse_llm_judge_verdicts(raw_response: str, expected_count: int) -> list[bool] | None:
    cleaned = raw_response.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    verdict_items: list[str] | None = None
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and isinstance(parsed.get("verdicts"), list):
            verdict_items = [str(item).strip().upper() for item in parsed["verdicts"]]
        elif isinstance(parsed, list):
            verdict_items = [str(item).strip().upper() for item in parsed]
    except json.JSONDecodeError:
        verdict_items = None

    if verdict_items is None or len(verdict_items) != expected_count:
        return None

    results: list[bool] = []
    for item in verdict_items:
        if item == "SUPPORTED":
            results.append(True)
        elif item == "UNSUPPORTED":
            results.append(False)
        else:
            return None
    return results


def _evaluate_claims_with_llm(
    claims: list[str],
    chunks: list[RetrievedChunk],
    llm_provider: LLMProvider,
) -> list[bool] | None:
    numbered_claims = "\n".join(f"{idx}: {claim}" for idx, claim in enumerate(claims))
    judge_query = (
        "Evaluate each numbered claim strictly against the provided context chunks.\n"
        'Return ONLY valid JSON of the form {"verdicts": ["SUPPORTED" or "UNSUPPORTED", ...]} '
        f"with exactly {len(claims)} entries in order.\n\n"
        f"Claims:\n{numbered_claims}"
    )
    try:
        response = llm_provider.generate(judge_query, chunks)
    except (httpx.HTTPError, RuntimeError, TypeError, ValueError, OSError) as exc:
        logger.warning(
            "LLM grounding judge failed (%s); falling back to deterministic", exc
        )
        return None

    verdicts = _parse_llm_judge_verdicts(response, len(claims))
    if verdicts is None:
        logger.warning("LLM grounding judge returned unparseable verdicts; falling back to deterministic")
    return verdicts


def _can_use_llm_judge(llm_provider: LLMProvider | None) -> bool:
    if llm_provider is None:
        return False
    if isinstance(llm_provider, ExtractiveGroundedLLMProvider):
        return False
    return llm_provider.name != "extractive"


def verify_grounding(
    answer: str,
    chunks: list[RetrievedChunk],
    judge_mode: JudgeMode = "deterministic",
    llm_provider: LLMProvider | None = None,
) -> HallucinationCheck:
    """Verify citation validity and claim grounding for an answer against retrieved chunks."""
    if judge_mode not in _VALID_JUDGE_MODES:
        raise ValueError(
            f"Unsupported judge_mode {judge_mode!r}; expected one of {sorted(_VALID_JUDGE_MODES)}"
        )

    _, fabricated_citations = _inspect_text_citations(answer, chunks)
    claims = _split_claims(answer)

    effective_mode: JudgeMode = "deterministic"
    claim_results: list[bool] = []
    claim_has_fabricated: list[bool] = []

    for claim in claims:
        supported, has_fabricated = _evaluate_claim_deterministic(claim, chunks)
        claim_results.append(supported)
        claim_has_fabricated.append(has_fabricated)

    if judge_mode == "llm" and _can_use_llm_judge(llm_provider):
        assert llm_provider is not None
        if claims:
            llm_verdicts = _evaluate_claims_with_llm(claims, chunks, llm_provider)
            if llm_verdicts is not None:
                effective_mode = "llm"
                claim_results = [
                    verdict and not has_fab
                    for verdict, has_fab in zip(
                        llm_verdicts, claim_has_fabricated, strict=True
                    )
                ]
        else:
            effective_mode = "llm"

    total_claims = len(claims)
    unsupported_claims = sum(1 for supported in claim_results if not supported)

    if fabricated_citations:
        if total_claims == 0:
            total_claims = len(fabricated_citations)
            unsupported_claims = len(fabricated_citations)
        elif unsupported_claims == 0:
            unsupported_claims = 1

    hallucination_rate = (
        round(unsupported_claims / total_claims, 4) if total_claims > 0 else 0.0
    )

    return HallucinationCheck(
        judge_mode=effective_mode,
        total_claims=total_claims,
        unsupported_claims=unsupported_claims,
        fabricated_citations=fabricated_citations,
        hallucination_rate=hallucination_rate,
    )
