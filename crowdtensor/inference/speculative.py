"""Exact speculative decoding math and compact O(K) target responses.

The target model owns its full vocabulary logits. Only accepted token ids and
the optional correction token cross the wire. Random rejection sampling also
requires the draft distribution (or an equivalent target-side reconstruction);
the API rejects incomplete inputs instead of silently producing a biased draw.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import random
from typing import Sequence

from ..core.contracts import CompactVerifyResponse


@dataclass(frozen=True)
class SpeculativeDecodeStats:
    wan_round_trips: int
    proposed_tokens: int
    accepted_tokens: int
    elapsed_seconds: float


def vocab_compatible(draft_vocab_size: int, target_vocab_size: int,
                     draft_tokenizer_id: str | None = None,
                     target_tokenizer_id: str | None = None) -> bool:
    if int(draft_vocab_size) != int(target_vocab_size):
        return False
    if draft_tokenizer_id and target_tokenizer_id and draft_tokenizer_id != target_tokenizer_id:
        return False
    return True


def speculative_greedy_decode(prefix_ids: Sequence[int], max_new_tokens: int, k: int,
                              draft_propose, target_verify):
    """Coordinate compact greedy rounds with caller-provided draft/target endpoints."""
    if k <= 0 or max_new_tokens <= 0:
        return tuple(), SpeculativeDecodeStats(0, 0, 0, 0.0)
    import time
    started = time.perf_counter()
    prefix = [int(value) for value in prefix_ids]
    output: list[int] = []
    rounds = proposed = accepted = 0
    while len(output) < max_new_tokens:
        draft = tuple(int(value) for value in draft_propose(tuple(prefix), min(k, max_new_tokens - len(output))))
        if not draft:
            raise ValueError("draft_produced_no_tokens")
        response = target_verify(tuple(prefix), draft)
        if not response.accepted_token_ids:
            raise ValueError("target_produced_no_tokens")
        produced = list(response.accepted_token_ids)[:max_new_tokens - len(output)]
        output.extend(produced)
        prefix.extend(produced)
        rounds += 1
        proposed += len(draft)
        accepted += response.accepted_count
    return tuple(output), SpeculativeDecodeStats(rounds, proposed, accepted,
                                                  time.perf_counter() - started)


@dataclass(frozen=True)
class SpeculativeResult:
    token_ids: tuple[int, ...]
    accepted_count: int
    bonus_token_id: int | None
    rejected_at: int | None = None

    def compact(self) -> CompactVerifyResponse:
        return CompactVerifyResponse(self.token_ids, self.accepted_count,
                                     self.bonus_token_id, self.rejected_at)


def greedy_verify(draft_token_ids: Sequence[int], target_token_ids: Sequence[int],
                  bonus_token_id: int) -> SpeculativeResult:
    """Verify draft ids against target argmax ids exactly."""
    if len(target_token_ids) != len(draft_token_ids):
        raise ValueError("target_and_draft_length_mismatch")
    accepted = 0
    for index, (draft_id, target_id) in enumerate(zip(draft_token_ids, target_token_ids)):
        if int(draft_id) != int(target_id):
            return SpeculativeResult(tuple(int(x) for x in target_token_ids[:index]) + (int(target_id),),
                                     accepted, None, index)
        accepted += 1
    return SpeculativeResult(tuple(int(x) for x in draft_token_ids) + (int(bonus_token_id),),
                             accepted, int(bonus_token_id), None)


def _sample(probabilities: Sequence[float], rng: random.Random) -> int:
    total = float(sum(max(0.0, float(value)) for value in probabilities))
    if not math.isfinite(total) or total <= 0:
        raise ValueError("invalid_probability_distribution")
    threshold = rng.random() * total
    cumulative = 0.0
    for index, value in enumerate(probabilities):
        cumulative += max(0.0, float(value))
        if cumulative >= threshold:
            return index
    return len(probabilities) - 1


def leviathan_verify(draft_token_ids: Sequence[int], draft_distributions: Sequence[Sequence[float]],
                     target_distributions: Sequence[Sequence[float]], *, seed: int = 0) -> SpeculativeResult:
    """Run exact Leviathan rejection sampling for one speculative round.

    ``target_distributions`` has K+1 rows and ``draft_distributions`` has K
    rows. The output is distributed as the target continuation, including the
    residual correction at the first rejection or the K+1 bonus draw.
    """
    k = len(draft_token_ids)
    if len(draft_distributions) != k or len(target_distributions) != k + 1:
        raise ValueError("distribution_length_mismatch")
    widths = {len(row) for row in (*draft_distributions, *target_distributions)}
    if len(widths) != 1 or not widths or next(iter(widths)) == 0:
        raise ValueError("vocabulary_width_mismatch")
    rng = random.Random(int(seed))
    accepted_ids: list[int] = []
    for index, draft_id in enumerate(draft_token_ids):
        p = [float(value) for value in target_distributions[index]]
        q = [float(value) for value in draft_distributions[index]]
        token = int(draft_id)
        if token < 0 or token >= len(p):
            raise ValueError("draft_token_out_of_range")
        q_token = max(0.0, q[token])
        # q(token)==0 is an impossible proposal under the draft distribution.
        # Reject malformed inputs instead of accepting a biased token.
        acceptance = min(1.0, max(0.0, p[token]) / q_token) if q_token else 0.0
        if rng.random() < acceptance:
            accepted_ids.append(token)
            continue
        residual = [max(0.0, p_value - q_value) for p_value, q_value in zip(p, q)]
        correction = _sample(residual, rng)
        return SpeculativeResult(tuple(accepted_ids + [correction]), len(accepted_ids), None, index)
    bonus = _sample(target_distributions[-1], rng)
    return SpeculativeResult(tuple(accepted_ids + [bonus]), len(accepted_ids), bonus, None)


def encode_compact_response(result: SpeculativeResult | CompactVerifyResponse) -> bytes:
    """Serialize only O(K) integer ids and counters for the network response."""
    compact = result.compact() if isinstance(result, SpeculativeResult) else result
    return json.dumps({"accepted_token_ids": list(compact.accepted_token_ids),
                       "accepted_count": compact.accepted_count,
                       "bonus_token_id": compact.bonus_token_id,
                       "rejected_at": compact.rejected_at}, separators=(",", ":")).encode()
