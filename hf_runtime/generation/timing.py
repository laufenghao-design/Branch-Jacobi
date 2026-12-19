"""Dependency-free common-N timing and explicit historical-reference conversion."""
from __future__ import annotations

import math


def _positive_token_count(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("output_tokens must be a positive integer")
    return value


def common_n_tpot(elapsed, output_tokens):
    """Divide an already measured interval by all N returned tokens."""
    count = _positive_token_count(output_tokens)
    if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)):
        raise ValueError("elapsed time must be numeric")
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("elapsed time must be finite and non-negative")
    return elapsed / count


def prepare_ar_reference(row, source_denominator=None):
    """Validate one flat/nested reference and retain its explicit source units.

    A file-wide CLI declaration may supply missing row metadata. Conflicting
    declarations are rejected rather than overriding an already normalized row.
    """
    value = row.get("value", row)
    if not isinstance(value, dict):
        raise ValueError("AR reference value must be an object")
    declarations = [container["ar_tpot_denominator"] for container in (row, value)
                    if "ar_tpot_denominator" in container]
    if source_denominator is not None:
        declarations.append(source_denominator)
    if not declarations:
        raise ValueError("AR reference needs ar_tpot_denominator=N or N-1, "
                         "or an explicit --ar-reference-denominator")
    if any(marker not in ("N", "N-1") for marker in declarations):
        raise ValueError("AR reference denominator must be exactly N or N-1")
    if any(marker != declarations[0] for marker in declarations):
        raise ValueError("Conflicting AR reference denominator declarations")
    timings = [value[key] for key in ("ar_tpot_ms", "baseline_tpot_ms") if key in value]
    if not timings or any(isinstance(x, bool) or not isinstance(x, (int, float))
                          or not math.isfinite(x) or x <= 0 for x in timings):
        raise ValueError("AR reference timing must be positive and finite")
    if any(x != timings[0] for x in timings):
        raise ValueError("Conflicting AR reference timing fields")
    result = {"ar_tpot_ms": timings[0], "ar_tpot_denominator": declarations[0]}
    for key in ("prompt_sha256", "output_sha256"):
        entries = [container[key] for container in (row, value) if key in container]
        if not entries or any(not isinstance(x, str) or not x for x in entries):
            raise ValueError(f"AR reference requires {key}")
        if any(x != entries[0] for x in entries):
            raise ValueError(f"Conflicting AR reference {key}")
        result[key] = entries[0]
    lengths = [container["output_tokens"] for container in (row, value)
               if "output_tokens" in container]
    if lengths:
        for length in lengths:
            _positive_token_count(length)
        if any(length != lengths[0] for length in lengths):
            raise ValueError("Conflicting AR reference output_tokens")
        result["output_tokens"] = lengths[0]
    return result


def common_n_ar_reference(reference, output_tokens):
    """Convert a validated reference once, using the matched response's N."""
    count = _positive_token_count(output_tokens)
    value = prepare_ar_reference(reference)
    if "output_tokens" in value and value["output_tokens"] != count:
        raise ValueError("AR reference output length differs from matched generation")
    denominator = value["ar_tpot_denominator"]
    if denominator == "N-1" and count < 2:
        raise ValueError("An N-1 reference is undefined for N=1; supply common-N timing")
    factor = (count - 1) / count if denominator == "N-1" else 1.0
    return dict(ar_tpot_ms=value["ar_tpot_ms"] * factor,
                ar_tpot_denominator="N", output_tokens=count,
                source_ar_tpot_ms=value["ar_tpot_ms"],
                source_ar_tpot_denominator=denominator,
                ar_normalization_factor=factor,
                prompt_sha256=value["prompt_sha256"], output_sha256=value["output_sha256"])
