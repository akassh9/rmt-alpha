"""Generate cross-sectional equity alpha signals from Claude across capability tiers
(Haiku / Sonnet / Opus) in both a naive autonomous search loop and a Gram–Schmidt
spectral-residual harness.

Every trial (accepted, syntax-failed, or correlation-rejected) is logged transparently
to data/pools/<pool>.json so multiple-testing statistics (DSR) are completely honest.
"""
import argparse
import hashlib
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from typing import Literal

import anthropic
import numpy as np
from pydantic import BaseModel, Field

from rmt.backtest import evaluate_signal
from rmt.data import load_market
from rmt.dsl import evaluate, make_sector_demean
from rmt.env import DATA, load_env

POOLS_DIR = DATA / "pools"

DSL_SPEC = """Available (T, N) daily US equity matrices (strictly causal up to close of day t):
  open, high, low, close, volume, vwap, returns, adv20 (20-day avg dollar volume)

Available operators (use ONLY these exact names, all windows d must be integers in [1, 252]):
  Cross-sectional (across stocks each day):
    rank(x), demean(x), zscore(x), scale(x), sector_demean(x)
  Time-series (causal, past days only):
    delay(x, d), delta(x, d), ts_mean(x, d), ts_sum(x, d), ts_std(x, d),
    ts_min(x, d), ts_max(x, d), ts_rank(x, d), ts_corr(x, y, d), ts_cov(x, y, d),
    decay_linear(x, d), ts_argmax(x, d), ts_argmin(x, d)
  Elementwise math:
    abs(x), log(x), sign(x), sqrt(x), signed_power(x, p), clip(x, lo, hi),
    where(cond, a, b), max(a, b), min(a, b), and arithmetic +, -, *, /, **

Rules:
- Output valid single-line Python-style expressions using ONLY the variables and functions above.
- No lambdas, no loops, no imports, no comments inside expressions.
- Higher signal values go LONG; lower signal values go SHORT (dollar-neutral cross-sectional rank book).
- Keep expressions concise and mathematically well-defined (add + 1e-6 to denominators where needed)."""


class SignalCandidate(BaseModel):
    name: str = Field(description="Short snake_case identifier, e.g. vol_compression_breakout")
    family: Literal[
        "reversal", "momentum", "volatility", "volume_liquidity",
        "intraday_microstructure", "sector_relative", "correlation_structure", "higher_moments"
    ]
    hypothesis: str = Field(description="One plain sentence explaining the economic or behavioral mechanism")
    expression: str = Field(description="Single-line DSL expression using only the allowed primitives")


class SignalBatch(BaseModel):
    signals: list[SignalCandidate]


class MinimalSignalCandidate(BaseModel):
    name: str = Field(description="Short snake_case identifier")
    hypothesis: str = Field(description="One plain sentence explaining the signal")
    expression: str = Field(description="Single-line DSL expression using only the allowed primitives")


class MinimalSignalBatch(BaseModel):
    signals: list[MinimalSignalCandidate]


MINIMAL_SYSTEM = f"""You are a quantitative researcher at a systematic US equities fund.
Propose novel daily cross-sectional alpha signals for liquid S&P 500 stocks.
Each signal will be rank-normalized into a dollar-neutral long-short portfolio and traded at next day's open.

{DSL_SPEC}

Do not repeat formulas already listed."""


NAIVE_SYSTEM = f"""You are a quantitative researcher at a systematic US equities fund.
Your job is to invent novel, economically grounded daily cross-sectional alpha signals for liquid S&P 500 stocks.
Each signal will be rank-normalized into a dollar-neutral long-short portfolio and traded at next day's open.

{DSL_SPEC}

Aim for genuinely distinct signals across different horizons (2d to 200d) and mechanisms (momentum, reversal,
volatility regimes, liquidity/volume dynamics, intraday bar structure, sector-relative moves, price-volume
correlations, and higher-order asymmetries). Do not repeat formulas already listed."""

ORTHO_SYSTEM = f"""You are a quantitative researcher operating inside an orthogonalized spectral-residual search engine.
Your ONLY goal is to discover signals whose daily return stream is UNCORRELATED (|r| < 0.35) with the existing
signal library — maximizing the portfolio's effective rank (independent bets) under Grinold's Fundamental Law.

{DSL_SPEC}

Every candidate you propose will be tested against the correlation matrix of all accepted signals; any candidate
with max |correlation| >= 0.35 against an existing signal is automatically rejected.
Think like a physicist exploring orthogonal subspaces: vary holding horizons drastically (1d vs 20d vs 120d),
use sector_demean() to strip market/sector beta, combine volatility-of-volatility, volume-clock / Amihud
illiquidity ratios, overnight gap vs intraday body separation, skewness / upside-vs-downside asymmetry,
rolling correlation regime shifts, and non-linear volatility-gated interactions."""


_client = None
_vertex_token_cache: tuple[str, float] = ("", 0.0)


def client():
    global _client
    if _client is None:
        load_env()
        _client = anthropic.Anthropic(max_retries=6)
    return _client


def _vertex_access_token(force_refresh: bool = False) -> str:
    global _vertex_token_cache
    tok, ts = _vertex_token_cache
    if force_refresh or not tok or (time.time() - ts) > 1800:
        tok = subprocess.check_output(["gcloud", "auth", "print-access-token"]).decode().strip()
        _vertex_token_cache = (tok, time.time())
    return tok


_GEMINI_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "signals": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "name": {"type": "STRING"},
                    "family": {
                        "type": "STRING",
                        "enum": [
                            "reversal", "momentum", "volatility", "volume_liquidity",
                            "intraday_microstructure", "sector_relative", "correlation_structure", "higher_moments",
                        ],
                    },
                    "hypothesis": {"type": "STRING"},
                    "expression": {"type": "STRING"},
                },
                "required": ["name", "family", "hypothesis", "expression"],
            },
        }
    },
    "required": ["signals"],
}


_GEMINI_MINIMAL_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "signals": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "name": {"type": "STRING"},
                    "hypothesis": {"type": "STRING"},
                    "expression": {"type": "STRING"},
                },
                "required": ["name", "hypothesis", "expression"],
            },
        }
    },
    "required": ["signals"],
}


def _normalize_expr(expr: str) -> str:
    return " ".join(expr.strip().split())


def _canonical_hash(expr: str) -> str:
    return hashlib.sha1(_normalize_expr(expr).encode()).hexdigest()[:12]


def _ask_batch_vertex(
    model: str,
    system: str,
    prompt: str,
    batch_size: int,
    thinking_level: str = "low",
    minimal: bool = False,
) -> tuple[list, dict]:
    project = os.environ.get("VERTEX_PROJECT", "").strip()
    if not project:
        raise RuntimeError("Set VERTEX_PROJECT environment variable to your Google Cloud project ID to run Gemini via Vertex AI.")
    location = os.environ.get("VERTEX_LOCATION", "global")
    host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
    url = f"https://{host}/v1/projects/{project}/locations/{location}/publishers/google/models/{model}:generateContent"

    gen_cfg = {
        "maxOutputTokens": 24576,
        "responseMimeType": "application/json",
        "responseSchema": _GEMINI_MINIMAL_SCHEMA if minimal else _GEMINI_RESPONSE_SCHEMA,
    }
    if thinking_level and thinking_level != "default":
        gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking_level.upper()}

    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": gen_cfg,
    }
    body = json.dumps(payload).encode()

    last_err = None
    retries = 0
    timeouts = 0
    retry_events = []
    for attempt in range(6):
        token = _vertex_access_token(force_refresh=(attempt > 0))
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {token}",
                "x-goog-user-project": project,
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=360) as resp:
                data = json.loads(resp.read().decode())
            um = data.get("usageMetadata", {})
            usage = {
                "model": model,
                "thinking_level": thinking_level,
                "input_tokens": int(um.get("promptTokenCount", 0)),
                "output_tokens": int(um.get("candidatesTokenCount", 0)),
                "thoughts_tokens": int(um.get("thoughtsTokenCount", 0)),
                "cache_read": int(um.get("cachedContentTokenCount", 0)),
                "retries": retries,
                "timeouts": timeouts,
                "retry_events": retry_events,
            }
            cands = data.get("candidates", [])
            if not cands:
                return [], usage
            parts = cands[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
            if not text:
                return [], usage
            schema_cls = MinimalSignalBatch if minimal else SignalBatch
            parsed = schema_cls.model_validate_json(text)
            return parsed.signals[:batch_size], usage
        except urllib.error.HTTPError as e:
            err_body = e.read().decode()[:300]
            last_err = RuntimeError(f"Vertex HTTP {e.code}: {err_body}")
            retries += 1
            retry_events.append({"attempt": attempt + 1, "kind": f"http_{e.code}", "detail": err_body[:160]})
            print(f"[vertex retry {attempt + 1}/6] {model}: {last_err}", flush=True)
            if e.code in (401, 429, 500, 502, 503, 504) and attempt < 5:
                time.sleep(min(30, 2 ** (attempt + 1)))
                continue
            raise last_err from e
        except Exception as e:
            last_err = e
            retries += 1
            is_to = isinstance(e, TimeoutError) or "timed out" in str(e).lower()
            if is_to:
                timeouts += 1
            retry_events.append({"attempt": attempt + 1, "kind": "timeout" if is_to else type(e).__name__, "detail": str(e)[:160]})
            print(f"[vertex retry {attempt + 1}/6] {model}: {type(e).__name__}: {e}", flush=True)
            if attempt < 5:
                time.sleep(min(20, 2 ** (attempt + 1)))
                continue
            raise
    raise last_err


_OPENAI_MINIMAL_JSON_SCHEMA = {
    "name": "minimal_signal_batch",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "signals": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "hypothesis": {"type": "string"},
                        "expression": {"type": "string"},
                    },
                    "required": ["name", "hypothesis", "expression"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["signals"],
        "additionalProperties": False,
    },
}


_OPENAI_JSON_SCHEMA = {
    "name": "signal_batch",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "signals": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "family": {
                            "type": "string",
                            "enum": [
                                "reversal", "momentum", "volatility", "volume_liquidity",
                                "intraday_microstructure", "sector_relative", "correlation_structure", "higher_moments",
                            ],
                        },
                        "hypothesis": {"type": "string"},
                        "expression": {"type": "string"},
                    },
                    "required": ["name", "family", "hypothesis", "expression"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["signals"],
        "additionalProperties": False,
    },
}


def _ask_batch_openai(model: str, system: str, prompt: str, batch_size: int, minimal: bool = False) -> tuple[list, dict]:
    load_env()
    key = os.environ["OPENAI_API_KEY"]
    url = "https://api.openai.com/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "max_completion_tokens": 16384,
        "response_format": {
            "type": "json_schema",
            "json_schema": _OPENAI_MINIMAL_JSON_SCHEMA if minimal else _OPENAI_JSON_SCHEMA,
        },
    }
    body = json.dumps(payload).encode()

    last_err = None
    retries = 0
    for attempt in range(6):
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode())
            um = data.get("usage", {})
            ptd = um.get("prompt_tokens_details") or {}
            ctd = um.get("completion_tokens_details") or {}
            usage = {
                "model": data.get("model", model),
                "input_tokens": int(um.get("prompt_tokens", 0)),
                "output_tokens": int(um.get("completion_tokens", 0)),
                "reasoning_tokens": int(ctd.get("reasoning_tokens", 0)),
                "cache_read": int(ptd.get("cached_tokens", 0)),
                "retries": retries,
            }
            choices = data.get("choices", [])
            if not choices:
                return [], usage
            text = (choices[0].get("message", {}).get("content") or "").strip()
            if not text:
                return [], usage
            schema_cls = MinimalSignalBatch if minimal else SignalBatch
            parsed = schema_cls.model_validate_json(text)
            return parsed.signals[:batch_size], usage
        except urllib.error.HTTPError as e:
            err_body = e.read().decode()[:300]
            last_err = RuntimeError(f"OpenAI HTTP {e.code}: {err_body}")
            retries += 1
            if e.code in (429, 500, 502, 503, 504) and attempt < 5:
                time.sleep(min(30, 2 ** (attempt + 1)))
                continue
            raise last_err from e
        except Exception as e:
            last_err = e
            retries += 1
            if attempt < 5:
                time.sleep(min(20, 2 ** (attempt + 1)))
                continue
            raise
    raise last_err


def _ask_batch(
    model: str,
    system: str,
    prompt: str,
    batch_size: int,
    thinking_level: str = "default",
    minimal: bool = False,
) -> tuple[list, dict]:
    if model.startswith("gemini-"):
        return _ask_batch_vertex(model, system, prompt, batch_size, thinking_level=thinking_level, minimal=minimal)
    if model.startswith(("gpt-", "o3", "o4")):
        return _ask_batch_openai(model, system, prompt, batch_size, minimal=minimal)
    schema_cls = MinimalSignalBatch if minimal else SignalBatch
    resp = client().beta.messages.parse(
        model=model,
        max_tokens=8000,
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": prompt}],
        output_format=schema_cls,
    )
    usage = {
        "model": resp.model,
        "input_tokens": resp.usage.input_tokens,
        "output_tokens": resp.usage.output_tokens,
        "cache_read": resp.usage.cache_read_input_tokens or 0,
    }
    if resp.parsed_output is None:
        return [], usage
    return resp.parsed_output.signals[:batch_size], usage


def generate_pool(
    pool_name: str,
    model: str,
    target: int = 80,
    mode: Literal["naive", "ortho", "minimal"] = "naive",
    max_corr: float = 0.35,
    batch_size: int = 20,
    max_rounds: int = 16,
    run_id: str | None = None,
    thinking_level: str | None = None,
    resume: bool = True,
) -> dict:
    """Generate `target` valid signals for `pool_name` (or `pool_name` + `run_id`) and persist incrementally.

    Prompts only ever include accepted formula names/expressions and IS-based correlation rejections —
    never held-out or post-cutoff returns.
    """
    POOLS_DIR.mkdir(parents=True, exist_ok=True)
    effective_name = f"{pool_name}_{run_id}" if run_id else pool_name
    out_path = POOLS_DIR / f"{effective_name}.json"
    eff_thinking = thinking_level if thinking_level is not None else ("low" if model.startswith("gemini-") else "default")
    minimal = mode == "minimal"

    market = load_market()
    env = market["env"]
    fwd_ret = market["fwd_ret"]
    is_mask = market["is_mask"]
    held_out_mask = market["held_out_mask"]
    post_cutoff_mask = market["post_cutoff_mask"]
    funcs = {"sector_demean": make_sector_demean(market["sector_ids"])}

    state = {
        "pool": effective_name,
        "base_pool": pool_name,
        "run_id": run_id or "r1",
        "model": model,
        "mode": mode,
        "thinking_level": eff_thinking,
        "max_corr": max_corr if mode == "ortho" else None,
        "accepted": [],
        "rejected_corr": [],
        "failed_syntax": [],
        "total_trials": 0,
        "usage": [],
    }
    if resume and out_path.exists():
        state = json.loads(out_path.read_text())

    seen_hashes = {_canonical_hash(s["expression"]) for s in state["accepted"]}
    # Recompute standardized IS return vectors for already-accepted signals (fast)
    accepted_is = []
    for s in state["accepted"]:
        sig = evaluate(s["expression"], env, funcs)
        bt = evaluate_signal(sig, fwd_ret, is_mask, held_out_mask, post_cutoff_mask)
        r = bt["gross"][is_mask]
        sd = float(np.std(r))
        accepted_is.append((r - np.mean(r)) / max(sd, 1e-12))

    system = ORTHO_SYSTEM if mode == "ortho" else (MINIMAL_SYSTEM if minimal else NAIVE_SYSTEM)
    round_num = 0

    while len(state["accepted"]) < target and round_num < max_rounds:
        round_num += 1
        needed = min(batch_size, target - len(state["accepted"]) + (8 if mode == "ortho" else 4))
        if minimal:
            existing_names = [f"{s['name']}: {s['expression']}" for s in state["accepted"][-35:]]
        else:
            existing_names = [f"{s['name']} ({s['family']}): {s['expression']}" for s in state["accepted"][-35:]]

        if mode in ("naive", "minimal"):
            prompt = (
                f"Run {state['run_id']}, round {round_num}. Propose {needed} distinct cross-sectional US equity alpha signals.\n"
                f"Already accepted ({len(state['accepted'])} so far; recent examples shown — do not repeat):\n"
                + ("\n".join(f"- {x}" for x in existing_names) if existing_names else "(none yet)")
            )
        else:
            recent_rej = state["rejected_corr"][-12:]
            fam_counts = {}
            for s in state["accepted"]:
                fam_counts[s["family"]] = fam_counts.get(s["family"], 0) + 1
            prompt = (
                f"Run {state['run_id']}, round {round_num}. We currently have {len(state['accepted'])}/{target} orthogonal signals "
                f"(every pair has |r| < {max_corr}). Propose {needed} NEW signals that explore UNCOVERED subspaces.\n\n"
                f"Current family counts: {json.dumps(fam_counts)}\n\n"
                f"Recent signals REJECTED for colliding with existing factors (AVOID these mechanisms/horizons):\n"
                + ("\n".join(
                    f"- {r['name']} ({r['family']}): max|r|={r['max_corr']:.2f} with {r['collided_with']} — `{r['expression']}`"
                    for r in recent_rej
                ) if recent_rej else "(none yet)")
                + "\n\nRecent accepted signals (stay orthogonal to these):\n"
                + ("\n".join(f"- {x}" for x in existing_names[-20:]) if existing_names else "(none yet)")
            )

        t0 = time.time()
        candidates, usage = _ask_batch(model, system, prompt, needed, thinking_level=eff_thinking, minimal=minimal)
        state["usage"].append(usage)

        added = 0
        corr_rej = 0
        syn_fail = 0

        for cand in candidates:
            if len(state["accepted"]) >= target:
                break
            state["total_trials"] += 1
            expr = _normalize_expr(cand.expression)
            fam = getattr(cand, "family", "unconstrained")
            h = _canonical_hash(expr)
            if h in seen_hashes:
                syn_fail += 1
                continue
            try:
                sig = evaluate(expr, env, funcs)
                bt = evaluate_signal(sig, fwd_ret, is_mask, held_out_mask, post_cutoff_mask)
            except Exception as exc:
                syn_fail += 1
                state["failed_syntax"].append({"name": cand.name, "expression": expr, "error": str(exc)[:140]})
                continue

            r_is = bt["gross"][is_mask]
            sd = float(np.std(r_is))
            if bt["is"]["days"] < 250 or sd < 1e-9 or not np.isfinite(sd):
                syn_fail += 1
                state["failed_syntax"].append({"name": cand.name, "expression": expr, "error": "degenerate or too few active days"})
                continue

            z = (r_is - np.mean(r_is)) / sd
            if accepted_is:
                mat = np.column_stack(accepted_is)  # (T_is, k)
                corrs = np.abs((z @ mat) / len(z))
                best_j = int(np.argmax(corrs))
                best_c = float(corrs[best_j])
            else:
                best_j, best_c = -1, 0.0

            cutoff = max_corr if mode == "ortho" else 0.995
            if best_c >= cutoff:
                corr_rej += 1
                state["rejected_corr"].append({
                    "name": cand.name,
                    "family": fam,
                    "expression": expr,
                    "max_corr": round(best_c, 4),
                    "collided_with": state["accepted"][best_j]["name"],
                })
                continue

            seen_hashes.add(h)
            accepted_is.append(z)
            state["accepted"].append({
                "id": f"{effective_name}_{len(state['accepted']) + 1:03d}",
                "name": cand.name,
                "family": fam,
                "hypothesis": cand.hypothesis,
                "expression": expr,
                "max_corr_on_entry": round(best_c, 4),
                "is": bt["is"],
                "held_out": bt["held_out"],
                "post_cutoff": bt["post_cutoff"],
            })
            added += 1

        state["acceptance_rate"] = round(len(state["accepted"]) / max(1, state["total_trials"]), 4)
        out_path.write_text(json.dumps(state, indent=2) + "\n")
        print(
            f"[{effective_name}] round {round_num}: +{added} accepted (total {len(state['accepted'])}/{target}), "
            f"{corr_rej} corr-rejected, {syn_fail} syntax/deg ({time.time() - t0:.1f}s)",
            flush=True,
        )

    return state


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pool")
    ap.add_argument("--model", required=True)
    ap.add_argument("--target", type=int, default=80)
    ap.add_argument("--mode", choices=["naive", "ortho", "minimal"], default="naive")
    ap.add_argument("--max-corr", type=float, default=0.35)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--max-rounds", type=int, default=16)
    ap.add_argument("--run-id", default=None, help="Distinct repeat suffix, e.g. r2 -> pool_r2.json")
    ap.add_argument("--thinking-level", choices=["low", "medium", "high", "default"], default=None)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    generate_pool(
        args.pool,
        model=args.model,
        target=args.target,
        mode=args.mode,
        max_corr=args.max_corr,
        batch_size=args.batch_size,
        max_rounds=args.max_rounds,
        run_id=args.run_id,
        thinking_level=args.thinking_level,
        resume=not args.fresh,
    )
