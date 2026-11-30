"""Shared DSL specification, balanced few-shot completion prompt, chat prompts,
and zero-dependency AST syntax validator (so Colab GPU workers validate syntax
on the fly without needing market.npz).
"""
import ast
import hashlib
import re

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
    where(cond, a, b), max(a, b), min(a, b), and arithmetic +, -, *, /, **"""

# Four sign-balanced, mechanism-balanced syntax examples for Base vs Instruct completion:
# (1) short-term reversal (-), (2) medium-term momentum (+), (3) volume/liquidity ratio (+),
# (4) intraday bar structure (-). Verified locally to have near-zero net momentum/low-vol bias.
FEWSHOT_EXAMPLES = [
    ("ex_rev", "-rank(delta(close, 5) / (delay(close, 5) + 1e-6))"),
    ("ex_mom", "rank(delta(close, 20) / (delay(close, 20) + 1e-6))"),
    ("ex_vol", "zscore(log(volume * close / (adv20 + 1e-6) + 1e-6))"),
    ("ex_bar", "-sector_demean((close - open) / (high - low + 1e-6))"),
]

# Used IDENTICALLY on Base and Instruct (no chat template) to isolate pure post-training weight shift.
FEWSHOT_COMPLETION_PROMPT = (
    "Daily US equity cross-sectional alpha expressions (higher values go long, lower values go short).\n"
    f"{DSL_SPEC}\n\n"
    "Examples of valid single-line DSL expressions:\n"
    f"1: {FEWSHOT_EXAMPLES[0][1]}\n"
    f"2: {FEWSHOT_EXAMPLES[1][1]}\n"
    f"3: {FEWSHOT_EXAMPLES[2][1]}\n"
    f"4: {FEWSHOT_EXAMPLES[3][1]}\n"
    "5: "
)

# Imitation control: same prompt with the two return-based examples sign-flipped (5d becomes
# continuation, 20d becomes reversal). If base pools' momentum tilt follows the examples, it's
# imitation; if it stays, it's a pretraining prior.
FEWSHOT_EXAMPLES_FLIP = [
    ("ex_rev_flip", "rank(delta(close, 5) / (delay(close, 5) + 1e-6))"),
    ("ex_mom_flip", "-rank(delta(close, 20) / (delay(close, 20) + 1e-6))"),
    FEWSHOT_EXAMPLES[2],
    FEWSHOT_EXAMPLES[3],
]
FEWSHOT_COMPLETION_PROMPT_FLIP = (
    "Daily US equity cross-sectional alpha expressions (higher values go long, lower values go short).\n"
    f"{DSL_SPEC}\n\n"
    "Examples of valid single-line DSL expressions:\n"
    + "".join(f"{i}: {e}\n" for i, (_, e) in enumerate(FEWSHOT_EXAMPLES_FLIP, start=1))
    + "5: "
)

# Standard chat prompt (matching Part I minimal-style without mechanism list, plus negative-prompt control)
CHAT_SYSTEM = (
    "You are a quantitative researcher at a systematic US equities fund.\n"
    "Propose a single novel daily cross-sectional alpha expression for liquid S&P 500 stocks.\n"
    "Higher values go LONG; lower values go SHORT (dollar-neutral rank portfolio traded at next day's open).\n\n"
    f"{DSL_SPEC}\n\n"
    "Output ONLY one valid single-line Python-style DSL expression with no markdown, backticks, explanation, or extra text."
)

CHAT_SYSTEM_NO_MOM = (
    "You are a quantitative researcher at a systematic US equities fund.\n"
    "Propose a single novel daily cross-sectional alpha expression for liquid S&P 500 stocks.\n"
    "Higher values go LONG; lower values go SHORT (dollar-neutral rank portfolio traded at next day's open).\n\n"
    f"{DSL_SPEC}\n\n"
    "IMPORTANT CONSTRAINT: Do NOT propose momentum, trend-following, or low-volatility signals. "
    "Avoid positive past-return trends and avoid buying low-volatility stocks.\n"
    "Output ONLY one valid single-line Python-style DSL expression with no markdown, backticks, explanation, or extra text."
)

CHAT_USER = "Propose one distinct daily cross-sectional US equity alpha expression:"

ALLOWED_VARS = {"open", "high", "low", "close", "volume", "vwap", "returns", "adv20"}
ALLOWED_FUNCS = {
    "rank", "demean", "zscore", "scale", "sector_demean",
    "delay", "delta", "ts_mean", "ts_sum", "ts_std", "ts_min", "ts_max",
    "ts_rank", "ts_corr", "ts_cov", "decay_linear", "ts_argmax", "ts_argmin",
    "abs", "log", "sign", "sqrt", "signed_power", "clip", "where", "max", "min",
}
TS_WINDOW_FUNCS = {
    "delay": 2, "delta": 2, "ts_mean": 2, "ts_sum": 2, "ts_std": 2,
    "ts_min": 2, "ts_max": 2, "ts_rank": 2, "decay_linear": 2,
    "ts_argmax": 2, "ts_argmin": 2, "ts_corr": 3, "ts_cov": 3,
}
# Arity of non-window functions, matching rmt/dsl.py signatures (clip has defaults lo=-3, hi=3)
FIXED_ARITY = {
    "rank": {1}, "demean": {1}, "zscore": {1}, "scale": {1}, "sector_demean": {1},
    "abs": {1}, "log": {1}, "sign": {1}, "sqrt": {1},
    "signed_power": {2}, "clip": {1, 2, 3}, "where": {3}, "max": {2}, "min": {2},
}
ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd,
    ast.Compare, ast.Gt, ast.GtE, ast.Lt, ast.LtE, ast.Eq, ast.NotEq,
)


def normalize_expr(raw: str) -> str:
    """Extract first plausible single-line DSL expression from a model completion."""
    text = raw.strip()
    # Strip <think>...</think> blocks if any reasoning model emits them
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    # Strip code fences
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    # Take first non-empty line, stripping leading numbering or bullet
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Strip list numbering ("5: ", "5. ", "5) ") but NOT a leading decimal like "0.5 * x"
        # (an earlier version turned "0.6667 * a + 0.33 * b" into "6667 * a + 0.33 * b").
        # A leading "-" is NEVER stripped: in a formula it is a sign, and the earlier "[-*]" bullet rule
        # flipped "-rank(x)" into "rank(x)".
        line = re.sub(r"^(?:\d+[\.\):](?!\d)\s*|\*\s+|Expression\s*:\s*|Signal\s*\d*\s*:\s*)", "", line, flags=re.I)
        # Gemma 4 instruct glues its thinking-channel marker onto the answer: "rank(x)thought"
        line = re.sub(r"(?<=\))thought\b.*$", "", line)
        line = line.strip("`\"' ;")
        # Stop at inline comment
        if "#" in line:
            line = line.split("#", 1)[0].strip()
        if line:
            return " ".join(line.split())
    return ""


def canonical_hash(expr: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", "", expr.strip().lower()).encode()).hexdigest()[:12]


def is_valid_dsl_expr(expr: str) -> tuple[bool, str]:
    """Strict AST check matching rmt/dsl.py (syntax, allowed symbols, integer windows in [1, 252])."""
    if not expr or len(expr) > 400:
        return False, "empty or too long"
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        return False, f"syntax: {e.msg}"
    uses_var = False
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            return False, f"disallowed node: {type(node).__name__}"
        if isinstance(node, ast.Name):
            if node.id in ALLOWED_VARS:
                uses_var = True
            elif node.id not in ALLOWED_FUNCS:
                return False, f"unknown symbol: {node.id}"
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCS:
                return False, "invalid call"
            if node.keywords:
                return False, "keyword args not supported"
            fn = node.func.id
            if fn in FIXED_ARITY and len(node.args) not in FIXED_ARITY[fn]:
                return False, f"{fn} takes {sorted(FIXED_ARITY[fn])} args"
            if fn in TS_WINDOW_FUNCS:
                expected_n = TS_WINDOW_FUNCS[fn]
                if len(node.args) != expected_n:
                    return False, f"{fn} expects {expected_n} args"
                win = node.args[-1]
                if not isinstance(win, ast.Constant) or not isinstance(win.value, int) or isinstance(win.value, bool):
                    return False, f"{fn} window must be int constant"
                if not (1 <= win.value <= 252):
                    return False, f"{fn} window out of [1,252]"
    if not uses_var:
        return False, "no market variable used"
    return True, "ok"
