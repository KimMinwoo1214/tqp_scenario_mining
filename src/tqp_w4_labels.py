# -*- coding: utf-8 -*-
"""W4 revision experiment: restricted-label rerun on `swings/swung/swinging left` queries.

Tests whether restricting event labels to the four closed-set types
{TURN, DECELERATE, ACCELERATE, STOP} reduces invented event types (e.g., SWING_LEFT)
below 1% on:
  - main_177 : 177 `swings/swung left` queries from the 914-query evaluation set
  - w1_96    : 96 `swinging/swings left` queries from the 288-query W1 WHILE set
  - all_273  : combined 273 queries

Interventions (Balanced and Counterbalanced):
  1. prompt_rule : P and B2 with an explicit closed-set rule appended to the system prompt.
  2. constrained : P with deterministic prefix-tree constrained decoding over the exact
                   TQP JSON schema (zero external dependencies; uses transformers LogitsProcessor).

Usage (from repo src/ or Colab):
    python tqp_w4_labels.py run
    python tqp_w4_labels.py score
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

import tqp_nl as N
import tqp_run as R
import tqp_stats as S
from tqp_teg import EVENT_TYPES, Query

ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_MAIN = next(
    (p for p in (ROOT / "results" / "main", ROOT / "results") if (p / "scored_all.csv").exists()),
    ROOT / "results" / "main",
)
MAIN_DIR = Path(os.environ.get("TQP_MAIN_DIR", _DEFAULT_MAIN))
OUT = Path(os.environ.get("TQP_W4_OUT", MAIN_DIR / "w4_labels"))
SCORED_MAIN = Path(os.environ.get("TQP_SCORED", MAIN_DIR / "scored_all.csv"))
SCORED_W1 = Path(os.environ.get("TQP_SCORED_W1", MAIN_DIR / "w1_while" / "scored_w1.csv"))
DATA_W1 = Path(os.environ.get("TQP_DATA_W1", MAIN_DIR / "w1_while" / "data_eval_w1.csv"))

EVAL_SPLITS = ("eval_tpl", "eval_free")
CONDITIONS = ("balanced", "counterbalanced")
METHODS = ("P", "B2")
SWING_RE = re.compile(r"\bswing|\bswung", re.IGNORECASE)

DATA_COLS = [
    "split", "template", "connective", "position", "order_type", "congruent",
    "sentence", "gold_tqp", "first_mentioned", "second_mentioned",
    "gold_first", "gold_relation", "gold_second", "verbs", "pair", "cluster", "sid",
]

# ---------------------------------------------------------------------------
# Restricted-label prompts (identical to main run except one explicit rule)
# ---------------------------------------------------------------------------
TQP_SYSTEM_RESTRICTED = (
    N.TQP_SYSTEM_V2
    + "\n5. ONLY use the four exact event types listed above (TURN, DECELERATE, ACCELERATE, STOP). "
      "Never invent new event type names (for example, map any turning or steering phrase to TURN); "
      "always choose the closest of the four listed types."
)

B2_SYSTEM_RESTRICTED = N.B2_SYSTEM.replace(
    '- "type" is one of TURN, DECELERATE (slows down / brakes), ACCELERATE (speeds up), STOP.',
    '- "type" MUST be one of ONLY these four exact strings: TURN, DECELERATE (slows down / brakes), '
    'ACCELERATE (speeds up), STOP. Never invent new type strings (for example, map any turning or '
    'steering phrase to TURN); always choose the closest of the four listed types.',
)
assert B2_SYSTEM_RESTRICTED != N.B2_SYSTEM, "B2_SYSTEM replacement failed"


def prompt_messages_restricted(method: str, sentence: str, condition: str) -> List[dict]:
    v = N.VARIANTS[condition]
    examples = v["examples"]
    if method == "P":
        msgs = [{"role": "system", "content": TQP_SYSTEM_RESTRICTED}]
        for s, plan in examples:
            msgs += [{"role": "user", "content": s}, {"role": "assistant", "content": json.dumps(plan)}]
    else:
        msgs = [{"role": "system", "content": B2_SYSTEM_RESTRICTED}]
        for s, plan in examples:
            msgs += [
                {"role": "user", "content": s},
                {"role": "assistant", "content": N.b2_reference_code(N.parse_tqp(plan))},
            ]
    return msgs + [{"role": "user", "content": sentence}]


# ---------------------------------------------------------------------------
# Constrained decoding for P (exact TQP JSON closed set, zero extra deps)
# ---------------------------------------------------------------------------
def all_valid_tqp_strings() -> List[str]:
    """Enumerates all 4*4*2*2 = 64 canonical valid TQP JSON strings."""
    out = []
    for e1 in EVENT_TYPES:
        for e2 in EVENT_TYPES:
            for op in ("THEN", "WHILE"):
                for args in (["e1", "e2"], ["e2", "e1"]):
                    plan = {
                        "events": {"e1": e1, "e2": e2},
                        "relation": {"op": op, "args": args},
                    }
                    out.append(json.dumps(plan))
    return out


class TQPConstrainedLogitsProcessor:
    """Restricts generation to the exact finite trie of 64 canonical TQP JSON strings + EOS."""

    def __init__(self, tok, prompt_len: int):
        self.prompt_len = prompt_len
        self.eos_id = tok.eos_token_id
        self.trie: Dict[Tuple[int, ...], Set[int]] = {}
        for s in all_valid_tqp_strings():
            ids = tok.encode(s, add_special_tokens=False) + [self.eos_id]
            for i in range(len(ids)):
                prefix = tuple(ids[:i])
                self.trie.setdefault(prefix, set()).add(ids[i])

    def __call__(self, input_ids, scores):
        import torch

        mask = torch.full_like(scores, float("-inf"))
        for row_idx in range(input_ids.shape[0]):
            gen = tuple(input_ids[row_idx, self.prompt_len:].tolist())
            allowed = self.trie.get(gen)
            if not allowed:
                allowed = {self.eos_id}
            allowed_list = list(allowed)
            mask[row_idx, allowed_list] = scores[row_idx, allowed_list]
        return mask


def generate_constrained_p(
    model, tok, device: str, message_lists: Sequence[List[dict]], *, batch_size: int = 16, max_new_tokens: int = 96
) -> Tuple[List[str], float]:
    import torch
    from transformers import LogitsProcessorList

    prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in message_lists]
    outputs: List[str] = []
    t0 = time.perf_counter()
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i : i + batch_size], return_tensors="pt", padding=True).to(device)
        prompt_len = enc["input_ids"].shape[1]
        lp = LogitsProcessorList([TQPConstrainedLogitsProcessor(tok, prompt_len)])
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                logits_processor=lp,
            )
        outputs.extend(tok.batch_decode(gen[:, prompt_len:], skip_special_tokens=True))
    return outputs, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Data loading (177 main + 96 W1 = 273 queries)
# ---------------------------------------------------------------------------
def _coerce_bools(df: pd.DataFrame) -> pd.DataFrame:
    for c in ("congruent", "interp_correct", "valid", "types_ok", "judge_correct"):
        if c in df.columns:
            df[c] = df[c].astype(str).str.lower().eq("true")
    return df


def load_w4_queries() -> pd.DataFrame:
    """Returns the 177 main-eval + 96 W1 `swings/swung/swinging left` queries."""
    scored = _coerce_bools(pd.read_csv(SCORED_MAIN, keep_default_na=False, na_values=[""]))
    main_ev = scored[(scored.method == "P") & (scored.condition == "balanced") & scored.split.isin(EVAL_SPLITS)]
    main_ev = main_ev[DATA_COLS].sort_values("sid").reset_index(drop=True)
    main_sw = main_ev[main_ev.sentence.str.contains(SWING_RE)].copy()
    main_sw["subset"] = "main_177"

    parts = [main_sw]
    if DATA_W1.exists():
        w1 = pd.read_csv(DATA_W1, keep_default_na=False)
        w1["congruent"] = w1["congruent"].astype(str).str.lower().eq("true")
        w1_sw = w1[w1.sentence.str.contains(SWING_RE)][DATA_COLS].copy()
        w1_sw["subset"] = "w1_96"
        parts.append(w1_sw)
    elif SCORED_W1.exists():
        sw1 = _coerce_bools(pd.read_csv(SCORED_W1, keep_default_na=False, na_values=[""]))
        w1_ev = sw1[(sw1.method == "P") & (sw1.condition == "balanced") & (sw1.split == "eval_w1")]
        w1_sw = w1_ev[w1_ev.sentence.str.contains(SWING_RE)][DATA_COLS].copy()
        w1_sw["subset"] = "w1_96"
        parts.append(w1_sw)

    df = pd.concat(parts, ignore_index=True)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Invented event type detection (both P and B2)
# ---------------------------------------------------------------------------
def invented_types_p(text: str) -> List[str]:
    """Returns any non-standard event type strings emitted in a P JSON plan."""
    try:
        plan = N.extract_json(text)
    except Exception:
        return []
    if not isinstance(plan, dict) or not isinstance(plan.get("events"), dict):
        return []
    bad = []
    for v in plan["events"].values():
        if isinstance(v, str) and v not in EVENT_TYPES:
            bad.append(v)
    return bad


def invented_types_b2(text: str) -> List[str]:
    """Extracts event-type string literals compared against ['type'] or .get('type') in B2 code."""
    try:
        code = N.extract_code(text)
        tree = ast.parse(code)
    except Exception:
        return []

    def is_type_expr(node: ast.AST) -> bool:
        if isinstance(node, ast.Subscript):
            sl = node.slice
            if isinstance(sl, ast.Constant) and sl.value == "type":
                return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
            if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "type":
                return True
        return False

    def extract_strings(node: ast.AST) -> List[str]:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return [node.value]
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            out = []
            for elt in node.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    out.append(elt.value)
            return out
        return []

    found: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            left_is_type = is_type_expr(node.left)
            for comp in node.comparators:
                if left_is_type:
                    found.extend(extract_strings(comp))
                elif is_type_expr(comp):
                    found.extend(extract_strings(node.left))
    return [s for s in found if s not in EVENT_TYPES]


def invented_types_for(method: str, text: str) -> List[str]:
    return invented_types_p(text) if method == "P" else invented_types_b2(text)


# ---------------------------------------------------------------------------
# Generation (resumable per variant/method/condition)
# ---------------------------------------------------------------------------
def run_generation(batch_size: int = 16, include_constrained: bool = True) -> None:
    import torch

    data = load_w4_queries()
    OUT.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUT / "data_w4_swings.csv", index=False)
    print(f"W4 queries: {len(data)} ({data.subset.value_counts().to_dict()})", flush=True)

    jobs: List[Tuple[str, str, str]] = []
    for cond in CONDITIONS:
        for method in METHODS:
            jobs.append(("prompt_rule", method, cond))
    if include_constrained:
        for cond in CONDITIONS:
            jobs.append(("constrained", "P", cond))

    model = tok = device = None
    for variant, method, cond in jobs:
        path = OUT / f"raw_{variant}_{method}_{cond}.csv"
        done = pd.read_csv(path, keep_default_na=False) if path.exists() else pd.DataFrame(columns=["sid"])
        todo = data[~data.sid.isin(done.sid)]
        if not len(todo):
            print(f"  cached: {path.name} ({len(done)})", flush=True)
            continue
        if model is None:
            torch.manual_seed(0)
            model, tok, device = N.load_model()
        print(f"  generating {variant}/{method}/{cond}: {len(todo)} on {device}", flush=True)
        max_tok = R.MAX_TOKENS[method]
        for i in range(0, len(todo), batch_size):
            chunk = todo.iloc[i : i + batch_size]
            if variant == "prompt_rule":
                msgs = [prompt_messages_restricted(method, s, cond) for s in chunk.sentence]
                outs, sec = N.generate(model, tok, device, msgs, batch_size=batch_size, max_new_tokens=max_tok)
            else:
                # Constrained decoding uses the original P prompt (tests decoding constraint alone)
                msgs = [N.prompt_messages("P", s, cond) for s in chunk.sentence]
                outs, sec = generate_constrained_p(model, tok, device, msgs, batch_size=batch_size, max_new_tokens=max_tok)
            part = pd.DataFrame(
                {"sid": chunk.sid.values, "sentence": chunk.sentence.values, "raw_output": outs, "seconds": round(sec, 1)}
            )
            part.to_csv(path, mode="a", header=not path.exists(), index=False)
            print(f"    {i + len(chunk)}/{len(todo)} ({sec:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Scoring & baseline comparison
# ---------------------------------------------------------------------------
def summarize_frame(df: pd.DataFrame) -> dict:
    n = len(df)
    inv_n = int(df.has_invented.sum())
    then_df = df[df.gold_relation == "THEN"]
    while_df = df[df.gold_relation == "WHILE"]
    acc_then = float(then_df.interp_correct.mean()) if len(then_df) else None
    acc_while = float(while_df.interp_correct.mean()) if len(while_df) else None
    acc_bal = (
        float(0.5 * (acc_then + acc_while))
        if (acc_then is not None and acc_while is not None)
        else (acc_then if acc_then is not None else acc_while)
    )
    return {
        "n": n,
        "invented_n": inv_n,
        "invented_rate": inv_n / n if n else 0.0,
        "meets_lt_1pct": bool((inv_n / n) < 0.01) if n else False,
        "valid_rate": float(df.valid.mean()) if n else 0.0,
        "acc_unweighted": float(df.interp_correct.mean()) if n else 0.0,
        "acc_THEN": acc_then,
        "acc_WHILE": acc_while,
        "acc_bal": acc_bal,
        "error_types": df.error_type.value_counts().to_dict(),
        "top_invented_labels": (
            pd.Series([lbl for lst in df.invented_labels for lbl in lst]).value_counts().head(5).to_dict()
            if inv_n
            else {}
        ),
    }


def _attach_invented(df: pd.DataFrame, method: str) -> pd.DataFrame:
    df = df.copy()
    invs = [invented_types_for(method, t) for t in df.raw_output]
    df["invented_labels"] = invs
    df["invented_str"] = [";".join(x) for x in invs]
    df["has_invented"] = [len(x) > 0 for x in invs]
    return df


def run_scoring() -> dict:
    data = load_w4_queries()
    subset_map = data.set_index("sid")["subset"].to_dict()

    # Load baseline outputs on the exact same queries
    base_parts = []
    scored_main = _coerce_bools(pd.read_csv(SCORED_MAIN, keep_default_na=False, na_values=[""]))
    base_main = scored_main[
        scored_main.sid.isin(data.sid) & scored_main.condition.isin(CONDITIONS) & scored_main.method.isin(METHODS)
    ].copy()
    base_main["subset"] = base_main.sid.map(subset_map)
    base_parts.append(base_main)

    if SCORED_W1.exists():
        scored_w1 = _coerce_bools(pd.read_csv(SCORED_W1, keep_default_na=False, na_values=[""]))
        base_w1 = scored_w1[
            scored_w1.sid.isin(data.sid) & scored_w1.condition.isin(CONDITIONS) & scored_w1.method.isin(METHODS)
        ].copy()
        base_w1["subset"] = base_w1.sid.map(subset_map)
        base_parts.append(base_w1)

    baseline = pd.concat(base_parts, ignore_index=True)

    report: Dict[str, dict] = {"counts": data.subset.value_counts().to_dict(), "baseline": {}, "w4": {}}
    all_scored_w4 = []

    # Baseline summary
    for cond in CONDITIONS:
        for method in METHODS:
            sub = baseline[(baseline.condition == cond) & (baseline.method == method)]
            sub = _attach_invented(sub, method)
            key = f"{method}/{cond}"
            report["baseline"][key] = {
                "main_177": summarize_frame(sub[sub.subset == "main_177"]),
                "w1_96": summarize_frame(sub[sub.subset == "w1_96"]) if (sub.subset == "w1_96").any() else None,
                "all_273": summarize_frame(sub),
            }

    # W4 variants
    for variant, method, cond in [
        ("prompt_rule", "P", "balanced"),
        ("prompt_rule", "B2", "balanced"),
        ("prompt_rule", "P", "counterbalanced"),
        ("prompt_rule", "B2", "counterbalanced"),
        ("constrained", "P", "balanced"),
        ("constrained", "P", "counterbalanced"),
    ]:
        path = OUT / f"raw_{variant}_{method}_{cond}.csv"
        if not path.exists():
            continue
        raw = pd.read_csv(path, keep_default_na=False).drop_duplicates("sid")
        assert set(raw.sid) >= set(data.sid), f"{path.name} incomplete: {len(raw)}/{len(data)}"
        sc = R.score_cell(data.drop(columns=["subset"]), raw, method, cond)
        sc["subset"] = sc.sid.map(subset_map)
        sc["variant"] = variant
        sc = _attach_invented(sc, method)
        all_scored_w4.append(sc)
        key = f"{variant}/{method}/{cond}"
        report["w4"][key] = {
            "main_177": summarize_frame(sc[sc.subset == "main_177"]),
            "w1_96": summarize_frame(sc[sc.subset == "w1_96"]) if (sc.subset == "w1_96").any() else None,
            "all_273": summarize_frame(sc),
        }

    if all_scored_w4:
        full_df = pd.concat(all_scored_w4, ignore_index=True)
        full_df.drop(columns=["invented_labels"]).to_csv(OUT / "scored_w4.csv", index=False)
    (OUT / "report_w4.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score", "all"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--no-constrained", action="store_true")
    args = ap.parse_args()
    if args.cmd in ("run", "all"):
        run_generation(batch_size=args.batch_size, include_constrained=not args.no_constrained)
    if args.cmd in ("score", "all"):
        rep = run_scoring()
        print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
