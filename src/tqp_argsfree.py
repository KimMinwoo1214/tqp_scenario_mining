# -*- coding: utf-8 -*-
"""Revision experiment (exploratory, added after the main run).

1. reanalyze : how P (original TQP) fills `args` in the stored main-run outputs (no new generation).
2. P_AF      : an args-free TQP. The slots are named "first"/"second" and must be filled in temporal
               order, so the plan states order once. Same model, same examples (converted), same queries.
3. check     : CPU reproduction check of the original P prompt on a subset (the main run used a T4, fp16).

Usage (from this folder):
    python tqp_argsfree.py reanalyze
    python tqp_argsfree.py check  --n 96
    python tqp_argsfree.py run    [--method P_AF|P] [--conditions balanced counterbalanced]
    python tqp_argsfree.py score
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

import tqp_nl as N
import tqp_stats as S
from tqp_teg import EVENT_TYPES, RELATIONS, Query

ROOT = Path(__file__).resolve().parent.parent
# Repository layout: results/main/scored_all.csv; writing folder: results/scored_all.csv.
# Overridable for Colab, where scored_all.csv sits in the main-run output folder on Drive.
_DEFAULT_SCORED = next((p for p in (ROOT / "results" / "main" / "scored_all.csv", ROOT / "results" / "scored_all.csv")
                        if p.exists()), ROOT / "results" / "main" / "scored_all.csv")
SCORED = Path(os.environ.get("TQP_SCORED", _DEFAULT_SCORED))
OUT = Path(os.environ.get("TQP_OUT", SCORED.parent / "argsfree"))
EVAL_SPLITS = ("eval_tpl", "eval_free")
CONDITIONS = ("balanced", "counterbalanced")

# ---------------------------------------------------------------------------
# Args-free TQP
# ---------------------------------------------------------------------------
TQP_SYSTEM_AF = """You convert a sentence describing a vehicle's behaviour into a Temporal Query Plan (TQP) in JSON.

Event types (use these exact strings):
- TURN: the vehicle turns / changes heading
- DECELERATE: the vehicle slows down / brakes
- ACCELERATE: the vehicle speeds up
- STOP: the vehicle stops / comes to a stop

Format: {"events": {"first": TYPE, "second": TYPE}, "relation": {"op": "THEN" or "WHILE"}}

Rules:
1. "first" is the event that ACTUALLY HAPPENS EARLIER in time, "second" the event that happens later. For WHILE the order does not matter.
2. "op" is "THEN" if one event happens after the other, "WHILE" if they happen at the same time.
3. Output only the JSON object and nothing else."""


def to_argsfree(plan: dict) -> dict:
    """Same interpretation, written once: slots in temporal order (args order of the original plan)."""
    a, b = plan["relation"]["args"]
    return {"events": {"first": plan["events"][a], "second": plan["events"][b]},
            "relation": {"op": plan["relation"]["op"]}}


def parse_argsfree(plan: dict) -> Query:
    if not isinstance(plan, dict) or set(plan) != {"events", "relation"}:
        raise ValueError("TQP must have exactly the keys 'events' and 'relation'")
    events, relation = plan["events"], plan["relation"]
    if not isinstance(events, dict) or set(events) != {"first", "second"}:
        raise ValueError("Expected event slots first and second")
    for slot, typ in events.items():
        if typ not in EVENT_TYPES:
            raise ValueError(f"Unsupported event type in {slot}: {typ!r}")
    if not isinstance(relation, dict) or set(relation) != {"op"}:
        raise ValueError("Expected relation key op only")
    if relation["op"] not in RELATIONS:
        raise ValueError(f"Unsupported relation op: {relation['op']!r}")
    return Query(events["first"], relation["op"], events["second"])


def parse_prediction_af(text: str) -> Tuple[Optional[Query], Optional[dict], Optional[str]]:
    try:
        plan = N.extract_json(text)
    except Exception as exc:
        return None, None, f"json: {exc}"
    try:
        return parse_argsfree(plan), plan, None
    except Exception as exc:
        return None, plan, f"schema: {exc}"


def messages(method: str, sentence: str, condition: str) -> List[dict]:
    if method == "P":
        return N.prompt_messages("P", sentence, condition)
    msgs = [{"role": "system", "content": TQP_SYSTEM_AF}]
    for s, plan in N.VARIANTS[condition]["examples"]:
        msgs += [{"role": "user", "content": s}, {"role": "assistant", "content": json.dumps(to_argsfree(plan))}]
    return msgs + [{"role": "user", "content": sentence}]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
DATA_COLS = ["split", "template", "connective", "position", "order_type", "congruent", "sentence", "gold_tqp",
             "first_mentioned", "second_mentioned", "gold_first", "gold_relation", "gold_second", "verbs",
             "pair", "cluster", "sid"]


def load_scored() -> pd.DataFrame:
    df = pd.read_csv(SCORED, keep_default_na=False, na_values=[""])
    for c in ("congruent", "interp_correct", "valid", "types_ok", "judge_correct"):
        df[c] = df[c].astype(str).str.lower().eq("true")
    return df


def eval_data(scored: pd.DataFrame) -> pd.DataFrame:
    d = scored[(scored.method == "P") & (scored.condition == "balanced") & scored.split.isin(EVAL_SPLITS)]
    return d[DATA_COLS].sort_values("sid").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def generate(method: str, condition: str, data: pd.DataFrame, tag: str = "", batch_size: int = 16) -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"raw_{method}_{condition}{tag}.csv"
    done = pd.read_csv(path, keep_default_na=False) if path.exists() else pd.DataFrame(columns=["sid"])
    todo = data[~data.sid.isin(done.sid)]
    if len(todo):
        import torch
        torch.manual_seed(0)
        model, tok, device = N.load_model()
        print(f"{method}/{condition}{tag}: {len(todo)} to generate on {device}", flush=True)
        for i in range(0, len(todo), batch_size):
            chunk = todo.iloc[i:i + batch_size]
            outs, sec = N.generate(model, tok, device, [messages(method, s, condition) for s in chunk.sentence],
                                   batch_size=batch_size, max_new_tokens=96)
            part = pd.DataFrame({"sid": chunk.sid.values, "sentence": chunk.sentence.values, "raw_output": outs,
                                 "seconds": round(sec, 1)})
            part.to_csv(path, mode="a", header=not path.exists(), index=False)
            print(f"  {i + len(chunk)}/{len(todo)}  {sec:.0f}s", flush=True)
        done = pd.read_csv(path, keep_default_na=False)
    return done


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score(data: pd.DataFrame, raw: pd.DataFrame, method: str, condition: str) -> pd.DataFrame:
    raw = raw.drop_duplicates("sid").set_index("sid")
    rows = []
    for r in data.itertuples():
        gold = Query(r.gold_first, r.gold_relation, r.gold_second)
        probes = N.build_probes_v05(gold)
        text = raw.loc[r.sid, "raw_output"]
        if method == "P_AF":
            pred, plan, err = parse_prediction_af(text)
        else:
            pred, plan, err = N.parse_prediction(text)
        acc = N.accepts_p(pred, probes)
        sc = N.score_v05(gold, acc, probes)
        rows.append({"sid": r.sid, "method": method, "condition": condition, "error": err,
                     "error_type": N.error_type(gold, sc["inferred"], sc["types_ok"], sc["valid"]),
                     **sc, "pred": str(pred) if pred else None,
                     "plan_json": json.dumps(plan) if isinstance(plan, dict) else None, "raw_output": text})
    return data.merge(pd.DataFrame(rows), on="sid")


def by_relation(df: pd.DataFrame) -> dict:
    return {"THEN": float(df[df.gold_relation == "THEN"].interp_correct.mean()),
            "WHILE": float(df[df.gold_relation == "WHILE"].interp_correct.mean()),
            "unweighted": float(df.interp_correct.mean()), "valid": float(df.valid.mean())}


def direction_errors(df: pd.DataFrame) -> dict:
    """THEN queries with the right event types and THEN op but the reversed order."""
    then = df[df.gold_relation == "THEN"]
    wrong = then.error_type.eq("direction")
    out = {}
    for name, m in (("congruent", then.congruent), ("incongruent", ~then.congruent)):
        out[name] = {"n": int(m.sum()), "direction_errors": int((wrong & m).sum()),
                     "rate": float((wrong & m).sum() / m.sum())}
    out["all"] = {"n": int(len(then)), "direction_errors": int(wrong.sum()), "rate": float(wrong.mean())}
    # Conditional rate: among THEN readings with the right types, how often is the order reversed?
    # (A format that reads fewer queries as THEN has fewer chances to reverse one.)
    then_reading = then.error_type.isin(["correct", "direction"])
    out["given_then_reading"] = S.proportion_ci(then, then_reading, wrong)
    out["read_as_while"] = S.proportion_ci(then, pd.Series(True, index=then.index),
                                           then.error_type.eq("relation_type"))
    return out


def run_scoring() -> dict:
    scored = load_scored()
    data = eval_data(scored)
    base = scored[scored.split.isin(EVAL_SPLITS)].copy()
    rep = {}
    cells = []
    for cond in CONDITIONS:
        raw = pd.read_csv(OUT / f"raw_P_AF_{cond}.csv", keep_default_na=False)
        assert set(raw.sid) >= set(data.sid), f"P_AF/{cond} incomplete: {len(set(raw.sid))}"
        s = score(data, raw, "P_AF", cond)
        cells.append(s)
        both = pd.concat([base[base.condition == cond], s], ignore_index=True)
        m_af, m_p, m_b2 = both.method.eq("P_AF"), both.method.eq("P"), both.method.eq("B2")
        rep[cond] = {
            "acc_bal": S.accuracy_ci(both, m_af),
            "by_relation": {"P_AF": by_relation(s), "P": by_relation(both[m_p]), "B2": by_relation(both[m_b2])},
            "AF_minus_P": S.paired_effect(both, m_af, m_p),
            "AF_minus_B2": S.paired_effect(both, m_af, m_b2),
            "direction_errors": {"P_AF": direction_errors(s), "P": direction_errors(both[m_p])},
            "error_types": {"P_AF": s.error_type.value_counts().to_dict(),
                            "P": both[m_p].error_type.value_counts().to_dict()},
            "invented_types": int(s.error.fillna("").str.contains("Unsupported event type").sum()),
        }
    pd.concat(cells).to_csv(OUT / "scored_P_AF.csv", index=False)
    (OUT / "report_argsfree.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# Reanalysis of the stored P outputs: how is `args` filled?
# ---------------------------------------------------------------------------
def reanalyze() -> dict:
    scored = load_scored()
    p = scored[(scored.method == "P") & scored.split.isin(EVAL_SPLITS)].copy()
    rep = {}
    for cond in CONDITIONS:          # zero-shot plans put words in args (890/914), nothing to analyze
        ex = N.VARIANTS[cond]["examples"]
        ex_then = [pl for _, pl in ex if pl["relation"]["op"] == "THEN"]
        d = p[p.condition == cond].copy()
        plans = d.plan_json.map(lambda s: json.loads(s) if isinstance(s, str) else None)
        ok = plans.map(lambda pl: isinstance(pl, dict) and isinstance(pl.get("relation"), dict)
                       and isinstance(pl.get("events"), dict)
                       and sorted(map(str, pl["relation"].get("args") or [])) == ["e1", "e2"])
        d = d[ok.values]
        plans = plans[ok.values]
        d["rev_args"] = plans.map(lambda pl: pl["relation"]["args"] == ["e2", "e1"]).values
        d["op"] = plans.map(lambda pl: pl["relation"].get("op")).values
        types_ok = (plans.map(lambda pl: sorted(map(str, pl["events"].values()))).values
                    == d.apply(lambda r: sorted([r.gold_first, r.gold_second]), axis=1).values)
        # Gold-THEN plans with the two gold events and op THEN: only slot order and args order can still be wrong.
        t = d[(d.gold_relation == "THEN") & (d.op == "THEN") & types_ok].copy()
        tplans = plans[t.index]
        t["slots_temporal"] = [pl["events"]["e1"] == g for pl, g in zip(tplans, t.gold_first)]
        t["needs_rev"] = ~t.slots_temporal          # args must be reversed iff the slots are not in temporal order
        t["slots_mention"] = [pl["events"]["e1"] == fm for pl, fm in zip(tplans, t.first_mentioned)]
        incong = ~t.congruent
        rep[cond] = {
            "examples_THEN": len(ex_then),
            "examples_THEN_rev_args": sum(pl["relation"]["args"] == ["e2", "e1"] for pl in ex_then),
            "examples_slots": "mention order in every example",
            "n_plans": int(len(t)),
            "n_direction_correct": int((t.rev_args == t.needs_rev).sum()),
            # If args tracked temporal order, the first rate would be near 1 and the second near 0.
            "rev_args_when_needed": S.proportion_ci(t, t.needs_rev, t.rev_args),
            "rev_args_when_not_needed": S.proportion_ci(t, ~t.needs_rev, t.rev_args),
            # Where does the order go? On incongruent queries, slots in temporal order depart from the examples.
            "incongruent_slots_temporal": S.proportion_ci(t, incong, t.slots_temporal),
            "unneeded_reversals": int((t.rev_args & ~t.needs_rev).sum()),
            "missing_reversals": int((~t.rev_args & t.needs_rev).sum()),
            "crosstab": t.groupby(["order_type", "slots_temporal", "rev_args"]).size()
                        .rename("n").reset_index().to_dict("records"),
        }
    rep["H2_example_conditions_only"] = h2_example_conditions(scored[scored.split.isin(EVAL_SPLITS)])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reanalysis_args.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def h2_example_conditions(df: pd.DataFrame) -> dict:
    """The H2 GEE refit on Balanced and Counterbalanced only (Zero-shot, where both methods are at floor, removed)."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    d = df[df.condition.isin(CONDITIONS)].copy()
    d["y"] = d.interp_correct.astype(float)
    n_rel = d.drop_duplicates("sid").gold_relation.value_counts()
    d["w"] = d.gold_relation.map(lambda r: 1.0 / (2 * n_rel[r]))
    d["w"] = d["w"] / d["w"].mean()
    d = d.sort_values(["cluster", "sid", "method", "condition"])
    res = smf.gee("y ~ C(method, Treatment('B2')) * C(condition, Treatment('balanced')) + C(gold_relation)",
                  groups="cluster", data=d, family=sm.families.Binomial(),
                  cov_struct=sm.cov_struct.Exchangeable(), weights=d["w"]).fit(maxiter=200)
    names = list(res.params.index)
    R = np.array([[1.0 if ":" in n else 0.0 for n in names]])
    wt = res.wald_test(R, scalar=True)
    return {"wald_chi2": float(np.squeeze(wt.statistic)), "df": 1, "p_value": float(wt.pvalue),
            "n_obs": int(res.nobs), "n_clusters": int(d.cluster.nunique())}


def check(n: int) -> dict:
    """Regenerates the original P prompt on the first n eval queries (stratified) and compares the raw output
    with the stored main-run output."""
    scored = load_scored()
    data = eval_data(scored)
    rng = np.random.default_rng(2026)
    sub = data.iloc[np.sort(rng.choice(len(data), size=n, replace=False))]
    rep = {}
    for cond in CONDITIONS:
        raw = generate("P", cond, sub, tag="_cpucheck")
        stored = scored[(scored.method == "P") & (scored.condition == cond)].set_index("sid").raw_output
        same = [str(r.raw_output).strip() == str(stored[r.sid]).strip() for r in raw.itertuples()]
        s_new = score(sub, raw, "P", cond).set_index("sid").interp_correct
        s_old = scored[(scored.method == "P") & (scored.condition == cond)].set_index("sid").interp_correct
        rep[cond] = {"n": len(same), "identical_output": float(np.mean(same)),
                     "same_correctness": float(np.mean([s_new[i] == s_old[i] for i in s_new.index]))}
    (OUT / "cpu_check.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["reanalyze", "check", "run", "score"])
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--method", default="P_AF")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    a = ap.parse_args()
    if a.cmd == "reanalyze":
        print(json.dumps(reanalyze(), indent=1))
    elif a.cmd == "check":
        print(json.dumps(check(a.n), indent=1))
    elif a.cmd == "run":
        data = eval_data(load_scored())
        for c in a.conditions:
            generate(a.method, c, data)
    else:
        print(json.dumps(run_scoring(), indent=1, default=str))
