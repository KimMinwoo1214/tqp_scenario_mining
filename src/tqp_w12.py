# -*- coding: utf-8 -*-
"""Revision items W1 and W2 of the HW2 Revision Plan (added after the main run).

W1  More WHILE clusters for H1 (target: >= 40 WHILE clusters, same H1 test).
    Eight new WHILE templates with connectives that occur neither in the development set nor in the prompt
    examples, crossed with the four WHILE event pairs and 3 x 3 held-out verb expressions:
    8 x 4 x 9 = 288 queries in 32 clusters, i.e. 14 + 32 = 46 WHILE clusters together with the main
    evaluation set. Both methods are run in all three prompt conditions; H1 is then recomputed with the
    unchanged procedure (stratified cluster bootstrap, sign-flip permutation, Holm over three conditions)
    on the 914 + 288 queries.

W2  Example-order sensitivity (target: D_c averaged over >= 8 orders).
    Orders 0..7 per example condition: order 0 is the main run, orders 1 and 2 are the shuffled-order runs
    of TQP_shuffle_v1.ipynb (the permutation sequence is extended with the same seeded RNG, so orders 1-2
    are reproduced exactly), orders 3..7 are new. D is averaged over orders; its interval resamples clusters
    jointly across orders, and the permutation test sign-flips the order-averaged cluster differences.

Usage (repository root):
    python src/tqp_w12.py selftest                 # offline check with simulated outputs (no model)
    python src/tqp_w12.py w1-score --main DIR      # after the W1 generation
    python src/tqp_w12.py w2-score --main DIR      # after the W2 generation
DIR is the main-run output folder that holds scored_all.csv (Colab: main_v1; repository: results/main).
"""
from __future__ import annotations

import argparse
import json
import random
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import tqp_eval as E
import tqp_nl as N
import tqp_run as R
import tqp_stats as S
from tqp_teg import Query

ROOT = Path(__file__).resolve().parent.parent
EVAL_SPLITS = ("eval_tpl", "eval_free")
EXAMPLE_CONDITIONS = ("balanced", "counterbalanced")
SEED = 2026
BOOL_COLS = ("congruent", "interp_correct", "valid", "types_ok", "judge_correct")
DATA_COLS = ["split", "template", "connective", "position", "order_type", "congruent", "sentence", "gold_tqp",
             "first_mentioned", "second_mentioned", "gold_first", "gold_relation", "gold_second", "verbs",
             "pair", "cluster", "sid"]


# ---------------------------------------------------------------------------
# Shared: data, model, resumable generation, scoring
# ---------------------------------------------------------------------------
def _bools(df: pd.DataFrame) -> pd.DataFrame:
    for c in BOOL_COLS:
        if c in df.columns:
            df[c] = df[c].astype(str).str.lower().eq("true")
    return df


def load_scored(main: Path) -> pd.DataFrame:
    """Main-run scores (all splits, methods, conditions)."""
    return _bools(pd.read_csv(Path(main) / "scored_all.csv", keep_default_na=False, na_values=[""],
                              low_memory=False))


def eval_data(scored: pd.DataFrame) -> pd.DataFrame:
    """The 914 evaluation queries, one row each, in sid order."""
    d = scored[(scored.method == "P") & (scored.condition == "balanced") & scored.split.isin(EVAL_SPLITS)]
    return d[DATA_COLS].sort_values("sid").reset_index(drop=True)


_MODEL = None


def model_bundle():
    global _MODEL
    if _MODEL is None:
        import torch
        torch.manual_seed(0)
        _MODEL = N.load_model()
    return _MODEL


def generate(path: Path, method: str, condition: str, data: pd.DataFrame, example_order=None,
             batch_size: int = 16) -> pd.DataFrame:
    """Main-run decoding (greedy, fp16 on GPU, batch 16, 96/384 new tokens). Appends after every batch, so an
    interrupted run resumes where it stopped."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(path, keep_default_na=False) if path.exists() else pd.DataFrame(columns=["sid"])
    todo = data[~data.sid.isin(set(done.sid))]
    if len(todo):
        model, tok, device = model_bundle()
        print(f"{path.name}: {len(todo)} to generate on {device}", flush=True)
        for i in range(0, len(todo), batch_size):
            chunk = todo.iloc[i:i + batch_size]
            msgs = [N.prompt_messages(method, s, condition, example_order) for s in chunk.sentence]
            outs, sec = N.generate(model, tok, device, msgs, batch_size=batch_size,
                                   max_new_tokens=R.MAX_TOKENS[method])
            part = pd.DataFrame({"sid": chunk.sid.values, "sentence": chunk.sentence.values, "raw_output": outs,
                                 "seconds": round(sec, 1)})
            part.to_csv(path, mode="a", header=not path.exists(), index=False)
            if (i // batch_size) % 10 == 0 or i + batch_size >= len(todo):
                print(f"  {i + len(chunk)}/{len(todo)}  {sec:.0f}s/batch", flush=True)
        done = pd.read_csv(path, keep_default_na=False)
    return done.drop_duplicates("sid")


def score(data: pd.DataFrame, raw: pd.DataFrame, method: str, condition: str) -> pd.DataFrame:
    missing = set(data.sid) - set(raw.sid)
    assert not missing, f"{method}/{condition}: {len(missing)} outputs missing"
    return _bools(R.score_cell(data, raw.drop_duplicates("sid"), method, condition))


def by_relation(df: pd.DataFrame) -> dict:
    return {r: float(df[df.gold_relation == r].interp_correct.mean()) for r in ("THEN", "WHILE")} | {
        "unweighted": float(df.interp_correct.mean()), "valid": float(df.valid.mean()), "n": int(len(df))}


# ---------------------------------------------------------------------------
# W1: new WHILE templates
# ---------------------------------------------------------------------------
# (template id, connective, position, pattern); A = first-mentioned event, B = second-mentioned event.
W1_WHILE_TEMPLATES = [
    ("in_the_course_of", "in the course of", "internal", "A vehicle {A_fin} in the course of {B_ger}."),
    ("in_the_course_of_fronted", "in the course of", "initial", "In the course of {A_ger}, a vehicle {B_fin}."),
    ("midway_through", "midway through", "internal", "A vehicle {A_fin} midway through {B_ger}."),
    ("midway_through_fronted", "midway through", "initial", "Midway through {A_ger}, a vehicle {B_fin}."),
    ("simultaneously_with", "simultaneously with", "internal", "A vehicle {A_fin} simultaneously with {B_ger}."),
    ("simultaneously_with_fronted", "simultaneously with", "initial",
     "Simultaneously with {A_ger}, a vehicle {B_fin}."),
    ("in_the_process", "in the process", "internal", "A vehicle {A_fin}, {B_ger} in the process."),
    ("and_simultaneously", "and ... simultaneously", "internal", "A vehicle {A_fin} and {B_fin} simultaneously."),
]
W1_SPLIT = "eval_w1"


def build_w1() -> pd.DataFrame:
    rows = []
    for tid, conn, pos, pattern in W1_WHILE_TEMPLATES:
        for a, b in E.EVAL_WHILE_PAIRS:
            for va in range(3):
                for vb in range(3):
                    rows.append(E._row(W1_SPLIT, tid, conn, "simultaneous", E._fill_eval(pattern, a, b, va, vb),
                                       E._gold(a, b, "WHILE", ("A", "B")), f"{va}{vb}", pos))
    df = pd.DataFrame(rows)
    df["sid"] = [f"w{i:04d}" for i in range(len(df))]
    assert len(df) == 288 and df.cluster.nunique() == 32 and (df.gold_relation == "WHILE").all()
    return df


def check_w1(w1: pd.DataFrame, base: pd.DataFrame) -> dict:
    """Leakage check (development-set and prompt-example expressions) and overlap with existing sentences."""
    leak = E.leakage_report(w1)
    assert leak.empty, leak.to_string()
    dev = E.build_dev_set()
    assert not set(w1.sentence) & set(dev.sentence) and not set(w1.sentence) & set(base.sentence)
    assert not set(w1.cluster) & set(base.cluster)
    return {"n": int(len(w1)), "clusters": int(w1.cluster.nunique()), "leakage_hits": 0,
            "sha256": E.frame_hash(w1),
            "while_clusters_total": int(base[base.gold_relation == "WHILE"].cluster.nunique() + w1.cluster.nunique())}


def w1_generate(main: Path, out: Path, batch_size: int = 16) -> None:
    base = eval_data(load_scored(main))
    w1 = build_w1()
    info = check_w1(w1, base)
    out.mkdir(parents=True, exist_ok=True)
    w1.to_csv(out / "data_eval_w1.csv", index=False)
    (out / "w1_data.json").write_text(json.dumps(info, indent=1))
    print(info)
    for cond in N.MAIN_CONDITIONS:
        for method in N.METHODS:
            generate(out / f"raw_{method}_{cond}.csv", method, cond, w1, batch_size=batch_size)


def h1(df: pd.DataFrame) -> dict:
    """The pre-specified H1 procedure: per condition D_c with a stratified cluster bootstrap and a sign-flip
    permutation test, Holm over the three conditions."""
    rows = {}
    for cond in N.MAIN_CONDITIONS:
        d = df[df.condition == cond]
        rows[cond] = S.paired_effect(d, d.method == "P", d.method == "B2")
    for cond, p in zip(N.MAIN_CONDITIONS, S.holm([rows[c]["p_perm"] for c in N.MAIN_CONDITIONS])):
        rows[cond]["p_holm"] = float(p)
        rows[cond]["H1"] = ("supported" if rows[cond]["D"] > 0 else "B2 significantly ahead") if p < 0.05 \
            else "inconclusive"
    return rows


def w1_score(main: Path, out: Path) -> dict:
    scored = load_scored(main)
    base = scored[scored.split.isin(EVAL_SPLITS)]
    w1 = pd.read_csv(out / "data_eval_w1.csv", keep_default_na=False)
    w1 = _bools(w1)
    cells = []
    for cond in N.MAIN_CONDITIONS:
        for method in N.METHODS:
            raw = pd.read_csv(out / f"raw_{method}_{cond}.csv", keep_default_na=False)
            cells.append(score(w1, raw, method, cond))
    new = pd.concat(cells, ignore_index=True)
    new.to_csv(out / "scored_w1.csv", index=False)
    keep = ["sid", "split", "template", "connective", "cluster", "gold_relation", "method", "condition",
            "interp_correct", "valid", "error_type"]
    both = pd.concat([base[keep], new[keep]], ignore_index=True)
    rep = {
        "data": json.loads((out / "w1_data.json").read_text()),
        "H1_main_recomputed": h1(base),                 # must equal report_main.json (sanity check)
        "H1_augmented": h1(both),                       # W1 criterion: same test, >= 40 WHILE clusters
        "by_relation": {f"{m}/{c}": {"main_914": by_relation(base[(base.method == m) & (base.condition == c)]),
                                     "new_while_288": by_relation(new[(new.method == m) & (new.condition == c)])}
                        for c in N.MAIN_CONDITIONS for m in N.METHODS},
        "new_while_by_connective": new.groupby(["condition", "method", "connective"]).interp_correct.mean()
                                      .round(4).reset_index().to_dict("records"),
        "new_while_error_types": new.groupby(["condition", "method"]).error_type.value_counts()
                                    .rename("n").reset_index().to_dict("records"),
        "invented_types": {f"{m}/{c}": int(new[(new.method == m) & (new.condition == c)].raw_output
                                           .str.contains("SWING", case=False).sum())
                           for c in N.MAIN_CONDITIONS for m in N.METHODS},
    }
    (out / "report_w1.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# W2: eight example orders
# ---------------------------------------------------------------------------
def example_orders(condition: str, n_orders: int = 8, seed: int = SEED) -> Dict[int, List[int]]:
    """Order 0 = original. Orders 1.. continue the seeded sequence of TQP_shuffle_v1.ipynb, so orders 1-2 equal
    the shuffled-order runs reported in the draft."""
    n = len(N.VARIANTS[condition]["examples"])
    base = list(range(n))
    used, out = [base], {0: base}
    rng = random.Random(seed * 10 + n)
    for k in range(1, n_orders):
        perm = base[:]
        while perm in used:
            rng.shuffle(perm)
        used.append(perm[:])
        out[k] = perm
    return out


SHUFFLE_PERMS = {("balanced", 1): [2, 0, 3, 1], ("balanced", 2): [0, 1, 3, 2],
                 ("counterbalanced", 1): [5, 3, 1, 4, 2, 0], ("counterbalanced", 2): [2, 0, 5, 3, 1, 4]}


def w2_generate(main: Path, out: Path, n_orders: int = 8, batch_size: int = 16,
                orders_to_run: Optional[List[int]] = None) -> None:
    """Generates orders 3.. (and 1-2 only if the shuffled-order scores are not on Drive)."""
    data = eval_data(load_scored(main))
    have_12 = (Path(main) / "shuffle" / "scored_shuffle.csv").exists()
    ks = orders_to_run or [k for k in range(1, n_orders) if k >= 3 or not have_12]
    print("orders to generate:", ks, "| orders 1-2 from scored_shuffle.csv:", have_12)
    for k in ks:                                   # order-major, so finished orders are usable early
        for cond in EXAMPLE_CONDITIONS:
            perm = example_orders(cond, n_orders)[k]
            for method in N.METHODS:
                generate(out / f"raw_{method}_{cond}_order{k}.csv", method, cond, data, example_order=perm,
                         batch_size=batch_size)


def _order_scores(main: Path, out: Path, n_orders: int) -> pd.DataFrame:
    scored = load_scored(main)
    data = eval_data(scored)
    base = scored[scored.split.isin(EVAL_SPLITS) & scored.condition.isin(EXAMPLE_CONDITIONS)].copy()
    base["order"] = 0
    parts = [base]
    shuf = Path(main) / "shuffle" / "scored_shuffle.csv"
    if shuf.exists():
        s = _bools(pd.read_csv(shuf, keep_default_na=False, na_values=[""], low_memory=False))
        parts.append(s[s.order.isin([1, 2])])
    for k in range(1, n_orders):
        for cond in EXAMPLE_CONDITIONS:
            for method in N.METHODS:
                p = out / f"raw_{method}_{cond}_order{k}.csv"
                if not p.exists() or (k in (1, 2) and shuf.exists()):
                    continue
                raw = pd.read_csv(p, keep_default_na=False)
                if not set(data.sid) <= set(raw.sid):
                    print(f"  skipped incomplete {p.name}: {raw.sid.nunique()}/{len(data)}")
                    continue
                sc = score(data, raw, method, cond)
                sc["order"] = k
                parts.append(sc)
    cols = ["sid", "cluster", "gold_relation", "method", "condition", "order", "interp_correct", "valid",
            "error_type"]
    return pd.concat([p[cols] for p in parts], ignore_index=True)


def order_averaged_effect(df: pd.DataFrame, B: int = S.B_DEFAULT, seed: int = SEED) -> dict:
    """D averaged over the orders present in df (one condition). Clusters are resampled jointly across orders
    (stratified by relation); the permutation test sign-flips order-averaged cluster differences."""
    orders = sorted(df.order.unique())
    tabs = []
    for k in orders:
        d = df[df.order == k]
        t = S._cluster_table(d, d.method == "P", d.method == "B2", "interp_correct")
        tabs.append(t.sort_values(["relation", "cluster"]).reset_index(drop=True))
    for t in tabs[1:]:
        assert (t.cluster.values == tabs[0].cluster.values).all() and (t.n.values == tabs[0].n.values).all()
    rel = tabs[0].relation.values
    A = np.stack([t.a.to_numpy(float) for t in tabs])          # orders x clusters
    Bm = np.stack([t.b.to_numpy(float) for t in tabs])
    n = tabs[0].n.to_numpy(float)
    strata = [np.where(rel == r)[0] for r in sorted(set(rel))]
    rng = np.random.default_rng(seed)

    def bal(a, b, n_):                                          # per order, relation-balanced
        return np.mean([a[:, s].sum(1) / n_[s].sum() for s in strata], 0), \
               np.mean([b[:, s].sum(1) / n_[s].sum() for s in strata], 0)

    pa, pb = bal(A, Bm, n)
    d_k = pa - pb
    d_bar = float(d_k.mean())
    boot = np.zeros((len(orders), B))
    for s in strata:
        idx = rng.integers(0, len(s), size=(B, len(s)))
        cl = s[idx]                                              # B x |s|
        nn = n[cl].sum(1)                                        # B
        boot += (A[:, cl].sum(-1) - Bm[:, cl].sum(-1)) / nn / len(strata)
    bd = boot.mean(0)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    stat = np.zeros(B)
    for s in strata:
        dc = (A[:, s] - Bm[:, s]).mean(0) / n[s].sum()
        signs = rng.choice([-1.0, 1.0], size=(B, len(s)))
        stat += (signs * dc).sum(1) / len(strata)
    p = (1 + np.sum(np.abs(stat) >= abs(d_bar) - 1e-12)) / (B + 1)
    return {"n_orders": len(orders), "orders": [int(k) for k in orders], "D_mean": d_bar,
            "ci_low": float(lo), "ci_high": float(hi), "p_perm": float(p),
            "D_by_order": [float(x) for x in d_k], "D_sd": float(d_k.std(ddof=1)) if len(orders) > 1 else 0.0,
            "D_min": float(d_k.min()), "D_max": float(d_k.max()),
            "acc_P_mean": float(pa.mean()), "acc_B2_mean": float(pb.mean())}


def w2_score(main: Path, out: Path, n_orders: int = 8) -> dict:
    allsc = _order_scores(main, out, n_orders)
    allsc.to_csv(out / "scored_w2.csv", index=False)
    rep, per_order = {}, []
    for cond in EXAMPLE_CONDITIONS:
        sub = allsc[allsc.condition == cond]
        perms = example_orders(cond, n_orders)
        for k in sorted(sub.order.unique()):
            d = sub[sub.order == k]
            e = S.paired_effect(d, d.method == "P", d.method == "B2")
            row = {"condition": cond, "order": int(k), "perm": str(perms[int(k)]), "Acc_bal_P": e["acc_a"],
                   "Acc_bal_B2": e["acc_b"], "D": e["D"], "CI_low": e["ci_low"], "CI_high": e["ci_high"],
                   "p_perm": e["p_perm"]}
            for m in N.METHODS:
                for r in ("THEN", "WHILE"):
                    row[f"{m}_{r}"] = float(d[(d.method == m) & (d.gold_relation == r)].interp_correct.mean())
                row[f"{m}_valid"] = float(d[d.method == m].valid.mean())
            per_order.append(row)
        rep[cond] = order_averaged_effect(sub)
    for cond, p in zip(EXAMPLE_CONDITIONS, S.holm([rep[c]["p_perm"] for c in EXAMPLE_CONDITIONS])):
        rep[cond]["p_holm"] = float(p)
    po = pd.DataFrame(per_order)
    for cond in EXAMPLE_CONDITIONS:
        c = po[po.condition == cond]
        rep[cond]["orders_P_ahead_ci"] = int((c.CI_low > 0).sum())
        rep[cond]["orders_B2_ahead_ci"] = int((c.CI_high < 0).sum())
        rep[cond]["by_relation_mean"] = {k: float(c[k].mean()) for k in ("P_THEN", "P_WHILE", "B2_THEN", "B2_WHILE")}
        rep[cond]["by_relation_range"] = {k: [float(c[k].min()), float(c[k].max())]
                                          for k in ("P_THEN", "P_WHILE", "B2_THEN", "B2_WHILE")}
    po.to_csv(out / "w2_per_order.csv", index=False)
    (out / "report_w2.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------
# Offline self-test (no model): simulated outputs through the real scoring and statistics
# ---------------------------------------------------------------------------
def _fake_output(method: str, r, rng) -> str:
    """Correct output with probability 0.7, otherwise the THEN/WHILE-swapped reading."""
    gold = Query(r.gold_first, r.gold_relation, r.gold_second)
    if rng.random() > 0.7:
        gold = Query(r.gold_first, "WHILE" if r.gold_relation == "THEN" else "THEN", r.gold_second)
    if method == "P":
        return json.dumps({"events": {"e1": gold.first, "e2": gold.second},
                           "relation": {"op": gold.relation, "args": ["e1", "e2"]}})
    return N.b2_reference_code(gold)


def selftest(main: Path) -> dict:
    rng = random.Random(0)
    res = {}
    # orders 1-2 must equal the draft's shuffled-order permutations
    for (cond, k), perm in SHUFFLE_PERMS.items():
        assert example_orders(cond)[k] == perm, (cond, k, example_orders(cond)[k])
    res["orders"] = {c: example_orders(c) for c in EXAMPLE_CONDITIONS}
    base = eval_data(load_scored(main))
    w1 = build_w1()
    res["w1_data"] = check_w1(w1, base)
    res["w1_examples"] = w1.drop_duplicates("template").sentence.tolist()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        w1.to_csv(out / "data_eval_w1.csv", index=False)
        (out / "w1_data.json").write_text(json.dumps(res["w1_data"]))
        for cond in N.MAIN_CONDITIONS:
            for m in N.METHODS:
                pd.DataFrame({"sid": w1.sid, "sentence": w1.sentence,
                              "raw_output": [_fake_output(m, r, rng) for r in w1.itertuples()]}) \
                    .to_csv(out / f"raw_{m}_{cond}.csv", index=False)
        rep1 = w1_score(main, out)
        main_rep = json.loads((Path(main) / "report_main.json").read_text())
        res["w1_H1_main_recomputed_D"] = {c: round(v["D"], 4) for c, v in rep1["H1_main_recomputed"].items()}
        res["w1_H1_augmented"] = {c: {k: rep1["H1_augmented"][c][k] for k in ("D", "p_holm", "n_clusters_by_relation")}
                                  for c in N.MAIN_CONDITIONS}
        res["w1_new_P_balanced"] = rep1["by_relation"]["P/balanced"]["new_while_288"]
        res["report_main_keys"] = list(main_rep)[:12]
        for k in (3, 4):
            for cond in EXAMPLE_CONDITIONS:
                for m in N.METHODS:
                    pd.DataFrame({"sid": base.sid, "sentence": base.sentence,
                                  "raw_output": [_fake_output(m, r, rng) for r in base.itertuples()]}) \
                        .to_csv(out / f"raw_{m}_{cond}_order{k}.csv", index=False)
        rep2 = w2_score(main, out, n_orders=8)
        res["w2"] = {c: {k: rep2[c][k] for k in ("orders", "D_mean", "ci_low", "ci_high", "p_perm", "p_holm",
                                                  "D_by_order")} for c in EXAMPLE_CONDITIONS}
        # with one order only, the order-averaged effect must equal the single-order paired effect
        allsc = pd.read_csv(out / "scored_w2.csv")
        one = allsc[(allsc.condition == "balanced") & (allsc.order == 0)]
        a = order_averaged_effect(one)
        b = S.paired_effect(one, one.method == "P", one.method == "B2")
        assert abs(a["D_mean"] - b["D"]) < 1e-12 and abs(a["ci_low"] - b["ci_low"]) < 1e-12, (a, b)
        res["single_order_matches_paired_effect"] = True
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "w1-score", "w2-score"])
    ap.add_argument("--main", type=Path, default=ROOT / "results" / "main")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.cmd == "selftest":
        print(json.dumps(selftest(a.main), indent=1, default=str))
    elif a.cmd == "w1-score":
        print(json.dumps(w1_score(a.main, a.out or a.main / "w1_while"), indent=1, default=str))
    else:
        print(json.dumps(w2_score(a.main, a.out or a.main / "w2_orders"), indent=1, default=str))
