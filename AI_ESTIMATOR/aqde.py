"""AI Query Demand Estimator (AQDE).

Estimates RELATIVE demand for a set of natural-language questions from search
proxies (keyword volume and/or Google Trends). The output is a search-proxy
relative demand index. It is NOT a count of ChatGPT / Gemini / Perplexity prompts.

Usage:
    python aqde.py input.json [--out results.csv] [--intent neutral|base|low|high]

Input JSON: {"set_name", "data_status", "questions": [{"id", "question", "intent",
  "sources": [...], "confidence_cap": "Low"|"Medium" (optional), "cap_reason" (optional),
  "groups": [{"query",
              "vol" | ("vol_lo","vol_hi"), "vol_type",        # search volume, optional
              "trends", "trends_sigma", "chain_links",          # anchor-normalised Trends, optional
              "trends_lod"}]}]}                                 # value below Trends' detection limit
A question with no groups is measured by its own text (one group, no data).
"""
import argparse, csv, json, math, random, re, statistics

# ------------------------------------------------------------------ parameters
# Log-scale standard deviations. ASSUMPTIONS unless a group supplies its own sigma.
SIGMA = {"kp_exact": 0.25, "third_party": 0.35}
SIGMA_TRENDS, SIGMA_CHAIN, SIGMA_PRIOR, SIGMA_CENSORED, COV_PENALTY = 0.50, 0.15, 1.00, 1.00, 0.30
# Intent multipliers (low, base, high). ASSUMPTIONS, not measurements. They are OFF by
# default (intent mode "neutral") and are only applied as a sensitivity scenario.
INTENT_M = {
    "navigational":     (0.2, 0.3, 0.5),
    "transactional":    (0.4, 0.6, 0.9),
    "informational":    (0.8, 1.0, 1.2),
    "brand_comparison": (1.0, 1.3, 1.7),
    "constraint_based": (1.1, 1.5, 2.0),
}
# Only function words are dropped; words that change intent ("best", "good") are kept.
STOP = set("a an the is are in of for to which what should i and or vs than india indian "
           "2025 2026 2027 does do it".split())
CONF_ORDER = ["Low", "Medium", "High"]


# ------------------------------------------------------------------ dedup / overlap
def norm_key(text):
    toks = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]
    return " ".join(sorted(set(toks)))


def jaccard(a, b):
    A, B = set(norm_key(a).split()), set(norm_key(b).split())
    return len(A & B) / len(A | B) if A | B else 0.0


def dedup_and_assign(questions):
    """1) Drop duplicate queries inside a question (same normalised key).
       2) Split a query listed under several questions fractionally:
          a[g,q] = sim(g,q) / sum_q' sim(g,q')  with token-Jaccard similarity,
          so the assignment weights of a shared query sum to 1."""
    owners = {}
    for q in questions:
        if not q.get("groups"):
            q["groups"] = [{"query": q["question"]}]
        seen, kept = set(), []
        for g in q["groups"]:
            k = norm_key(g["query"])
            if k in seen:
                continue
            seen.add(k); kept.append(g); owners.setdefault(k, []).append(q)
        q["groups"] = kept
    for q in questions:
        for g in q["groups"]:
            qs = owners[norm_key(g["query"])]
            if len(qs) == 1:
                g["assign"] = 1.0
            else:
                sims = {o["id"]: max(jaccard(g["query"], o["question"]), 0.05) for o in qs}
                g["assign"] = sims[q["id"]] / sum(sims.values())
    return questions


# ------------------------------------------------------------------ group-level estimate
def vol_point_sigma(g):
    if g.get("vol") is not None:
        return float(g["vol"]), SIGMA.get(g.get("vol_type", "third_party"), 0.35)
    if g.get("vol_lo") is not None and g.get("vol_hi") is not None:
        lo, hi = float(g["vol_lo"]), float(g["vol_hi"])
        return math.sqrt(lo * hi), math.log(hi / lo) / 3.92     # range treated as a 95% interval
    return None, None


def calibrate_kappa(questions):
    """kappa converts Trends units to volume units: median of V / T' over groups with both.
    Returns (1.0, False) when no group has both: results are then in relative Trends units."""
    d = []
    for q in questions:
        for g in q["groups"]:
            v, _ = vol_point_sigma(g)
            if v and g.get("trends"):
                d.append(math.log(v) - math.log(g["trends"]))
    return (math.exp(statistics.median(d)), True) if d else (1.0, False)


def group_estimate(g, kappa, use_vol=True, use_trends=True):
    """Inverse-variance combination in log space of whichever signals a group has."""
    parts = []
    v, sv = vol_point_sigma(g)
    if use_vol and v:
        parts.append((math.log(v), sv, "volume"))
    if use_trends and g.get("trends"):
        st = g.get("trends_sigma") or (SIGMA_TRENDS + SIGMA_CHAIN * g.get("chain_links", 0))
        parts.append((math.log(kappa * g["trends"]), st, "trends"))
    elif use_trends and g.get("trends_lod"):
        # Left-censored: Trends reported 0, i.e. below its detection limit (LOD).
        # Standard substitution LOD/2, with a wide sigma.
        parts.append((math.log(kappa * g["trends_lod"] / 2), SIGMA_CENSORED, "trends<LOD"))
    if not parts:
        return None
    w = [1 / s ** 2 for _, s, _ in parts]
    mu = sum(wi * p[0] for wi, p in zip(w, parts)) / sum(w)
    return {"ln_v": mu, "sigma": 1 / math.sqrt(sum(w)), "signals": [p[2] for p in parts]}


# ------------------------------------------------------------------ question-level estimate
def estimate(questions, use_vol=True, use_trends=True, intent_mode="neutral"):
    kappa, calibrated = calibrate_kappa(questions)
    rows = []
    for q in questions:
        tot, wsig, covered, detail, sig_types = 0.0, 0.0, 0, [], set()
        for g in q["groups"]:
            e = group_estimate(g, kappa, use_vol, use_trends)
            if e is None:
                detail.append((g["query"], g["assign"], None, None, []))
                continue
            contrib = g["assign"] * math.exp(e["ln_v"])
            tot += contrib; wsig += contrib * e["sigma"]; covered += 1
            sig_types.update(e["signals"])
            detail.append((g["query"], g["assign"], math.exp(e["ln_v"]), e["sigma"], e["signals"]))
        cov = covered / (len(q["groups"]) or 1)
        rows.append({
            "id": q["id"], "question": q["question"], "intent": q.get("intent", "informational"),
            "D": tot if covered else None, "coverage": cov, "detail": detail,
            # question sigma = contribution-weighted mean of group sigmas (assumes group errors
            # are fully correlated, which is conservative) + a penalty for uncovered groups
            "sigma": (wsig / tot + COV_PENALTY * (1 - cov)) if covered else SIGMA_PRIOR,
            "prior_only": covered == 0, "signals": sorted(sig_types),
            "sources": q.get("sources", []), "cap": q.get("confidence_cap"),
            "cap_reason": q.get("cap_reason", "")})
    known = [math.log(r["D"]) for r in rows if r["D"]]
    prior = statistics.median(known) if known else 0.0          # nothing known -> equal prior
    for r in rows:
        r["ln_D"] = math.log(r["D"]) if r["D"] else prior
        lo, base, hi = INTENT_M[r["intent"]]
        r["m"] = {"neutral": 1.0, "base": base, "low": lo, "high": hi}[intent_mode]
        r["A"] = math.exp(r["ln_D"]) * r["m"]
    total, top = sum(r["A"] for r in rows), max(r["A"] for r in rows)
    for r in rows:
        r["share"] = 100 * r["A"] / total
        r["score"] = 100 * r["A"] / top
        r["rank"] = 1 + sum(o["A"] > r["A"] * (1 + 1e-9) for o in rows)   # ties share a rank
    return rows, kappa, calibrated


def monte_carlo(rows, n=10000, seed=7, intent_mode="neutral"):
    """Propagates measurement error (and, if intent is on, multiplier uncertainty) to shares."""
    rng = random.Random(seed)
    shares = {r["id"]: [] for r in rows}
    same_rank = {r["id"]: 0 for r in rows}
    for _ in range(n):
        if intent_mode == "neutral":
            m = {k: 1.0 for k in INTENT_M}
        else:
            m = {k: rng.triangular(lo, hi, base) for k, (lo, base, hi) in INTENT_M.items()}
        A = {r["id"]: math.exp(rng.gauss(r["ln_D"], r["sigma"])) * m[r["intent"]] for r in rows}
        tot = sum(A.values())
        for r in rows:
            shares[r["id"]].append(100 * A[r["id"]] / tot)
            same_rank[r["id"]] += 1 + sum(v > A[r["id"]] for v in A.values()) == r["rank"]
    for r in rows:
        s = sorted(shares[r["id"]])
        r["share_p05"], r["share_p95"] = s[int(.05 * n)], s[int(.95 * n)]
        r["p_rank"] = same_rank[r["id"]] / n
        if r["prior_only"]:
            conf = "Low"
        elif r["p_rank"] >= 0.8 and r["sigma"] <= 0.35:
            conf = "High"
        elif r["p_rank"] >= 0.6 and r["sigma"] <= 0.60:
            conf = "Medium"
        else:
            conf = "Low"
        # High needs two independent signal types; one proxy alone is capped at Medium.
        if conf == "High" and len([s for s in r["signals"] if s in ("volume", "trends")]) < 2:
            conf = "Medium"
        if any(s == "trends<LOD" for s in r["signals"]):
            conf = "Low"
        if r["cap"] and CONF_ORDER.index(r["cap"]) < CONF_ORDER.index(conf):
            conf = r["cap"]
        r["confidence"] = conf
    return rows


def kendall_tau(a, b):
    ids, c = list(a), 0
    pairs = [(i, j) for x, i in enumerate(ids) for j in ids[x + 1:]]
    for i, j in pairs:
        x = (a[i] - a[j]) * (b[i] - b[j])
        c += (x > 0) - (x < 0)                                  # ties contribute 0
    return c / len(pairs) if pairs else 1.0


def sensitivity(questions):
    base, _, _ = estimate(questions)
    br = {r["id"]: r["rank"] for r in base}
    scen = {"baseline (neutral intent)": {}, "intent base": {"intent_mode": "base"},
            "intent low": {"intent_mode": "low"}, "intent high": {"intent_mode": "high"},
            "volume only": {"use_trends": False}, "trends only": {"use_vol": False}}
    out = []
    for name, kw in scen.items():
        rows, _, _ = estimate(questions, **kw)
        if all(r["prior_only"] for r in rows):
            out.append((name, None, None)); continue            # scenario has no data at all
        out.append((name, {r["id"]: (r["share"], r["rank"]) for r in rows},
                    kendall_tau(br, {r["id"]: r["rank"] for r in rows})))
    return out


# ------------------------------------------------------------------ run / report
def run(data, out=None, intent_mode="neutral", verbose=True):
    qs = dedup_and_assign(data["questions"])
    rows, kappa, calibrated = estimate(qs, intent_mode=intent_mode)
    rows = monte_carlo(rows, intent_mode=intent_mode)
    if verbose:
        unit = "search-volume units" if calibrated else "relative Trends units (no volume data)"
        print(f"\n=== {data['set_name']} | data status: {data['data_status']} | intent: {intent_mode} ===")
        print(f"kappa = {kappa:,.2f}  ->  D is in {unit}")
        if all(r["prior_only"] for r in rows):
            print("WARNING: no question has any data. Shares below are an equal prior, not a ranking.")
        print("-- groups: question | query | assign | estimate | sigma | signals")
        for r in rows:
            for d in r["detail"]:
                v = "missing" if d[2] is None else f"{d[2]:,.2f}"
                s = "-" if d[3] is None else f"{d[3]:.2f}"
                print(f"  {r['id']} | {d[0]:<40} | {d[1]:.2f} | {v:>10} | {s} | {'+'.join(d[4]) or '-'}")
        print("-- questions: id | D | coverage | sigma | m | share% [p05-p95] | score | rank | P(rank) | confidence")
        for r in sorted(rows, key=lambda r: r["rank"]):
            D = "prior" if r["prior_only"] else f"{r['D']:,.2f}"
            print(f"  {r['id']} | {D:>9} | {r['coverage']:.2f} | {r['sigma']:.2f} | {r['m']:.1f} | "
                  f"{r['share']:.1f} [{r['share_p05']:.1f}-{r['share_p95']:.1f}] | {r['score']:.0f} | "
                  f"{r['rank']} | {r['p_rank']:.2f} | {r['confidence']}"
                  + (f"  ({r['cap_reason']})" if r["cap_reason"] else ""))
        print(f"  share total = {sum(r['share'] for r in rows):.1f}")
        print("-- sensitivity: scenario | Kendall tau vs baseline | share% (rank)")
        for name, res, tau in sensitivity(qs):
            if res is None:
                print(f"  {name:<26} | n/a (no data for this signal)")
            else:
                print(f"  {name:<26} | {tau:+.2f} | " + "  ".join(f"{k}:{v[0]:.1f}({v[1]})" for k, v in res.items()))
    if out:
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["data_status", "question", "relative_demand_score_0_100", "estimated_demand_share_pct",
                        "share_p05", "share_p95", "demand_rank", "confidence", "p_rank_holds", "intent_mode",
                        "coverage", "supporting_sources", "note"])
            for r in sorted(rows, key=lambda r: r["rank"]):
                w.writerow([data["data_status"], r["question"], round(r["score"], 1), round(r["share"], 1),
                            round(r["share_p05"], 1), round(r["share_p95"], 1), r["rank"], r["confidence"],
                            round(r["p_rank"], 2), intent_mode, round(r["coverage"], 2),
                            "; ".join(r["sources"]) or "none (prior only)",
                            ("Search-proxy relative index; not AI platform prompt volume. " + r["cap_reason"]).strip()])
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("input"); ap.add_argument("--out")
    ap.add_argument("--intent", default="neutral", choices=["neutral", "base", "low", "high"])
    a = ap.parse_args()
    run(json.load(open(a.input, encoding="utf-8")), a.out, a.intent)
