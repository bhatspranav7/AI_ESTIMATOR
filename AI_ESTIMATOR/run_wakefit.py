"""Builds the empirical Wakefit input from the observed Google Trends weekly data,
runs AQDE, and prints every scenario used in the report.

    python run_wakefit.py

Data: Google Trends, India, web search, past 12 months (weeks starting 2025-12-28 to
2026-12-27), retrieved 2026-12-29. Files in data/.
"""
import csv, json, math, random
import aqde

SIGMA_PULL = 0.10   # ASSUMPTION: extra log-sd for Trends' day-to-day sampling variation (single pull)
BLOCK = 4           # weeks per block in the moving-block bootstrap


def load(path):
    rows = list(csv.DictReader(open(path)))
    return {t: [float(r[t]) for r in rows] for t in rows[0] if t != "week_start"}


def boot_log_se(series, n=4000, seed=11):
    """Moving-block bootstrap standard error of ln(mean) for one weekly series."""
    rng, N, out = random.Random(seed), len(series), []
    for _ in range(n):
        s = []
        while len(s) < N:
            i = rng.randrange(N - BLOCK + 1)
            s += series[i:i + BLOCK]
        m = sum(s[:N]) / N
        if m > 0:
            out.append(math.log(m))
    mu = sum(out) / len(out)
    return math.sqrt(sum((x - mu) ** 2 for x in out) / (len(out) - 1))


QUESTIONS = [  # (id, question, intent, broad-match cluster term, exact-phrase term)
    ("Q1", "Which is the best mattress in India?", "informational", "best mattress india", "best mattress in india"),
    ("Q2", "Which mattress is good for back pain?", "informational", "mattress back pain", "best mattress for back pain"),
    ("Q3", "Is Wakefit better than Sleepwell?", "brand_comparison", "wakefit sleepwell", "wakefit vs sleepwell"),
    ("Q4", "Which mattress should I buy under Rs 20,000?", "constraint_based", "mattress under 20000", "best mattress under 20000"),
]
SRC = "Google Trends, India, web search, 12 months to 27 Dec 2026, retrieved 29 Dec 2026"
LOD = 0.5   # Trends reports integers; a weekly value of 0 means below 0.5 on the batch scale


def build(series, term_idx, weeks=slice(None), caps=None, name=""):
    qs = []
    for q in QUESTIONS:
        term = q[term_idx]
        s = series[term][weeks]
        mean = sum(s) / len(s)
        g = {"query": term}
        if mean >= LOD:
            g["trends"] = mean
            g["trends_sigma"] = math.sqrt(boot_log_se(s) ** 2 + SIGMA_PULL ** 2)
        else:
            g["trends_lod"] = LOD
        d = {"id": q[0], "question": q[1], "intent": q[2], "groups": [g], "sources": [SRC]}
        if caps and q[0] in caps:
            d["confidence_cap"], d["cap_reason"] = caps[q[0]]
        qs.append(d)
    return {"set_name": name, "data_status": "EMPIRICAL (observed Google Trends, India)", "questions": qs}


if __name__ == "__main__":
    broad = load("data/trends_india_batch3_broad.csv")
    exact = load("data/trends_india_batch1_exact.csv")
    bridge = load("data/trends_india_batch2_bridge.csv")

    # --- scenario shares (point estimates) to measure how much the term definition matters
    def shares(data):
        rows, _, _ = aqde.estimate(aqde.dedup_and_assign(data["questions"]))
        return {r["id"]: r["share"] for r in rows}
    s_broad = shares(build(broad, 3))
    s_exact = shares(build(exact, 4))
    s_recent = shares(build(broad, 3, weeks=slice(26, 53)))
    s_early = shares(build(broad, 3, weeks=slice(0, 26)))

    # A question whose share changes by more than 3x between term definitions is capped at Low.
    caps = {}
    for q in s_broad:
        hi, lo = max(s_broad[q], s_exact[q]), max(min(s_broad[q], s_exact[q]), 1e-9)
        if hi / lo > 3:
            caps[q] = ("Low", f"share is {s_broad[q]:.1f}% on broad-match terms but {s_exact[q]:.1f}% on exact phrases")

    main = build(broad, 3, caps=caps, name="Wakefit - broad-match cluster terms (headline)")
    json.dump(main, open("wakefit_input_empirical.json", "w"), indent=1)
    aqde.run(main, out="wakefit_results_empirical.csv")

    print("\n=== Scenario comparison: share % by measurement choice (neutral intent) ===")
    for name, s in (("broad-match terms, 12 months (headline)", s_broad), ("exact phrases, 12 months", s_exact),
                    ("broad-match, first 26 weeks", s_early), ("broad-match, last 27 weeks", s_recent)):
        print(f"  {name:<42} " + "  ".join(f"{k}:{v:5.1f}" for k, v in s.items()))

    print("\n=== Checks ===")
    m = lambda s: sum(s) / len(s)
    print(f"  cross-batch consistency, 'wakefit vs sleepwell' / 'best mattress for back pain': "
          f"batch1 {m(exact['wakefit vs sleepwell']) / m(exact['best mattress for back pain']):.5f}  "
          f"batch2 {m(bridge['wakefit vs sleepwell']) / m(bridge['best mattress for back pain']):.5f}")
    print(f"  same term in two batches, 'best mattress in india': batch1 mean {m(exact['best mattress in india']):.2f} "
          f"(scale max = itself), batch3 mean {m(broad['best mattress in india']):.2f} (scale max = 'best mattress india')")
    for t in ("best mattress india", "mattress back pain", "wakefit sleepwell"):
        a, b = m(broad[t][:26]), m(broad[t][26:])
        print(f"  first 26 vs last 27 weeks, '{t}': {a:.1f} -> {b:.1f} ({100 * (b / a - 1):+.0f}%)")
