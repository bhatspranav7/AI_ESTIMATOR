# AI Query Demand Estimator (AQDE)

Estimates the **relative** demand for any list of natural-language questions on AI assistants
(ChatGPT, Gemini, Perplexity), using search-based proxies. Built for a Wakefit assignment on
four mattress-buying questions in India.

> Every number here is a share of Google search interest used as a proxy.
> None is a count of AI prompts. No AI platform publishes prompt-level volumes.

Report: [Wakefit_AI_Query_Demand_Report.pdf](Wakefit_AI_Query_Demand_Report.pdf) (two pages)

## Result

Google Trends, India, web search, weeks starting 2025-12-28 to 2026-12-27, retrieved 2026-12-29.

| Question | Trends term (broad match) | Share (90% interval) | Rank | Confidence |
|---|---|---|---|---|
| Which is the best mattress in India? | best mattress india | 57.8% (50.5-64.3) | 1 | Medium |
| Which mattress is good for back pain? | mattress back pain | 31.2% (25.7-37.1) | 2 | Medium |
| Is Wakefit better than Sleepwell? | wakefit sleepwell | 10.7% (8.5-13.3) | 3 | Low |
| Which mattress should I buy under Rs 20,000? | mattress under 20000 | 0.3% (0.1-1.5) | 4 | Low |

![Demand share chart](chart_empirical.png)

Q1 ahead of Q2 holds in every scenario tested. Q3 and Q4 are weak: Q3 is 10.7% on the broad-match
term but 0.4% on the exact phrase, and Q4 returned zero in all 53 weeks (below Trends' detection limit).

## How it works

```
questions -> expand (manual) -> dedup + assign -> volume / Trends signals -> combine (1/sigma^2) -> normalise -> Monte Carlo
```

```
v(g)  = exp[(w_V ln V(g) + w_T ln(kappa T(g))) / (w_V + w_T)],  w = 1/sigma^2     group estimate
D(q)  = sum_g a(g,q) v(g)                                                         search proxy per question
S(q)  = 100 D(q) / sum D                                                          demand share (sums to 100%)
R(q)  = 100 D(q) / max D                                                          demand score (0-100)
```

## Run it

```
python test_aqde.py                                  # 8 unit tests
python run_wakefit.py                                # Wakefit run + all scenarios in the report
python aqde.py ev_scooter_illustrative_input.json    # reuse test on another industry (SYNTHETIC inputs)
pip install -r requirements.txt && python build_report.py   # rebuild the PDF (run run_wakefit.py first)
```

`aqde.py`, `run_wakefit.py` and `test_aqde.py` need only the Python 3.9+ standard library. Seeds are fixed.

To use it on new questions, write a JSON file in the format documented at the top of `aqde.py` and run
`python aqde.py your_input.json --out results.csv`.

## Files

| File | Contents |
|---|---|
| `aqde.py` | Estimator: dedup, fractional assignment, signal combination, normalisation, Monte Carlo, sensitivity |
| `run_wakefit.py` | Builds the Wakefit input from the weekly Trends data and runs every scenario |
| `test_aqde.py` | Unit tests |
| `data/` | Observed Google Trends weekly values (three batches) |
| `wakefit_demand_signals_india.csv` | Query variants per question, dedup groups, observed Trends values, third-party anchors |
| `wakefit_input_empirical.json`, `wakefit_results_empirical.csv` | Input and output of the Wakefit run |
| `ev_scooter_illustrative_input.json`, `ev_results_illustrative.csv` | Reuse test. All inputs are synthetic placeholders |
| `build_report.py` | Generates the PDF and chart |

## Observed vs assumed

**Observed:** the weekly Google Trends values in `data/`; the Semrush anchor volumes in the signals CSV
(third-party estimates, not used in the scores).

**Assumed:**
- Search interest is a usable proxy for AI query demand. This is untested.
- `SIGMA_PULL = 0.10` for Trends' day-to-day sampling variation (one retrieval; not measured).
- A Trends value of 0 is treated as half the detection limit (0.25 on the batch scale) with log-sd 1.0.
- Default sigmas in `aqde.py` (0.25, 0.35, 0.50, 1.00) and the confidence thresholds are judgement calls.
- Intent multipliers are unmeasured and off by default.
- Question-level sigma is the contribution-weighted mean of group sigmas (treats group errors as fully correlated).
- Volume and Trends are both Google-derived; treating them as independent overstates precision when both are present.

## Limitations

- No Google Keyword Planner volumes, so results are relative only.
- One source and one retrieval; Trends is a sampled index and values drift between pulls.
- Broad-match Trends terms overlap between questions ("best mattress for back pain in india" matches Q1 and Q2).
- The Q3 gap between broad-match and exact-phrase terms is unexplained.
- Query expansion is manual. Dedup uses token overlap, not embeddings. English terms only.
- Weekly values were transcribed from the Trends Explore page; averages were checked against Google's displayed
  averages for all 14 series.
- No validation against AI-platform data or AI-referral traffic.
