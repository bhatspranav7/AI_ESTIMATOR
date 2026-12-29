"""Minimal tests for AQDE. Run: python test_aqde.py"""
import copy, json, math
import aqde


def q(id, text, groups, intent="informational"):
    return {"id": id, "question": text, "intent": intent, "groups": groups}


def test_shares_sum_to_100_and_scale_free():
    qs = [q("A", "best phone", [{"query": "best phone", "trends": 40}]),
          q("B", "best laptop", [{"query": "best laptop", "trends": 10}])]
    rows, _, _ = aqde.estimate(aqde.dedup_and_assign(copy.deepcopy(qs)))
    s = {r["id"]: r["share"] for r in rows}
    assert abs(sum(s.values()) - 100) < 1e-9 and abs(s["A"] - 80) < 1e-9
    for g in (qs[0]["groups"][0], qs[1]["groups"][0]):
        g["trends"] *= 7.3                                    # rescaling Trends must not change shares
    rows2, _, _ = aqde.estimate(aqde.dedup_and_assign(qs))
    assert all(abs(r["share"] - s[r["id"]]) < 1e-9 for r in rows2)


def test_duplicates_removed_and_shared_query_split():
    qs = [q("A", "Which is the best scooter in India?",
            [{"query": "best scooter in india", "vol": 100}, {"query": "best scooter india", "vol": 100}]),
          q("B", "Is Ather better than Ola?", [{"query": "ather vs ola range", "vol": 50}]),
          q("C", "Which scooter has the longest range?", [{"query": "ather vs ola range", "vol": 50}])]
    qs = aqde.dedup_and_assign(qs)
    assert len(qs[0]["groups"]) == 1                          # duplicate dropped
    assert abs(qs[1]["groups"][0]["assign"] + qs[2]["groups"][0]["assign"] - 1) < 1e-9
    rows, _, _ = aqde.estimate(qs)
    assert abs(sum(r["D"] for r in rows) - 150) < 1e-6        # no search counted twice


def test_intent_words_not_merged():
    assert aqde.norm_key("best mattress in india") != aqde.norm_key("mattress in india")
    assert aqde.norm_key("best mattress in india") == aqde.norm_key("which is the best mattress india")


def test_missing_data_gets_prior_and_low_confidence():
    qs = [q("A", "a", [{"query": "alpha", "trends": 10}]), q("B", "b", [{"query": "beta", "trends": 30}]),
          q("C", "c", [])]
    rows = aqde.run({"set_name": "t", "data_status": "test", "questions": qs}, verbose=False)
    c = next(r for r in rows if r["id"] == "C")
    assert c["prior_only"] and c["confidence"] == "Low"
    assert abs(c["ln_D"] - (math.log(10) + math.log(30)) / 2) < 1e-9


def test_all_missing_is_a_tie_not_a_ranking():
    qs = [q("A", "a", []), q("B", "b", [], intent="constraint_based")]
    rows = aqde.run({"set_name": "t", "data_status": "test", "questions": qs}, verbose=False)
    assert all(r["rank"] == 1 and abs(r["share"] - 50) < 1e-9 and r["confidence"] == "Low" for r in rows)


def test_censored_value_is_low_confidence():
    qs = [q("A", "a", [{"query": "alpha", "trends": 10, "trends_sigma": 0.1}]),
          q("B", "b", [{"query": "beta", "trends_lod": 0.5}])]
    rows = aqde.run({"set_name": "t", "data_status": "test", "questions": qs}, verbose=False)
    b = next(r for r in rows if r["id"] == "B")
    assert abs(b["D"] - 0.25) < 1e-9 and b["confidence"] == "Low"


def test_inverse_variance_combination():
    g = {"query": "x", "vol_lo": 1000, "vol_hi": 10000, "trends": 0.09}
    e = aqde.group_estimate(g, kappa=26726)
    sv, st = math.log(10) / 3.92, 0.5
    wv, wt = 1 / sv ** 2, 1 / st ** 2
    expect = (wv * math.log(math.sqrt(1e7)) + wt * math.log(26726 * 0.09)) / (wv + wt)
    assert abs(e["ln_v"] - expect) < 1e-9


def test_single_signal_capped_at_medium():
    qs = [q("A", "a", [{"query": "alpha", "trends": 90, "trends_sigma": 0.05}]),
          q("B", "b", [{"query": "beta", "trends": 10, "trends_sigma": 0.05}])]
    rows = aqde.run({"set_name": "t", "data_status": "test", "questions": qs}, verbose=False)
    assert all(r["confidence"] == "Medium" for r in rows)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t(); print("PASS", t.__name__)
    print(f"{len(tests)} tests passed")
