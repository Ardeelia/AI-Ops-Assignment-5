import pytest
from decide import decide

def test_decide_all_pass():
    prod = {"mae": 10.0, "mae_rush": 12.0, "mae_rain": 11.0, "p95_ms": 5.0}
    cand = {"mae": 9.0, "mae_rush": 12.0, "mae_rain": 11.0, "p95_ms": 6.0}
    res = decide(prod, cand)
    assert res["promote"] == True
    assert all(res["criteria"].values()) == True

def test_decide_fail_overall_mae():
    prod = {"mae": 10.0, "mae_rush": 12.0, "mae_rain": 11.0, "p95_ms": 5.0}
    cand = {"mae": 9.9, "mae_rush": 12.0, "mae_rain": 11.0, "p95_ms": 5.0}
    res = decide(prod, cand)
    assert res["promote"] == False
    assert res["criteria"]["mae_improvement"] == False

def test_decide_fail_latency():
    prod = {"mae": 10.0, "mae_rush": 12.0, "mae_rain": 11.0, "p95_ms": 5.0}
    cand = {"mae": 9.0, "mae_rush": 12.0, "mae_rain": 11.0, "p95_ms": 11.5}
    res = decide(prod, cand)
    assert res["promote"] == False
    assert res["criteria"]["latency_ok"] == False

def test_decide_fail_rush_slice():
    prod = {"mae": 10.0, "mae_rush": 12.0, "mae_rain": 11.0, "p95_ms": 5.0}
    cand = {"mae": 9.0, "mae_rush": 12.1, "mae_rain": 11.0, "p95_ms": 5.0}
    res = decide(prod, cand)
    assert res["promote"] == False
    assert res["criteria"]["rush_slice_ok"] == False

def test_decide_boundary_just_inside():
    prod = {"mae": 10.0, "mae_rush": 12.0, "mae_rain": 11.0, "p95_ms": 5.0}
    cand = {"mae": 9.69, "mae_rush": 12.05, "mae_rain": 11.05, "p95_ms": 10.0}
    res = decide(prod, cand, min_rel_gain=0.03, max_p95_ms=10.0, max_slice_regression=0.05)
    assert res["promote"] == True

def test_decide_boundary_just_outside():
    prod = {"mae": 10.0, "mae_rush": 12.0, "mae_rain": 11.0, "p95_ms": 5.0}
    cand = {"mae": 9.701, "mae_rush": 12.0, "mae_rain": 11.0, "p95_ms": 5.0}
    res = decide(prod, cand, min_rel_gain=0.03)
    assert res["promote"] == False
    assert res["criteria"]["mae_improvement"] == False