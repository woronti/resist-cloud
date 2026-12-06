"""RESIST-Cloud reference implementation (supplementary material).

Computes the hierarchical Cloud Suitability Index (CSI), the risk-adjusted
and constraint-screened RCSI, weight-sensitivity sweeps and rank-robustness
checks (TOPSIS, weighted product model) for the illustrative scores in the
paper. Pure Python 3, no dependencies (matplotlib optional for the figure).
"""
from itertools import combinations

DIMS = ["R", "E", "Sec", "I", "Sov", "Sus", "T"]
NAMES = ["Resilience", "Economics", "Security", "Interoperability",
         "Sovereignty", "Sustainability", "Telemetry"]

# Table 2A illustrative weights (regulated intelligent-infrastructure workload)
W = {"R": .18, "E": .16, "Sec": .16, "I": .12, "Sov": .14, "Sus": .10, "T": .14}

# Table 4 illustrative 1-5 dimension scores S_pi
S = {
    "AWS":          {"R": 5, "E": 4, "Sec": 5, "I": 4, "Sov": 4, "Sus": 4, "T": 5},
    "Azure":        {"R": 5, "E": 4, "Sec": 5, "I": 5, "Sov": 4, "Sus": 4, "T": 5},
    "Google Cloud": {"R": 5, "E": 4, "Sec": 5, "I": 4, "Sov": 4, "Sus": 5, "T": 5},
    "OCI":          {"R": 4, "E": 5, "Sec": 4, "I": 4, "Sov": 4, "Sus": 4, "T": 4},
    "On-premises":  {"R": 3, "E": 2, "Sec": 3, "I": 4, "Sov": 5, "Sus": 2, "T": 3},
}


# ---------------- Level 1: indicator normalisation (Eqs. 6-8) -------------
def normalise(x, lo, hi, benefit=True):
    """Min-max normalisation against FIXED reference bounds [lo, hi].
    Values outside the bounds are clipped so that 0 <= N <= 1."""
    if hi <= lo:
        raise ValueError("reference bounds must satisfy hi > lo")
    x = min(max(x, lo), hi)
    return (x - lo) / (hi - lo) if benefit else (hi - x) / (hi - lo)


# ---------------- Level 2: dimension aggregation (Eqs. 9-10) --------------
def dimension_score(norm_values, alphas=None):
    m = len(norm_values)
    alphas = alphas or [1.0 / m] * m          # default: equal intra-dimension weights
    assert abs(sum(alphas) - 1) < 1e-9
    d = sum(a * n for a, n in zip(alphas, norm_values))
    return 1 + 4 * d                          # map [0,1] -> [1,5]


# ---------------- Level 3-5: CSI, risk, eligibility (Eqs. 4, 18-24) -------
def csi(scores, w):
    assert abs(sum(w.values()) - 1) < 1e-9
    return sum(w[d] * scores[d] for d in DIMS)


def rcsi(scores, w, risk=0.0, lam=0.0, eligible=(1,)):
    h = 1
    for e in eligible:
        h *= e
    return h * csi(scores, w) * (1 - lam * risk)


def reweight(w, dim, new):
    """Set weight of `dim` to `new` and rescale all others proportionally so
    that the weights still sum to one (their relative ratios are preserved)."""
    rest = 1 - w[dim]
    out = {d: (w[d] * (1 - new) / rest if d != dim else new) for d in DIMS}
    return out


def crossover(p, q, dim, w=W):
    """Weight of `dim` at which platform p's CSI equals platform q's CSI under
    proportional rescaling; None if the lines do not cross in (0,1)."""
    def a(pl):  # weighted mean of the other dimensions at the base weights
        return (csi(S[pl], w) - w[dim] * S[pl][dim]) / (1 - w[dim])
    ap, aq = a(p), a(q)
    sp, sq = S[p][dim], S[q][dim]
    denom = (sp - ap) - (sq - aq)
    if abs(denom) < 1e-12:
        return None
    x = (aq - ap) / denom
    return x if 0 < x < 1 else None


def ranking(values):
    return sorted(values, key=lambda k: -values[k])


def topsis(w):
    import math
    norms = {d: math.sqrt(sum(S[p][d] ** 2 for p in S)) for d in DIMS}
    v = {p: {d: w[d] * S[p][d] / norms[d] for d in DIMS} for p in S}
    best = {d: max(v[p][d] for p in S) for d in DIMS}
    worst = {d: min(v[p][d] for p in S) for d in DIMS}
    out = {}
    for p in S:
        dp = math.sqrt(sum((v[p][d] - best[d]) ** 2 for d in DIMS))
        dn = math.sqrt(sum((v[p][d] - worst[d]) ** 2 for d in DIMS))
        out[p] = dn / (dp + dn)
    return out


def wpm(w):
    out = {}
    for p in S:
        prod = 1.0
        for d in DIMS:
            prod *= S[p][d] ** w[d]
        out[p] = prod
    return out


def kendall_tau(r1, r2):
    pos1 = {k: i for i, k in enumerate(r1)}
    pos2 = {k: i for i, k in enumerate(r2)}
    c = dcount = 0
    for a, b in combinations(r1, 2):
        s = (pos1[a] - pos1[b]) * (pos2[a] - pos2[b])
        c += s > 0
        dcount += s < 0
    n = len(r1)
    return (c - dcount) / (n * (n - 1) / 2)


def stability_interval(dim, step=0.001):
    """Range of the weight of `dim` (others rescaled proportionally) over
    which the top-ranked platform under the base weights stays top-ranked."""
    top = ranking({p: csi(S[p], W) for p in S})[0]
    xs = [i * step for i in range(0, int(1 / step) + 1)]
    ok = [x for x in xs if ranking({p: csi(S[p], reweight(W, dim, x)) for p in S})[0] == top]
    # contiguous interval containing the base weight
    base = W[dim]
    lo = hi = base
    while lo - step >= 0 and any(abs(lo - step - x) < 1e-9 for x in ok):
        lo -= step
    while hi + step <= 1 and any(abs(hi + step - x) < 1e-9 for x in ok):
        hi += step
    return top, round(lo, 3), round(hi, 3)


if __name__ == "__main__":
    base = {p: csi(S[p], W) for p in S}
    print("Composite CSI (Table 4):")
    for p in ranking(base):
        print(f"  {p:13s} {base[p]:.2f}  ({base[p]/5*100:.0f}%)")

    print("\nSovereignty crossover weights (on-premises overtakes):")
    for p in ["OCI", "AWS", "Google Cloud", "Azure"]:
        print(f"  vs {p:13s} w_Sov = {crossover('On-premises', p, 'Sov'):.3f}")
    print("Sustainability weight at which Google Cloud overtakes Azure:",
          round(crossover("Google Cloud", "Azure", "Sus"), 3))
    print("Interoperability weight below which Google Cloud overtakes Azure:",
          round(crossover("Google Cloud", "Azure", "I"), 3))

    print("\nSweep w_Sov 0.10..0.70:")
    for k in range(10, 71, 5):
        x = k / 100
        vals = {p: csi(S[p], reweight(W, "Sov", x)) for p in S}
        print(f"  {x:.2f} " + " ".join(f"{p[:5]}={vals[p]:.3f}" for p in S) + "  top=" + ranking(vals)[0])

    print("\nOne-at-a-time stability of the top rank (others rescaled):")
    for d, n in zip(DIMS, NAMES):
        top, lo, hi = stability_interval(d)
        print(f"  {n:17s} base {W[d]:.2f}: {top} stays first for w in [{lo:.3f}, {hi:.3f}]")

    print("\nScenario weight profiles:")
    scen = {
        "Sovereign-data (Sov 0.30, E 0.00)": {**W, "Sov": .30, "E": .00},
        "Equal weights": {d: 1 / 7 for d in DIMS},
    }
    for name, w in scen.items():
        vals = {p: csi(S[p], w) for p in S}
        print(f"  {name}: " + ", ".join(f"{p} {vals[p]:.2f}" for p in ranking(vals)))

    print("\nAlternative aggregation methods (Table 2A weights):")
    r_wsm = ranking(base)
    for name, f in [("TOPSIS", topsis), ("WPM", wpm)]:
        vals = f(W)
        r = ranking(vals)
        print(f"  {name}: " + ", ".join(f"{p} {vals[p]:.3f}" for p in r),
              f" Kendall tau vs WSM = {kendall_tau(r_wsm, r):.2f}")
