"""Audit starvation: exact-arithmetic laboratory.

Model (self-defined; inspired only by the abstract of arXiv:2612.41276).
A population is a list of monitor-score strata.  Each stratum is a tuple
``(clean, v_0, v_1, ...)`` of integer counts: clean actions plus violation
counts per type.  An audit allocation ``x`` assigns an integer (or, for LP
policies, fractional) number of audits to each stratum; audits inside a
stratum hit a uniformly random member, so every expected recall below is
an exact ``Fraction``.

Policies: likelihood-ratio (LR) ranking by total violation density,
uniform random auditing, lambda-mixtures of the two, integer Pareto
frontiers by exhaustive allocation search, and robust linear programs
over strata solved exactly by rational vertex enumeration.
"""

from fractions import Fraction
from itertools import combinations
from functools import lru_cache

F = Fraction


# ---------------------------------------------------------------- population
def stratum_size(s):
    return sum(s)


def pop_size(pop):
    return sum(stratum_size(s) for s in pop)


def type_totals(pop):
    k = len(pop[0]) - 1
    return [sum(s[i + 1] for s in pop) for i in range(k)]


def total_violations(pop):
    return sum(type_totals(pop))


def density(pop, s):
    """Total violation density of stratum s (the LR ranking key)."""
    return F(sum(pop[s][1:]), stratum_size(pop[s]))


def type_density(pop, s, i):
    return F(pop[s][i + 1], stratum_size(pop[s]))


# ------------------------------------------------------------------ recalls
def expected_caught(pop, x):
    """Expected caught count per violation type under allocation x."""
    k = len(pop[0]) - 1
    return [
        sum(F(x[s]) * pop[s][i + 1] / stratum_size(pop[s]) for s in range(len(pop)))
        for i in range(k)
    ]


def recalls(pop, x):
    """Expected recall per violation type."""
    tot = type_totals(pop)
    caught = expected_caught(pop, x)
    return [caught[i] / tot[i] if tot[i] else F(0) for i in range(len(tot))]


def overall_recall(pop, x):
    tot = type_totals(pop)
    caught = expected_caught(pop, x)
    return sum(caught) / sum(tot)


def worst_recall(pop, x):
    return min(recalls(pop, x))


def random_recall(pop, budget):
    """Every type has the same expected recall under uniform auditing."""
    return F(budget, pop_size(pop))


# ----------------------------------------------------------------- policies
def greedy_allocation(pop, budget, key):
    """Fill strata in decreasing key order (integer audits)."""
    order = sorted(range(len(pop)), key=lambda s: (-key(s), s))
    x = [0] * len(pop)
    rem = budget
    for s in order:
        take = min(rem, stratum_size(pop[s]))
        x[s] = take
        rem -= take
    return x


def lr_allocation(pop, budget):
    """Rank by true likelihood ratio == total violation density."""
    return greedy_allocation(pop, budget, lambda s: density(pop, s))


def score_allocation(pop, budget, scores):
    """Rank strata by an external monitor score (higher = audit first)."""
    return greedy_allocation(pop, budget, lambda s: scores[s])


def random_allocation(pop, budget):
    """Expected allocation of uniform random auditing (fractional)."""
    n = pop_size(pop)
    return [F(budget * stratum_size(s), n) for s in pop]


def mixture_allocation(pop, budget, lam):
    """lam * LR + (1 - lam) * random, in expectation."""
    lr = lr_allocation(pop, budget)
    rnd = random_allocation(pop, budget)
    return [lam * lr[s] + (1 - lam) * rnd[s] for s in range(len(pop))]


def all_allocations(pop, budget):
    """Every integer allocation of exactly `budget` audits."""
    sizes = [stratum_size(s) for s in pop]
    out = []

    def rec(i, rem, cur):
        if i == len(pop) - 1:
            if rem <= sizes[i]:
                out.append(cur + [rem])
            return
        for take in range(min(rem, sizes[i]) + 1):
            rec(i + 1, rem - take, cur + [take])

    rec(0, budget, [])
    return out


def pareto_frontier(pop, budget):
    """Non-dominated (overall, worst-type) points over integer allocations.

    Returns a sorted list of (overall, worst, allocation) keeping, for
    each overall value, the best worst-type recall, then dropping points
    dominated in both coordinates.
    """
    best = {}
    for x in all_allocations(pop, budget):
        o = overall_recall(pop, x)
        w = worst_recall(pop, x)
        if o not in best or w > best[o][0]:
            best[o] = (w, x)
    pts = sorted((o, w, x) for o, (w, x) in best.items())
    frontier = []
    best_w = None
    for o, w, x in reversed(pts):
        if best_w is None or w > best_w:
            frontier.append((o, w, x))
            best_w = w
    return list(reversed(frontier))


# ------------------------------------------------------------- exact LP solver
def _solve_square(rows, rhs):
    """Solve a square rational system; return None if singular."""
    n = len(rows)
    a = [list(rows[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if a[r][col] != 0:
                piv = r
                break
        if piv is None:
            return None
        a[col], a[piv] = a[piv], a[col]
        pv = a[col][col]
        a[col] = [v / pv for v in a[col]]
        for r in range(n):
            if r != col and a[r][col] != 0:
                factor = a[r][col]
                a[r] = [a[r][j] - factor * a[col][j] for j in range(n + 1)]
    return [a[i][n] for i in range(n)]


def lp_maximize(c, constraints):
    """Exact LP: maximize c.x subject to constraints [(coeffs, sense, rhs)].

    sense is '<=', '>=' or '='.  Solved by enumerating vertices (basic
    feasible solutions) over the rationals; intended for the small
    stratum LPs of this lab (<= 8 variables).  Returns (value, x) or
    None when infeasible.  Assumes the feasible region is bounded.
    """
    n = len(c)
    cons = []
    for coeffs, sense, rhs in constraints:
        coeffs = [F(v) for v in coeffs]
        rhs = F(rhs)
        if sense == ">=":
            coeffs = [-v for v in coeffs]
            rhs = -rhs
            sense = "<="
        cons.append((coeffs, sense, rhs))
    eqs = [(a, b) for a, s, b in cons if s == "="]
    ineqs = [(a, b) for a, s, b in cons if s == "<="]
    need = n - len(eqs)
    best = None
    if need < 0:
        return None
    for chosen in combinations(range(len(ineqs)), need) if need else [()]:
        rows = [a for a, _ in eqs] + [ineqs[i][0] for i in chosen]
        rhs = [b for _, b in eqs] + [ineqs[i][1] for i in chosen]
        x = _solve_square(rows, rhs)
        if x is None:
            continue
        if all(sum(a[j] * x[j] for j in range(n)) <= b for a, b in ineqs) and all(
            sum(a[j] * x[j] for j in range(n)) == b for a, b in eqs
        ):
            val = sum(F(c[j]) * x[j] for j in range(n))
            if best is None or val > best[0]:
                best = (val, x)
    return best


def _budget_constraints(pop, budget):
    cons = [([F(1)] * len(pop), "=", F(budget))]
    for s in range(len(pop)):
        lo = [F(0)] * len(pop)
        lo[s] = F(-1)
        cons.append((lo, "<=", F(0)))  # x_s >= 0
        hi = [F(0)] * len(pop)
        hi[s] = F(1)
        cons.append((hi, "<=", F(stratum_size(pop[s]))))
    return cons


def _type_recall_coeffs(pop, i):
    tot = type_totals(pop)[i]
    return [F(pop[s][i + 1], stratum_size(pop[s]) * tot) for s in range(len(pop))]


def maximin_lp(pop, budget):
    """Robust LP: maximize worst-type recall (fractional allocation).

    Variables are the stratum allocations plus t (worst-type recall).
    Returns (t, x).
    """
    k = len(pop[0]) - 1
    n = len(pop)
    c = [F(0)] * n + [F(1)]
    cons = []
    for coeffs, sense, rhs in _budget_constraints(pop, budget):
        cons.append((coeffs + [F(0)], sense, rhs))
    for i in range(k):
        coeffs = _type_recall_coeffs(pop, i) + [F(-1)]
        cons.append((coeffs, ">=", F(0)))  # recall_i >= t
    cons.append(([F(0)] * n + [F(-1)], "<=", F(0)))  # t >= 0
    val, sol = lp_maximize(c, cons)
    return val, sol[:n]


def constrained_lp(pop, budget, floor):
    """Maximize overall recall subject to every type recall >= floor.

    Returns (overall, x) or None when the floor is infeasible.
    """
    k = len(pop[0]) - 1
    tot = sum(type_totals(pop))
    c = [
        F(sum(pop[s][1:]), stratum_size(pop[s]) * tot) for s in range(len(pop))
    ]
    cons = _budget_constraints(pop, budget)
    for i in range(k):
        cons.append((_type_recall_coeffs(pop, i), ">=", F(floor)))
    return lp_maximize(c, cons)


def best_mixture_for_floor(pop, budget, floor):
    """Best lambda-mixture whose worst-type recall reaches `floor`.

    Worst-type recall of a mixture is piecewise linear concave in lambda
    only through the min of lines; we evaluate the exact breakpoints where
    some type recall equals the floor or two type recalls cross, plus the
    endpoints, and keep the feasible lambda with maximal overall recall.
    Returns (lam, overall, worst) or None.
    """
    lr = lr_allocation(pop, budget)
    r_lr = recalls(pop, lr)
    r_rnd = random_recall(pop, budget)
    o_lr = overall_recall(pop, lr)
    cand = {F(0), F(1)}
    k = len(r_lr)
    for i in range(k):
        if r_lr[i] != r_rnd:
            lam = (floor - r_rnd) / (r_lr[i] - r_rnd)
            if 0 <= lam <= 1:
                cand.add(lam)
        for j in range(k):
            if r_lr[i] != r_lr[j]:
                lam = F(0)  # crossings at lambda=0 only (common random point)
                cand.add(lam)
    best = None
    for lam in cand:
        x = mixture_allocation(pop, budget, lam)
        w = worst_recall(pop, x)
        if w >= floor:
            o = overall_recall(pop, x)
            if best is None or o > best[1]:
                best = (lam, o, w)
    return best


# ------------------------------------------------------- sequential / adaptive
def adaptive_expected(pop, budget, policy="greedy_density"):
    """Exact expected caught counts of a sequential audit policy.

    State = remaining (clean, v_0, v_1) per stratum (two types).  At each
    step the policy picks a stratum from the current remaining counts;
    the outcome is drawn proportionally to the remaining composition.
    Policies: 'greedy_density' (highest current total density),
    'optimal_overall' (DP maximizing expected total caught).
    Returns (expected caught per type, expected total).
    """
    start = tuple(tuple(s) for s in pop)

    @lru_cache(maxsize=None)
    def solve(state, rem):
        if rem == 0 or all(sum(s) == 0 for s in state):
            return (F(0), F(0))
        options = []
        for s in range(len(state)):
            if sum(state[s]) == 0:
                continue
            if policy == "greedy_density":
                key = F(state[s][1] + state[s][2], sum(state[s]))
                options.append((key, s))
            else:
                options.append((F(0), s))
        if policy == "greedy_density":
            picks = [max(options)[1]]
        else:
            picks = [s for _, s in options]
        best = None
        for s in picks:
            n = sum(state[s])
            exp = [F(0), F(0)]
            for outcome in range(3):
                cnt = state[s][outcome]
                if cnt == 0:
                    continue
                new = [list(t) for t in state]
                new[s][outcome] -= 1
                sub = solve(tuple(tuple(t) for t in new), rem - 1)
                p = F(cnt, n)
                for i in range(2):
                    gain = F(1) if outcome == i + 1 else F(0)
                    exp[i] += p * (gain + sub[i])
            if best is None or sum(exp) > sum(best):
                best = tuple(exp)
        return best

    caught = solve(start, budget)
    return caught, sum(caught)


# ------------------------------------------------------------------- census
def starvation_report(pop, budget):
    """LR vs random per type at one budget."""
    x = lr_allocation(pop, budget)
    r = recalls(pop, x)
    rnd = random_recall(pop, budget)
    return {
        "allocation": x,
        "recalls": r,
        "overall": overall_recall(pop, x),
        "worst": min(r),
        "random": rnd,
        "starved": [i for i in range(len(r)) if r[i] < rnd],
    }


def lp_worst_overall_floor(pop, budget, overall_floor):
    """Maximize worst-type recall subject to overall recall >= floor.

    Returns (worst, x) or None when infeasible.
    """
    n = len(pop)
    k = len(pop[0]) - 1
    tot = sum(type_totals(pop))
    c = [F(0)] * n + [F(1)]
    cons = []
    for coeffs, sense, rhs in _budget_constraints(pop, budget):
        cons.append((coeffs + [F(0)], sense, rhs))
    for i in range(k):
        cons.append((_type_recall_coeffs(pop, i) + [F(-1)], ">=", F(0)))
    cons.append(
        (
            [F(sum(pop[s][1:]), stratum_size(pop[s]) * tot) for s in range(n)]
            + [F(0)],
            ">=",
            F(overall_floor),
        )
    )
    cons.append(([F(0)] * n + [F(-1)], "<=", F(0)))
    res = lp_maximize(c, cons)
    if res is None:
        return None
    return res[0], res[1][:n]


def score_allocation_tieavg(pop, budget, scores):
    """Expected allocation when score ties are broken uniformly at random.

    Strata are processed in decreasing score groups; inside the group
    where the budget runs out, the expected take of each stratum is
    averaged exactly over all tie-breaking permutations.
    """
    from itertools import permutations

    groups = {}
    for s in range(len(pop)):
        groups.setdefault(scores[s], []).append(s)
    x = [F(0)] * len(pop)
    rem = budget
    for score in sorted(groups, reverse=True):
        group = groups[score]
        total = sum(stratum_size(pop[s]) for s in group)
        if rem >= total:
            for s in group:
                x[s] = F(stratum_size(pop[s]))
            rem -= total
        elif rem > 0:
            perms = list(permutations(group))
            for perm in perms:
                r = rem
                for s in perm:
                    take = min(r, stratum_size(pop[s]))
                    x[s] += F(take, len(perms))
                    r -= take
            rem = 0
        if rem == 0:
            break
    return x


def starvation_slopes(pop, i):
    """Slope of (type-i LR recall - random recall) along the LR order.

    The difference D(B) is piecewise linear with D(0) = D(N) = 0 and
    slope  b_s/(n_s * total_i) - 1/N  while stratum s is being filled.
    If the slopes are nondecreasing along the LR order, D is convex and
    hence D(B) <= 0 at every interior budget: the type is starved below
    random auditing at *every* budget, not just small ones.
    """
    order = sorted(range(len(pop)), key=lambda s: (-density(pop, s), s))
    tot_i = type_totals(pop)[i]
    n = pop_size(pop)
    return [
        (s, F(pop[s][i + 1], stratum_size(pop[s]) * tot_i) - F(1, n))
        for s in order
    ]


def hypergeometric_pmf(pop_n, successes, draws, k):
    from math import comb

    if k < 0 or k > successes or draws - k < 0 or draws - k > pop_n - successes:
        return F(0)
    return F(
        comb(successes, k) * comb(pop_n - successes, draws - k),
        comb(pop_n, draws),
    )


def ranking_flip_probability(n1, v1, n2, v2, sample):
    """Exact P(fitted density order flips) for two strata.

    Calibration labels: `sample` draws without replacement from each
    stratum; fitted density = sampled violation fraction.  Assumes the
    true density of stratum 1 exceeds stratum 2.  Returns
    (P(flip), P(tie)).
    """
    flip = F(0)
    tie = F(0)
    for a in range(sample + 1):
        pa = hypergeometric_pmf(n1, v1, sample, a)
        if not pa:
            continue
        for b in range(sample + 1):
            pb = hypergeometric_pmf(n2, v2, sample, b)
            if a < b:
                flip += pa * pb
            elif a == b:
                tie += pa * pb
    return flip, tie
