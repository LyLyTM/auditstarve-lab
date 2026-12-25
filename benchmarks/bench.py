"""Benchmark tables for auditstarve-lab (exact Fractions throughout).

Run:  python3 -m benchmarks.bench
"""

import random
import time
from fractions import Fraction as F

from auditstarve.core import (
    adaptive_expected,
    all_allocations,
    best_mixture_for_floor,
    constrained_lp,
    density,
    expected_caught,
    lr_allocation,
    lp_worst_overall_floor,
    maximin_lp,
    mixture_allocation,
    overall_recall,
    pareto_frontier,
    pop_size,
    random_recall,
    ranking_flip_probability,
    recalls,
    score_allocation_tieavg,
    starvation_report,
    starvation_slopes,
    type_totals,
    worst_recall,
)

SEVERE = [(10, 90, 0), (90, 10, 0), (1700, 0, 100)]
MILD = [(10, 90, 0), (90, 10, 0), (300, 0, 100)]
JOINT = [(20, 10, 10), (80, 90, 0), (80, 0, 90), (820, 0, 0)]


def dec(x):
    return f"{float(x):.4f}"


def table1():
    print("== 1. Severe starvation curve (LR vs random) ==")
    print("budget  alloc          recallA  recallB  overall  random")
    for b in [10, 50, 100, 200, 500, 1000, 1500, 1900]:
        r = starvation_report(SEVERE, b)
        print(
            f"{b:6d}  {str(r['allocation']):14s} {dec(r['recalls'][0])}   "
            f"{dec(r['recalls'][1])}   {dec(r['overall'])}   {dec(r['random'])}"
        )
    bad = sum(
        1
        for b in range(1, pop_size(SEVERE))
        if recalls(SEVERE, lr_allocation(SEVERE, b))[1] >= random_recall(SEVERE, b)
    )
    print(f"budgets where B >= random (interior): {bad} / {pop_size(SEVERE) - 1}")
    print("slopes of (recallB - random):",
          [(s, str(v)) for s, v in starvation_slopes(SEVERE, 1)])


def table2():
    print("\n== 2. Dilution threshold: clean count c in the B stratum ==")
    for c in [100, 300, 899, 900, 1700, 5000]:
        pop = [(10, 90, 0), (90, 10, 0), (c, 0, 100)]
        starved_all = all(
            recalls(pop, lr_allocation(pop, b))[1] < random_recall(pop, b)
            for b in range(1, pop_size(pop))
        )
        r = starvation_report(pop, 200)
        print(
            f"c={c:5d} densityB={dec(density(pop, 2))} starved_all_budgets="
            f"{starved_all} recallB@200={dec(r['recalls'][1])} random={dec(r['random'])}"
        )


def table3():
    print("\n== 3. LR optimality census (vs exhaustive allocations) ==")
    rng = random.Random(11)
    checked = 0
    for _ in range(200):
        pop = []
        for _s in range(3):
            n = rng.randint(2, 6)
            a = rng.randint(0, n)
            b = rng.randint(0, n - a)
            pop.append((n - a - b, a, b))
        if sum(type_totals(pop)) == 0:
            continue
        for budget in range(pop_size(pop) + 1):
            best = max(overall_recall(pop, x) for x in all_allocations(pop, budget))
            assert overall_recall(pop, lr_allocation(pop, budget)) == best
            checked += 1
    print(f"(population, budget) pairs where LR == exhaustive optimum: {checked}")


def table4():
    print("\n== 4. Complementary monitors (joint strata, budget 200, random=1/6) ==")
    policies = [
        ("monitor1 only", [2, 2, 0, 0]),
        ("monitor2 only", [2, 0, 2, 0]),
        ("sum of scores", [4, 2, 2, 0]),
        ("max of scores", [2, 2, 2, 0]),
        ("joint LR density", [density(JOINT, s) for s in range(4)]),
    ]
    for name, scores in policies:
        x = score_allocation_tieavg(JOINT, 200, scores)
        r = recalls(JOINT, x)
        print(f"{name:18s} recallA={dec(r[0])} recallB={dec(r[1])} "
              f"overall={dec(overall_recall(JOINT, x))}")
    x = lr_allocation(JOINT, 200)
    r = recalls(JOINT, x)
    print(f"{'joint LR index-tie':18s} recallA={dec(r[0])} recallB={dec(r[1])} "
          f"overall={dec(overall_recall(JOINT, x))}  <- tie-breaking starves B")


def table5():
    print("\n== 5. Repair moves starvation; dominated worker ==")
    informed = [(10, 0, 90), (90, 0, 10), (1700, 100, 0)]
    for name, pop in [("judge blind to B", SEVERE), ("informed on B, blind to A", informed)]:
        r = starvation_report(pop, 200)
        print(f"{name:28s} recalls={[dec(v) for v in r['recalls']]} starved={r['starved']}")
    dom = [(100, 800, 0), (400, 100, 100), (500, 0, 0)]
    for b in [200, 500, 900]:
        r = starvation_report(dom, b)
        print(f"dominated A:B=9:1 budget={b:4d} recallA={dec(r['recalls'][0])} "
              f"recallB={dec(r['recalls'][1])} overall={dec(r['overall'])} random={dec(r['random'])}")


def table6():
    print("\n== 6. Lambda-mixtures (severe, budget 200) ==")
    for lam in [F(0), F(1, 4), F(1, 2), F(3, 4), F(9, 10), F(1)]:
        x = mixture_allocation(SEVERE, 200, lam)
        print(f"lambda={str(lam):5s} overall={dec(overall_recall(SEVERE, x))} "
              f"worst={dec(worst_recall(SEVERE, x))}")


def table7():
    print("\n== 7. Robust LP vs best mixture ==")
    for name, pop in [("severe", SEVERE), ("mild", MILD)]:
        floor = random_recall(pop, 200)
        overall, x = constrained_lp(pop, 200, floor)
        lam, mix_overall, _ = best_mixture_for_floor(pop, 200, floor)
        t, _ = maximin_lp(pop, 200)
        print(f"{name}: floor=random={dec(floor)} LP overall={dec(overall)} "
              f"(x={[str(v) for v in x]}) best-mixture overall={dec(mix_overall)} "
              f"(lambda={lam}) maximin t={dec(t)}")
        o_lr = overall_recall(pop, lr_allocation(pop, 200))
        for delta in [F(1, 20), F(1, 10)]:
            of = o_lr - delta
            t2, _ = lp_worst_overall_floor(pop, 200, of)
            lam2 = (of - floor) / (o_lr - floor)
            mix_worst = worst_recall(pop, mixture_allocation(pop, 200, lam2))
            print(f"   sacrifice {delta} overall: LP worst={dec(t2)} "
                  f"mixture worst={dec(mix_worst)} ratio={dec(t2 / mix_worst)}")


def table8():
    print("\n== 8. Integer Pareto frontier (severe, budget 200) ==")
    frontier = pareto_frontier(SEVERE, 200)
    print(f"frontier points: {len(frontier)}")
    step = max(1, len(frontier) // 8)
    for o, w, x in frontier[::step]:
        print(f"overall={dec(o)} worst={dec(w)} alloc={x}")
    o, w, x = frontier[-1]
    print(f"overall={dec(o)} worst={dec(w)} alloc={x}  <- LR end")


def table9():
    print("\n== 9. Adaptive sequential auditing + calibration noise ==")
    small = [(2, 3, 0), (3, 0, 2), (5, 0, 0)]
    for b in [3, 4, 5]:
        greedy, g_total = adaptive_expected(small, b, "greedy_density")
        optimal, o_total = adaptive_expected(small, b, "optimal_overall")
        fixed = expected_caught(small, lr_allocation(small, b))
        print(f"budget={b} fixedLR caught={dec(sum(fixed))} greedy-adaptive="
              f"{dec(g_total)} optimal-adaptive={dec(o_total)} "
              f"recallB greedy={dec(greedy[1] / 2)} random={dec(F(b, 15))}")
    for m in [5, 10, 20, 50]:
        flip, tie = ranking_flip_probability(100, 55, 100, 45, m)
        print(f"calibration sample m={m:2d}/stratum: P(order flip)={dec(flip)} "
              f"P(tie)={dec(tie)}  (true densities 0.55 vs 0.45)")


def table10():
    print("\n== 10. Census: concentration alignment decides starvation ==")
    for mode in ["anti", "neutral", "aligned"]:
        rng = random.Random(7)
        starved = severe_ct = tot = 0
        hide = F(0)
        for _ in range(400):
            prof_a = [F(7, 10), F(3, 10), F(1, 10), F(1, 20)]
            prof_b = list(reversed(prof_a)) if mode == "anti" else prof_a[:]
            if mode == "neutral":
                rng.shuffle(prof_b)
            pop = []
            for s in range(4):
                n = rng.choice([50, 100, 100, 200])
                a = int(n * prof_a[s])
                b = int(n * prof_b[s])
                if a + b > n:
                    b = n - a
                pop.append((n - a - b, a, b))
            if 0 in type_totals(pop):
                continue
            budget = pop_size(pop) // 5
            r = starvation_report(pop, budget)
            tot += 1
            starved += bool(r["starved"])
            severe_ct += r["worst"] < r["random"] / 2
            hide += r["overall"] - r["worst"]
        print(f"{mode:8s} pops={tot} starved={starved} severe(<random/2)="
              f"{severe_ct} mean(overall-worst)={dec(hide / tot)}")


def main():
    start = time.time()
    for fn in [table1, table2, table3, table4, table5,
               table6, table7, table8, table9, table10]:
        fn()
    print(f"\nall tables in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
