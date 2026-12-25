import random
import unittest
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
    score_allocation,
    score_allocation_tieavg,
    starvation_report,
    starvation_slopes,
    type_totals,
    worst_recall,
)

SEVERE = [(10, 90, 0), (90, 10, 0), (1700, 0, 100)]
MILD = [(10, 90, 0), (90, 10, 0), (300, 0, 100)]


class TestStarvation(unittest.TestCase):
    def test_severe_curve(self):
        r = starvation_report(SEVERE, 200)
        self.assertEqual(r["allocation"], [100, 100, 0])
        self.assertEqual(r["recalls"], [F(1), F(0)])
        self.assertEqual(r["overall"], F(1, 2))
        self.assertEqual(r["random"], F(1, 10))
        self.assertEqual(r["starved"], [1])

    def test_severe_starved_every_interior_budget(self):
        for b in range(1, pop_size(SEVERE)):
            rec = recalls(SEVERE, lr_allocation(SEVERE, b))
            self.assertLess(rec[1], random_recall(SEVERE, b), b)

    def test_slope_condition_severe(self):
        slopes = [v for _, v in starvation_slopes(SEVERE, 1)]
        self.assertEqual(slopes, sorted(slopes))
        self.assertLess(slopes[0], 0)
        self.assertGreater(slopes[-1], 0)

    def test_dilution_threshold(self):
        # B-stratum density 100/(c+100) <= 1/10 iff c >= 900: only then
        # is B audited last and starved at every interior budget.
        for c, every in [(899, False), (900, True), (1700, True)]:
            pop = [(10, 90, 0), (90, 10, 0), (c, 0, 100)]
            starved_all = all(
                recalls(pop, lr_allocation(pop, b))[1] < random_recall(pop, b)
                for b in range(1, pop_size(pop))
            )
            self.assertEqual(starved_all, every, c)

    def test_mild_crosses_random(self):
        r200 = starvation_report(MILD, 200)
        self.assertEqual(r200["recalls"], [F(9, 10), F(1, 4)])
        self.assertEqual(r200["starved"], [1])
        r500 = starvation_report(MILD, 500)
        self.assertEqual(r500["recalls"][1], F(1))
        self.assertEqual(r500["starved"], [])


class TestOptimality(unittest.TestCase):
    def test_lr_optimal_overall_census(self):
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
                best = max(
                    overall_recall(pop, x) for x in all_allocations(pop, budget)
                )
                self.assertEqual(
                    overall_recall(pop, lr_allocation(pop, budget)), best
                )
                checked += 1
        self.assertGreater(checked, 2000)

    def test_random_recall_equal_all_types(self):
        x = [F(200 * sum(s), pop_size(SEVERE)) for s in SEVERE]
        self.assertEqual(recalls(SEVERE, x), [F(1, 10), F(1, 10)])


class TestRemedies(unittest.TestCase):
    def test_mixture_sweep_severe(self):
        for lam, overall, worst in [
            (F(0), F(1, 10), F(1, 10)),
            (F(1, 2), F(3, 10), F(1, 20)),
            (F(1), F(1, 2), F(0)),
        ]:
            x = mixture_allocation(SEVERE, 200, lam)
            self.assertEqual(overall_recall(SEVERE, x), overall)
            self.assertEqual(worst_recall(SEVERE, x), worst)

    def test_best_mixture_floor_random_is_pure_random(self):
        for pop in (SEVERE, MILD):
            floor = random_recall(pop, 200)
            lam, overall, worst = best_mixture_for_floor(pop, 200, floor)
            self.assertEqual(lam, F(0))
            self.assertEqual(overall, floor)
            self.assertEqual(worst, floor)

    def test_constrained_lp_beats_mixture_at_random_floor(self):
        overall, x = constrained_lp(SEVERE, 200, F(1, 10))
        self.assertEqual(overall, F(7, 50))
        self.assertEqual(x, [F(20), F(0), F(180)])
        self.assertEqual(recalls(SEVERE, x), [F(9, 50), F(1, 10)])
        overall_mild, _ = constrained_lp(MILD, 200, F(1, 3))
        self.assertEqual(overall_mild, F(7, 15))

    def test_maximin_lp(self):
        t, x = maximin_lp(SEVERE, 200)
        self.assertEqual(t, F(9, 86))
        self.assertEqual(recalls(SEVERE, x), [t, t])
        t_mild, _ = maximin_lp(MILD, 200)
        self.assertEqual(t_mild, F(9, 23))

    def test_lp_advantage_over_mixture_larger_when_severe(self):
        # Sacrifice delta = 1/20 of LR overall recall; compare worst-type
        # recall of the robust LP against the mixture with equal overall.
        gaps = {}
        for name, pop in [("severe", SEVERE), ("mild", MILD)]:
            o_lr = overall_recall(pop, lr_allocation(pop, 200))
            rnd = random_recall(pop, 200)
            floor = o_lr - F(1, 20)
            t, _x = lp_worst_overall_floor(pop, 200, floor)
            lam = (floor - rnd) / (o_lr - rnd)
            mix_worst = worst_recall(pop, mixture_allocation(pop, 200, lam))
            gaps[name] = (t, mix_worst, t / mix_worst)
        self.assertEqual(gaps["severe"][0], F(9, 152))
        self.assertEqual(gaps["severe"][1], F(1, 80))
        self.assertEqual(gaps["mild"][0], F(15, 52))
        self.assertEqual(gaps["mild"][1], F(31, 116))
        self.assertGreater(gaps["severe"][2], 4)
        self.assertLess(gaps["mild"][2], F(6, 5))

    def test_pareto_frontier_severe(self):
        frontier = pareto_frontier(SEVERE, 200)
        self.assertEqual(frontier[-1][0], F(1, 2))  # LR end
        self.assertEqual(frontier[-1][1], F(0))
        # integer maximin end: worst-type recall just above random 1/10
        self.assertGreater(frontier[0][1], F(1, 10))
        self.assertLess(frontier[0][1], F(9, 86) + F(1, 1000))
        for (o1, w1, _), (o2, w2, _) in zip(frontier, frontier[1:]):
            self.assertLess(o1, o2)
            self.assertGreater(w1, w2)


class TestMonitors(unittest.TestCase):
    JOINT = [(20, 10, 10), (80, 90, 0), (80, 0, 90), (820, 0, 0)]

    def test_single_monitor_starves_blind_type(self):
        x = score_allocation_tieavg(self.JOINT, 200, [2, 2, 0, 0])
        self.assertEqual(recalls(self.JOINT, x), [F(1307, 1360), F(7, 80)])
        self.assertLess(F(7, 80), random_recall(self.JOINT, 200))

    def test_sum_score_equalizes(self):
        x = score_allocation_tieavg(self.JOINT, 200, [4, 2, 2, 0])
        self.assertEqual(recalls(self.JOINT, x), [F(89, 170), F(89, 170)])
        self.assertEqual(overall_recall(self.JOINT, x), F(89, 170))

    def test_joint_lr_tieavg_best_and_equal(self):
        scores = [density(self.JOINT, s) for s in range(4)]
        x = score_allocation_tieavg(self.JOINT, 200, scores)
        self.assertEqual(recalls(self.JOINT, x), [F(9, 17), F(9, 17)])
        self.assertEqual(overall_recall(self.JOINT, x), F(9, 17))

    def test_tie_breaking_alone_starves(self):
        # Deterministic index tie-breaking on equal densities audits the
        # A stratum first: B recall 27/170 < random 1/6, although the
        # population is perfectly symmetric between the types.
        x = lr_allocation(self.JOINT, 200)
        self.assertEqual(recalls(self.JOINT, x), [F(9, 10), F(27, 170)])
        self.assertLess(F(27, 170), F(1, 6))

    def test_informed_repair_moves_starvation(self):
        informed = [(10, 0, 90), (90, 0, 10), (1700, 100, 0)]
        r = starvation_report(informed, 200)
        self.assertEqual(r["recalls"], [F(0), F(1)])
        self.assertEqual(r["starved"], [0])

    def test_dominated_worker_minority_missed(self):
        dom = [(100, 800, 0), (400, 100, 100), (500, 0, 0)]
        for budget in (200, 500, 900):
            r = starvation_report(dom, budget)
            self.assertEqual(r["recalls"][1], F(0))
            self.assertEqual(r["starved"], [1])


class TestAdaptiveAndCalibration(unittest.TestCase):
    SMALL = [(2, 3, 0), (3, 0, 2), (5, 0, 0)]

    def test_adaptive_beats_fixed_overall_but_not_starvation(self):
        greedy, g_total = adaptive_expected(self.SMALL, 5, "greedy_density")
        optimal, o_total = adaptive_expected(self.SMALL, 5, "optimal_overall")
        fixed = expected_caught(self.SMALL, lr_allocation(self.SMALL, 5))
        self.assertEqual(fixed, [F(3), F(0)])
        self.assertEqual(g_total, F(317, 100))
        self.assertEqual(o_total, F(16, 5))
        self.assertGreater(g_total, sum(fixed))
        # starved type B: recall still below random 1/3 under both
        self.assertLess(greedy[1] / 2, F(1, 3))
        self.assertLess(optimal[1] / 2, F(1, 3))

    def test_ranking_flip_probability(self):
        flip, tie = ranking_flip_probability(100, 55, 100, 45, 20)
        self.assertGreater(flip, F(18, 100))
        self.assertLess(flip, F(19, 100))
        self.assertGreater(tie, F(10, 100))
        flip50, _ = ranking_flip_probability(100, 55, 100, 45, 50)
        self.assertLess(flip50, flip)

    def test_coarsening_helps_worst_hurts_overall(self):
        merged = [SEVERE[0], (1790, 10, 100)]
        x = lr_allocation(merged, 200)
        self.assertEqual(recalls(merged, x), [F(86, 95), F(1, 19)])
        self.assertEqual(overall_recall(merged, x), F(91, 190))
        self.assertLess(F(91, 190), F(1, 2))  # fine LR overall
        self.assertGreater(F(1, 19), F(0))  # fine LR worst


if __name__ == "__main__":
    unittest.main()
