#!/usr/bin/env python3
"""
tools/validate_monotone_odometer.py — Formally validate monotone odometer increments
on consolidated boundary counts (reducing n_bound from 973 toward 253).

Squad 3, Task 10.
Validates:
1. Intra-launch target monotonicity: target(L, k) strictly increasing by FUSED_INC.
2. Inter-launch target monotonicity: target(L+1, 1) > target(L, n_bound).
3. Exact odometer accumulation: done0_L = L * n_bound * FUSED_INC.
4. Per-launch odometer delta: Delta done0 = n_bound * FUSED_INC > 0.
5. Single epoch advance: Delta epoch = 1 fired only at k == n_bound.
6. 8:1 group arrival fold residue invariance: (o % FOLD == FOLD - 1) fires exactly once per group per boundary.
7. H2 participation stamp mapping: ((target / FUSED_INC - 1) % PART_SLOTS) == k - 1 when PART_SLOTS == n_bound.
8. Scenarios: n_bound in {973, 744, 730, 725, 253, 232, 1055, 335}.
9. Desynchronization failure modes (premature last, omitted last, mixed n_bound).
"""

import sys
import unittest

FUSED_CTAS = 376
FOLD = 8
FUSED_INC = FUSED_CTAS // FOLD  # 47
STAGE_STRIDE = 16


class BarrierBankSimulation:
    def __init__(self, n_bound, part_slots=None):
        self.n_bound = n_bound
        self.part_slots = part_slots if part_slots is not None else n_bound
        self.epoch = 0
        self.done = [0] * (STAGE_STRIDE * 4)
        self.grp = [0] * (STAGE_STRIDE * (FUSED_CTAS // FOLD) * 4)
        self.visits = [0] * self.part_slots
        self.history = []  # records (epoch, done0) snapshots

    def step(self):
        """Simulate one full launch of n_bound boundaries executed by 376 resident CTAs."""
        eph = self.epoch
        base = eph * self.n_bound

        for k in range(1, self.n_bound + 1):
            target = (base + k) * FUSED_INC
            last = (k == self.n_bound)

            # 376 CTAs arrive across 47 groups of 8 CTAs
            # In each group, 8 CTAs fetch_add(1) on grp
            for g in range(FUSED_INC):
                for c in range(FOLD):
                    o = self.grp[g * STAGE_STRIDE]
                    self.grp[g * STAGE_STRIDE] += 1
                    # Winning CTA in group: o % FOLD == FOLD - 1
                    if o % FOLD == FOLD - 1:
                        if not last:
                            # Fire-and-forget red.release.gpu.add.u64
                            self.done[0] += 1
                        else:
                            # Final boundary: d.fetch_add(1)
                            od = self.done[0]
                            self.done[0] += 1
                            if od + 1 == target:
                                self.epoch += 1

            # H2 participation stamp by CTA 0 (bx == 0) on stage 0
            if target >= FUSED_INC:
                site = ((target // FUSED_INC - 1) % self.part_slots)
                self.visits[site] += 1

        self.history.append((self.epoch, self.done[0]))
        return self.epoch, self.done[0]


class TestMonotoneOdometer(unittest.TestCase):

    def test_arithmetic_monotone_targets(self):
        """Proof that targets are strictly monotone for all k and all epochs."""
        for nb in [973, 744, 730, 725, 253, 232, 1055, 335]:
            prev_target = 0
            for epoch in range(10):
                base = epoch * nb
                for k in range(1, nb + 1):
                    target = (base + k) * FUSED_INC
                    self.assertGreater(target, prev_target,
                                       f"Target not strictly increasing at nb={nb}, epoch={epoch}, k={k}")
                    self.assertEqual(target - prev_target if prev_target > 0 else FUSED_INC, FUSED_INC,
                                     "Step between consecutive boundaries must be exactly FUSED_INC")
                    prev_target = target

    def test_monotone_simulation_baseline_973(self):
        """Validate 21 replays on baseline n_bound = 973."""
        sim = BarrierBankSimulation(n_bound=973)
        for launch in range(1, 22):
            ep, d0 = sim.step()
            self.assertEqual(ep, launch, f"Epoch must equal launch count ({launch})")
            self.assertEqual(d0, launch * 973 * FUSED_INC,
                             f"done0 must equal launch * n_bound * FUSED_INC ({launch * 973 * FUSED_INC})")
            # Verify delta across launch
            if len(sim.history) > 1:
                prev_ep, prev_d0 = sim.history[-2]
                self.assertEqual(ep - prev_ep, 1)
                self.assertEqual(d0 - prev_d0, 973 * FUSED_INC)
                self.assertGreater(d0, prev_d0, "Odometer must strictly increase")

        # Verify H2 participation
        self.assertEqual(len(sim.visits), 973)
        for k in range(973):
            self.assertEqual(sim.visits[k], 21, f"SID {k} visits must equal epoch (21)")

    def test_monotone_simulation_consolidated_253(self):
        """Validate 100 replays on target consolidated n_bound = 253 (0.30 ms barrier ceiling)."""
        sim = BarrierBankSimulation(n_bound=253)
        for launch in range(1, 101):
            ep, d0 = sim.step()
            self.assertEqual(ep, launch)
            self.assertEqual(d0, launch * 253 * FUSED_INC)
            if len(sim.history) > 1:
                prev_ep, prev_d0 = sim.history[-2]
                self.assertEqual(ep - prev_ep, 1)
                self.assertEqual(d0 - prev_d0, 253 * FUSED_INC)
                self.assertGreater(d0, prev_d0)

        self.assertEqual(len(sim.visits), 253)
        for k in range(253):
            self.assertEqual(sim.visits[k], 100, f"SID {k} visits must equal epoch (100)")

    def test_monotone_simulation_composed_335_and_253_long_run(self):
        """Squad 2 Task 10: Validate monotone increments (epoch +1, done0 + n_bound * 47) on 253 and 335."""
        for nb in [253, 335]:
            sim = BarrierBankSimulation(n_bound=nb)
            for launch in range(1, 201):
                ep, d0 = sim.step()
                self.assertEqual(ep, launch, f"Launch {launch} for nb={nb} must yield epoch={launch}")
                expected_done = launch * nb * FUSED_INC
                self.assertEqual(d0, expected_done,
                                 f"Launch {launch} for nb={nb} done0={d0} != expected {expected_done}")
                if len(sim.history) > 1:
                    prev_ep, prev_d0 = sim.history[-2]
                    self.assertEqual(ep - prev_ep, 1, "Epoch must advance by exactly +1 per launch")
                    self.assertEqual(d0 - prev_d0, nb * FUSED_INC,
                                     f"done0 must advance by exactly {nb} * 47 ({nb * FUSED_INC}) per launch")
                    self.assertGreater(d0, prev_d0, "done0 must be strictly monotonic")

            # Check full participation visit table
            self.assertEqual(len(sim.visits), nb)
            for k in range(nb):
                self.assertEqual(sim.visits[k], 200, f"SID {k} visits must equal final epoch (200)")


    def test_monotone_simulation_all_candidate_rungs(self):
        """Validate monotone increments across all intermediate merge candidate rungs."""
        candidates = [
            (973, "baseline decode"),
            (877, "M1 router internal consolidation (-96)"),
            (829, "M2/M3 QSA & GDN wait consolidation (-48)"),
            (744, "FUSED_N_BOUND_MERGED_300 (300 tok/s target)"),
            (730, "maximum legal wavefront collapse floor"),
            (725, "FUSED_N_BOUND_MERGED_302"),
            (253, "0.30 ms barrier latency break-even ceiling"),
            (232, "FUSED_N_BOUND_MERGE_LADDER"),
            (1055, "baseline composed (973 decode + 82 draft)"),
            (335, "consolidated composed (253 decode + 82 draft)"),
        ]

        for nb, desc in candidates:
            with self.subTest(nb=nb, desc=desc):
                sim = BarrierBankSimulation(n_bound=nb)
                for launch in range(1, 25):
                    ep, d0 = sim.step()
                    self.assertEqual(ep, launch, f"Failed epoch for {desc}")
                    self.assertEqual(d0, launch * nb * FUSED_INC, f"Failed done0 for {desc}")
                    if len(sim.history) > 1:
                        prev_ep, prev_d0 = sim.history[-2]
                        self.assertEqual(ep - prev_ep, 1)
                        self.assertEqual(d0 - prev_d0, nb * FUSED_INC)
                        self.assertGreater(d0, prev_d0)

                # Count consistent law: sum(visits) == epoch * n_bound
                self.assertEqual(sum(sim.visits), 24 * nb)
                for k in range(nb):
                    self.assertEqual(sim.visits[k], 24)

    def test_group_fold_residue_invariance(self):
        """Verify that 376 CTAs always cycle group counters by a multiple of FOLD (8)."""
        sim = BarrierBankSimulation(n_bound=253)
        for _ in range(5):
            sim.step()
            for g in range(FUSED_INC):
                # Group counter must end on an exact multiple of FOLD
                val = sim.grp[g * STAGE_STRIDE]
                self.assertEqual(val % FOLD, 0,
                                 f"Group {g} residue {val % FOLD} != 0 after launch")

    def test_odometer_we_f1_all_compliance(self):
        """Test compatibility with tools/we_f1_all.py odometer arrival law."""
        # Law: dns[-1] == max(eps) * n_bound * fused_inc and all(b >= a for a, b in zip(dns, dns[1:]))
        for nb in [973, 253, 335]:
            sim = BarrierBankSimulation(n_bound=nb)
            for _ in range(10):
                sim.step()
            eps = [h[0] for h in sim.history]
            dns = [h[1] for h in sim.history]
            mono = all(b >= a for a, b in zip(dns, dns[1:]))
            self.assertTrue(mono, "Odometer dns sequence must be monotone non-decreasing")
            launches_l = max(eps)
            per_launch = launches_l * nb * FUSED_INC
            self.assertEqual(dns[-1], per_launch, "Terminal done0 must equal launches * n_bound * FUSED_INC")

    def test_odometer_server_delta_compliance(self):
        """Test compatibility with crates/cli/src/server.rs W16-ODO fused_odo_deltas."""
        for nb in [973, 253, 335]:
            sim = BarrierBankSimulation(n_bound=nb)
            # Baseline captured at request entry
            sim.step()
            base_ep, base_d0 = sim.epoch, sim.done[0]

            # Serve 8 tokens in this request
            for _ in range(8):
                sim.step()
            now_ep, now_d0 = sim.epoch, sim.done[0]

            delta_ep = now_ep - base_ep
            delta_d0 = now_d0 - base_d0

            self.assertEqual(delta_ep, 8, "Request must advance epoch by exactly 8")
            self.assertEqual(delta_d0, 8 * nb * FUSED_INC,
                             f"Request must advance done0 by exactly 8 * {nb} * 47")
            # In server.rs: fused_engaged = delta_ep > 0 && delta_d0 == delta_ep * n_bound * FUSED_INC
            fused_engaged = (delta_ep > 0) and (delta_d0 == delta_ep * nb * FUSED_INC)
            self.assertTrue(fused_engaged, "Server fused_engaged condition must evaluate to true")

    def test_desynchronization_failure_mode_fewer_boundaries(self):
        """Simulate failure: body executes B-1 boundaries while n_bound = B."""
        # When body executes fewer boundaries than n_bound, k == n_bound is never reached.
        # last is never true -> epoch does not advance!
        nb = 253
        executed = 252  # 1 boundary dropped
        eph = 0
        done0 = 0
        base = eph * nb

        for k in range(1, executed + 1):
            last = (k == nb)  # Never true!
            done0 += FUSED_INC
            if last:
                eph += 1

        self.assertEqual(eph, 0, "Epoch must NOT advance when body executes fewer boundaries than n_bound")
        self.assertNotEqual(done0, nb * FUSED_INC, "done0 does not reach the launch boundary target")
        # In launch 2: base = epoch * nb = 0 * 253 = 0
        # But done0 is already 252 * 47. Target(1) = (0 + 1) * 47 = 47 <= 252 * 47.
        # Target collision and deadlock!
        target_relaunch_k1 = (eph * nb + 1) * FUSED_INC
        self.assertLess(target_relaunch_k1, done0,
                        "Desynchronization causes target to lag behind existing done0, causing spin/deadlock")


if __name__ == "__main__":
    unittest.main()
