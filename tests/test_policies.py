"""The running averages behind the adaptive policies."""

import unittest

from facp.policies import CheckFreq, FailureAware, Measured, from_spec


def measured_after(stalls: list[float]) -> Measured:
    m = Measured()
    m.update("step_clean", 4.43)
    m.update("write", 59.0)
    for s in stalls:
        m.update("stall", s)
    return m


class FirstStall(unittest.TestCase):
    def test_first_stall_is_dropped(self):
        # the slow first save must not seed the average
        m = measured_after([4.9, 0.75])
        self.assertAlmostEqual(m.stall, 0.75)

    def test_checkfreq_settles_after_second_save(self):
        # measured on the T4: one slow first save, then 0.75 s
        policy = CheckFreq(0.01)
        self.assertEqual(policy.interval_steps(measured_after([4.9])), policy.first_steps)
        self.assertLessEqual(policy.interval_steps(measured_after([4.9, 0.75])), 18)

    def test_restored_state_counts(self):
        # after a restart, the averages loaded from the checkpoint are used
        m = Measured()
        m.load({"step_clean": 4.43, "write": 59.0, "stall": 0.75})
        self.assertTrue(m.ready())


class Week14Variants(unittest.TestCase):
    def test_specs_parse(self):
        self.assertEqual(from_spec("failure-aware-noslow:900").name, "failure-aware-noslow-900")
        self.assertEqual(from_spec("failure-aware-guard:900").restore_guard_steps, FailureAware.GUARD_STEPS)
        self.assertEqual(from_spec("failure-aware:900").restore_guard_steps, 0)

    def test_noslow_ignores_slowdown(self):
        m = Measured()
        m.load({"step_clean": 4.43, "step_writing": 4.43 * 1.12, "write": 59.0, "stall": 0.75})
        plain = FailureAware(900).interval_steps(m)
        noslow = FailureAware(900, variant="noslow").interval_steps(m)
        self.assertGreater(plain, noslow)
        m.step_writing = 4.43
        self.assertEqual(FailureAware(900).interval_steps(m), noslow)

    def test_guard_keeps_pre_failure_steps(self):
        # fast steps right after a restore must not move the estimates
        m = Measured(guard_steps=30)
        m.load({"step_clean": 4.43, "step_writing": 4.47, "write": 59.0, "stall": 0.75})
        for _ in range(30):
            m.update("step_clean", 3.9)
        self.assertAlmostEqual(m.step_clean, 4.43)
        m.update("step_clean", 4.40)
        self.assertLess(m.step_clean, 4.43)

    def test_no_guard_by_default(self):
        m = Measured()
        m.load({"step_clean": 4.43, "write": 59.0, "stall": 0.75})
        m.update("step_clean", 3.9)
        self.assertLess(m.step_clean, 4.43)


if __name__ == "__main__":
    unittest.main()
