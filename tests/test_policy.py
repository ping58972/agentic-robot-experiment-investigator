import unittest
from investigator import RunEvidence
from agent_runtime import ToolError

class RolloutEvidenceTests(unittest.TestCase):
    def test_missing_rows_materialize_in_truncated_candidate_only(self):
        data = RunEvidence({"profile": "truncated", "variation": 0}, "unused")
        self.assertEqual(data.inspect_episode("candidate", "episode-3")["observed_rows"], 4)
        self.assertEqual(data.inspect_episode("baseline", "episode-3")["observed_rows"], 8)

    def test_finish_rejects_unread_summary_and_episode(self):
        data = RunEvidence({"profile": "stable", "variation": 0}, "unused")
        with self.assertRaises(ToolError):
            data.finish("stable", ["baseline", "candidate"], "Cites unread output")
        data.read.update({"baseline", "candidate"})
        data.cache.update({"baseline": {"successes": 3}, "candidate": {"incomplete_episodes": [], "successes": 1}})
        with self.assertRaises(ToolError):
            data.finish("hip_saturation", ["baseline", "candidate"], "Missing episode evidence")
