import unittest

from agent_runtime import Session, Tool, ToolError, local_endpoint, refs, text


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.observed = []
        record = Tool("record", "Record an allowed label.", {"label": text(["ok"])}, self.record)
        finish = Tool("finish", "Finish with a reference.", {"evidence": refs()}, lambda evidence: {"evidence": evidence})
        self.session = Session([record], finish, budget=3)

    def record(self, label):
        self.observed.append(label)
        return {"label": label}

    def test_validates_before_dispatch_and_enforces_budget(self):
        for name, args in [("not_registered", {}), ("record", {"label": "outside"}), ("record", {"label": "ok", "extra": 1})]:
            self.assertIn("error", self.session.dispatch(name, args))
        self.assertEqual(self.observed, [])
        self.assertEqual(len(self.session.trace), 3)
        with self.assertRaises(ToolError):
            self.session.dispatch("record", {"label": "ok"})

    def test_finish_validates_array_and_prevents_further_effects(self):
        self.assertIn("error", self.session.dispatch("finish", {"evidence": ["x", "x"]}))
        self.assertEqual(self.session.require("finish", evidence=["x"]), {"evidence": ["x"]})
        with self.assertRaises(ToolError):
            self.session.dispatch("record", {"label": "ok"})
        self.assertEqual(self.observed, [])

    def test_model_endpoint_requires_http_loopback(self):
        self.assertEqual(local_endpoint("http://127.0.0.1:8787/v1"), "http://127.0.0.1:8787/v1/chat/completions")
        for url in ["https://example.com/v1", "http://127.0.0.1@example.com/v1",
                    "http://127.0.0.1/v1?query=1", "http://192.168.1.2/v1"]:
            with self.assertRaises(ValueError):
                local_endpoint(url)
