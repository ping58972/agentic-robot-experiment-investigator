"""Evidence tools and diagnosis for synthetic robot get-up rollouts."""
import csv
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from agent_runtime import Lab, Tool, ToolError, main, refs, text

ROOT = Path(__file__).resolve().parent
CASES = json.loads((ROOT / "fixtures/cases.json").read_text())
RUNS = ("baseline", "candidate")
EPISODES = ("episode-1", "episode-2", "episode-3")
VERDICTS = ("knee_saturation", "hip_saturation", "ambiguous", "truncated", "unexplained", "stable")


def csv_fixture(profile, variation, run):
    rows = []
    for episode in EPISODES:
        failed = run == "candidate" and profile != "stable" and episode != EPISODES[0]
        missing = profile == "truncated" and run == "candidate" and episode == EPISODES[2]
        for timestamp in range(4 if not missing else 2):
            for joint in ("hip", "knee"):
                hits_limit = failed and 1 <= timestamp <= 2 and profile in (joint + "_saturation", "ambiguous")
                torque = (1 if joint == "hip" else -1) * (55 + variation if hits_limit else 14 + timestamp + variation)
                rows.append({"episode": episode, "time_s": timestamp, "stood": str(not failed and timestamp >= 2).lower(),
                             "joint": joint, "torque_nm": torque, "limit_nm": 50})
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return rows, stream.getvalue()


class RunEvidence:
    def __init__(self, item, analyzer):
        self.items = {name: csv_fixture(item["profile"], item["variation"], name) for name in RUNS}
        self.analyzer = analyzer
        self.cache = {}
        self.read = set()
        self.opened_episodes = {}

    def list_runs(self):
        return {"runs": list(RUNS), "episodes_per_run": list(EPISODES), "expected_rows_per_episode": 8}

    def analyze_run(self, run_id):
        if run_id not in self.cache:
            with TemporaryDirectory(prefix="rollout-evidence-") as temp:
                path = Path(temp) / "rollout.csv"
                path.write_text(self.items[run_id][1], encoding="utf-8")
                command = subprocess.run([self.analyzer, str(path)], capture_output=True, text=True, timeout=10)
                if command.returncode:
                    raise ToolError("The Rust analyzer failed. Check the local analyzer binary.")
                raw = json.loads(command.stdout)[0]["report"]
            row_counts = {episode: sum(row["episode"] == episode for row in self.items[run_id][0]) for episode in EPISODES}
            self.cache[run_id] = {
                "ref": run_id, "successes": raw["successes"], "episodes": raw["episodes"],
                "mean_seconds_to_stand": raw["mean_seconds_to_stand"],
                "incomplete_episodes": [key for key, count in row_counts.items() if count != 8],
                "failed_at_limit": {joint: stats["failed_at_limit"] for joint, stats in raw["joints"].items()},
            }
        self.read.add(run_id)
        return self.cache[run_id]

    def inspect_episode(self, run_id, episode):
        reference = f"{run_id}/{episode}"
        rows = [row for row in self.items[run_id][0] if row["episode"] == episode]
        compact = [[row["time_s"], row["joint"], row["torque_nm"], row["stood"]] for row in rows]
        self.read.add(reference)
        self.opened_episodes[reference] = (len(rows) != 8, not any(row["stood"] == "true" for row in rows))
        return {"ref": reference, "expected_rows": 8, "observed_rows": len(rows), "limit_nm": 50,
                "columns": ["time_s", "joint", "torque_nm", "stood"], "samples": compact}

    def required_episode_refs(self):
        candidate = self.cache["candidate"]
        candidate_refs = {ref: details for ref, details in self.opened_episodes.items() if ref.startswith("candidate/")}
        if candidate["incomplete_episodes"]:
            return {ref for ref, (truncated, _) in candidate_refs.items() if truncated}
        if candidate["successes"] < self.cache["baseline"]["successes"]:
            return {ref for ref, (_, failed) in candidate_refs.items() if failed}
        return {"candidate"}

    def finish(self, verdict, evidence, rationale):
        if not set(RUNS).issubset(self.read):
            raise ToolError("Analyze both run summaries before finishing.")
        if not set(evidence).issubset(self.read):
            raise ToolError("Cite only references returned by analyze_run or inspect_episode.")
        if not self.required_episode_refs().intersection(evidence):
            raise ToolError("Choose the exact candidate episode citation exposed in the finish action.")
        refs_to_publish = list(dict.fromkeys([*RUNS, *evidence]))
        return {"verdict": verdict, "evidence": refs_to_publish, "rationale": rationale}

    def available(self, session):
        if not session.trace:
            return {"list_runs": {}}
        missing = set(RUNS) - self.cache.keys()
        if missing:
            return {"analyze_run": {"run_id": missing}}
        chosen_refs = self.required_episode_refs()
        if chosen_refs:
            return {"finish": {"evidence": chosen_refs}}
        remaining = {episode for episode in EPISODES if f"candidate/{episode}" not in self.read}
        incomplete = set(self.cache["candidate"]["incomplete_episodes"])
        return {"inspect_episode": {"run_id": ["candidate"], "episode": incomplete or remaining}}

    def packet(self):
        return {
            "summaries": [self.analyze_run(run) for run in RUNS],
            "candidate_episodes": [self.inspect_episode("candidate", episode) for episode in EPISODES],
        }


def reference(session):
    session.require("list_runs")
    baseline = session.require("analyze_run", run_id="baseline")
    candidate = session.require("analyze_run", run_id="candidate")
    evidence = [baseline["ref"], candidate["ref"]]
    hits = candidate["failed_at_limit"]
    if candidate["incomplete_episodes"]:
        verdict = "truncated"
        episode = candidate["incomplete_episodes"][0]
    elif candidate["successes"] >= baseline["successes"]:
        verdict, episode = "stable", None
    elif hits["hip"] == hits["knee"]:
        verdict, episode = ("ambiguous" if hits["hip"] else "unexplained"), EPISODES[1]
    else:
        verdict = max(hits, key=hits.get) + "_saturation"
        episode = EPISODES[1]
    if episode:
        evidence.append(session.require("inspect_episode", run_id="candidate", episode=episode)["ref"])
    session.require("finish", verdict=verdict, evidence=evidence,
                    rationale=f"Compared both summaries. Failed-episode saturation counts were {hits}.")


def make_case(identifier, config):
    item = CASES[identifier]
    source = RunEvidence(item, config.analyzer)
    expected = item["profile"]

    def score(answer):
        answer = answer or {}
        refs_used = answer.get("evidence", [])
        evidence_ok = isinstance(refs_used, list) and all(isinstance(ref, str) for ref in refs_used)
        if evidence_ok:
            required = {"baseline", "candidate"}
            allowed = required | {f"candidate/{episode}" for episode in EPISODES}
            evidence_ok = required.issubset(refs_used) and set(refs_used).issubset(allowed)
            if expected == "truncated":
                evidence_ok &= "candidate/episode-3" in refs_used
            elif expected != "stable":
                evidence_ok &= any(f"candidate/{episode}" in refs_used for episode in EPISODES[1:])
        verdict_ok = answer.get("verdict") == expected
        return {"pass": verdict_ok and evidence_ok, "verdict_ok": verdict_ok,
                "evidence_ok": evidence_ok, "expected_verdict": expected}

    return Lab(
        task="Diagnose the candidate get-up experiment relative to baseline. Explain the result with evidence.",
        instructions=(
            "Call list_runs, then analyze both runs. Prioritize truncated if any candidate episode lacks rows. "
            "If success count did not drop, use stable. Otherwise compare failed_at_limit counts: larger joint "
            "means hip_saturation or knee_saturation. If hip=4 and knee=4, choose ambiguous. Two zeros "
            "mean unexplained. Use the exact candidate citation offered by finish. The host adds both summaries to the receipt. "
            "When inspecting episodes for a failed run, use episode-2 or episode-3 unless other evidence identifies a different episode."
        ),
        tools=[
            Tool("list_runs", "List the available runs and episode IDs.", {}, source.list_runs),
            Tool("analyze_run", "Run the pinned Rust CLI and return a summary and citation.", {"run_id": text(RUNS)}, source.analyze_run),
            Tool("inspect_episode", "Inspect one episode's rows and return its citation.",
                 {"run_id": text(RUNS), "episode": text(EPISODES)}, source.inspect_episode),
        ],
        finish=Tool("finish", "Return a grounded diagnosis.", {"verdict": text(VERDICTS), "evidence": refs(), "rationale": text()}, source.finish),
        reference=reference, score=score, baseline_packet=source.packet, available=source.available,
        baseline_instructions=("Prioritize truncated if a candidate capture is incomplete, then stable if success count "
                               "did not drop. Otherwise a larger failed_at_limit count points to the named joint; equal positive "
                               "counts mean ambiguous, and two zeros mean unexplained. Cite baseline and candidate summaries, "
                               "plus a failed candidate episode when not stable, or the incomplete episode for truncated."),
    )


make_case.has_baseline = True

if __name__ == "__main__":
    main(make_case, list(CASES), ["r02", "r03", "r04", "r06"], "Robot Experiment Investigator",
         lambda parser: parser.add_argument("--analyzer", default="rust-rollout-analyzer"))
