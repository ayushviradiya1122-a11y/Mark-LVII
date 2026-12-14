import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from actions import background_tasks
from core.tasks import agents as agent_profiles
from core.tasks import collaboration
from core.tasks.engine import TaskEngine
from core.tasks.store import TaskStore, new_id, write_json
from core.tasks.tools import TaskTools
import core.tasks.engine as engine_module


ROOT = Path(__file__).resolve().parents[1]


class _Tools:
    has_web = False

    def __init__(self, *_args, **_kwargs):
        pass

    def declarations(self):
        return []

    def execute(self, name, args):
        return f"{name}: unused"


class _HoldingThread:
    def __init__(self, *args, **kwargs):
        self.started = False

    def start(self):
        self.started = True

    def is_alive(self):
        return self.started


class TaskCollaborationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "tasks"
        self.reports = Path(self.temp.name) / "reports"
        self.calls = []
        self.plan = {
            "mode": "collaborative",
            "goal": "Prepare a fact-based comparison.",
            "assignments": [
                {"id": "a1", "agent": "analyst", "objective": "Compare product A",
                 "output": "A concise comparison of product A."},
                {"id": "a2", "agent": "writer", "objective": "Compare product B",
                 "output": "A concise comparison of product B."},
            ],
        }
        self.review_verdicts = ["revision_required", "approved"]

        def ask(system, turns, decls):
            text = "\n".join(str(turn.get("text") or "") for turn in turns)
            self.calls.append((system, text, decls))
            if "Decide whether this background task" in text:
                return {"text": json.dumps(self.plan), "calls": []}
            if "Independently review this proposed response" in text:
                verdict = self.review_verdicts.pop(0)
                return {"text": json.dumps({
                    "verdict": verdict,
                    "feedback": ["The result needs a clear caveat."] if verdict == "revision_required" else [],
                }), "calls": []}
            if "Synthesize a single coherent result" in text:
                if "[PREVIOUS DRAFT]" in text:
                    return {"text": "Revised synthesis with evidence and caveat.", "calls": []}
                if "Add a clearer executive summary." in text:
                    return {"text": "Revised synthesis with a clearer executive summary.", "calls": []}
                return {"text": "Initial synthesis from both agents.", "calls": []}
            if "[ASSIGNED OBJECTIVE]" in text:
                objective = text.split("[ASSIGNED OBJECTIVE]", 1)[1].splitlines()[1]
                return {"text": f"Finding for {objective}.", "calls": []}
            return {"text": "Single-agent result.", "calls": []}

        self.ask = ask
        self.engine = self._engine()

    def tearDown(self):
        self.temp.cleanup()

    def _engine(self, root=None, autostart=False, max_parallel=2):
        return TaskEngine(
            root or self.root,
            self.reports,
            [ROOT / "agents"],
            tools_factory=_Tools,
            ask_fn=self.ask,
            max_parallel=max_parallel,
            autostart=autostart,
            tick=0.01,
            log=lambda _msg: None,
            context_fn=lambda: {"assistant_name": "JARVIS", "user_name": "", "language": ""},
        )

    def _work(self, task_id):
        self.engine._flags[task_id] = {"cancel": False, "finish": False, "halt": False}
        self.engine._work(task_id)

    def _create_waiting_team(self):
        parent = self.engine.start(
            "Compare products A and B using evidence.",
            collaboration="auto", minutes=10, rounds=40,
        )
        self._work(parent["id"])
        updated = self.engine.get(parent["id"])
        self.assertEqual(updated["status"], "waiting")
        self.assertEqual(updated["collaboration"]["stage"], "waiting")
        return updated

    def test_coordinator_delegates_hands_off_synthesizes_and_revises_once(self):
        parent = self._create_waiting_team()
        assignments = parent["collaboration"]["assignments"]
        self.assertEqual(len(assignments), 2)
        self.assertEqual({a["agent"] for a in assignments}, {"analyst", "writer"})
        self.assertEqual(len({a["task_id"] for a in assignments}), 2)

        for index, assignment in enumerate(assignments):
            child = self.engine.get(assignment["task_id"])
            self.assertEqual(child["parent_id"], parent["id"])
            self.assertFalse(child["delegation_allowed"])
            self.assertNotEqual(
                self.engine.store.workdir(assignments[0]["task_id"]),
                self.engine.store.workdir(assignments[1]["task_id"]),
            )
            self._work(child["id"])
            if index == 0:
                self.assertFalse(collaboration.assignments_terminal(
                    self.engine, self.engine.get(parent["id"])))

        for assignment in assignments:
            child_turns = self.engine.store.load_turns(assignment["task_id"])
            self.assertTrue(child_turns)
            self.assertIn("[ASSIGNED OBJECTIVE]", child_turns[0]["text"])
        self.assertTrue(collaboration.assignments_terminal(self.engine, self.engine.get(parent["id"])))

        restarted = self._engine(root=self.root)
        persisted = restarted.get(parent["id"])
        self.assertEqual(len(persisted["collaboration"]["assignments"]), 2)
        self.assertTrue(collaboration.assignments_terminal(restarted, persisted))

        self.engine.max_parallel = 1
        self.engine._workers["held"] = _HoldingThread()
        self.engine._workers["held"].start()
        self.engine._dispatch()
        self.assertEqual(self.engine.get(parent["id"])["status"], "queued")
        self.assertEqual(self.engine.get(parent["id"])["collaboration"]["stage"], "synthesizing")
        self.engine._workers.pop("held")

        self._work(parent["id"])
        finished = self.engine.get(parent["id"])
        self.assertEqual(finished["status"], "done")
        self.assertEqual(finished["collaboration"]["revision_count"], 1)
        self.assertEqual(finished["collaboration"]["review"]["verdict"], "approved")
        self.assertIn("Revised synthesis", finished["result"])
        self.assertIn("Agent assignments", finished["result"])
        synthesis_calls = [text for _, text, _ in self.calls if "Synthesize a single coherent result" in text]
        self.assertEqual(len(synthesis_calls), 2)
        self.assertIn("Finding for Compare product A.", synthesis_calls[0])
        self.assertIn("Finding for Compare product B.", synthesis_calls[0])
        review_systems = [system for system, text, _ in self.calls
                          if "Independently review this proposed response" in text]
        self.assertEqual(len(review_systems), 2)
        self.assertTrue(all("[YOUR ROLE: Reviewer / Critic]" in system for system in review_systems))
        self.assertTrue(Path(finished["report"]).is_file())

    def test_completed_team_can_be_revised_once_without_rerunning_children(self):
        parent = self._create_waiting_team()
        for assignment in parent["collaboration"]["assignments"]:
            self._work(assignment["task_id"])
        self.engine.max_parallel = 1
        self.engine._workers["held"] = _HoldingThread()
        self.engine._workers["held"].start()
        self.engine._dispatch()
        self.engine._workers.pop("held")
        self._work(parent["id"])
        completed = self.engine.get(parent["id"])
        old_result = completed["result"]
        old_report = completed["report"]

        self.assertTrue(self.engine.revise(parent["id"], "Add a clearer executive summary."))
        queued = self.engine.get(parent["id"])
        self.assertEqual(queued["status"], "queued")
        self.assertEqual(queued["collaboration"]["previous_results"][0]["result"], old_result)
        self.assertEqual(queued["collaboration"]["previous_results"][0]["report"], old_report)
        self.assertFalse(self.engine.revise(parent["id"], "Try again"))

        self.review_verdicts = ["approved"]
        self._work(parent["id"])
        revised = self.engine.get(parent["id"])
        self.assertEqual(revised["status"], "done")
        self.assertEqual(revised["collaboration"]["user_revision_count"], 1)
        self.assertIn("clearer executive summary", revised["result"])
        self.assertIn("-revision-1.md", revised["report"])

    def test_required_agent_failure_keeps_partial_result_and_marks_parent_failed(self):
        parent = self._create_waiting_team()
        assignments = parent["collaboration"]["assignments"]
        self._work(assignments[0]["task_id"])
        self.engine._finish(assignments[1]["task_id"], "failed",
                             error="No model answered after retries")
        self.review_verdicts = ["approved"]
        self.engine.max_parallel = 1
        self.engine._workers["held"] = _HoldingThread()
        self.engine._workers["held"].start()
        self.engine._dispatch()
        self.engine._workers.pop("held")
        self._work(parent["id"])
        failed = self.engine.get(parent["id"])
        self.assertEqual(failed["status"], "failed")
        self.assertIn("Incomplete", failed["result"])
        self.assertTrue(any("Finding for Compare product A." in text
                            for _, text, _ in self.calls))
        self.assertIn("a1 (analyst, completed)", failed["result"])
        self.assertIn("No model answered after retries", failed["result"])
        self.assertTrue(Path(failed["report"]).is_file())

    def test_recoverable_assignment_failure_is_reassigned_once(self):
        parent = self._create_waiting_team()
        assignments = parent["collaboration"]["assignments"]
        self._work(assignments[0]["task_id"])
        old_child_id = assignments[1]["task_id"]
        self.engine._finish(old_child_id, "failed", error="Output validation failed")
        self.engine.max_parallel = 1
        self.engine._workers["held"] = _HoldingThread()
        self.engine._workers["held"].start()
        self.engine._dispatch()
        self.engine._workers.pop("held")
        self._work(parent["id"])

        updated = self.engine.get(parent["id"])
        retried = next(item for item in updated["collaboration"]["assignments"]
                       if item["id"] == assignments[1]["id"])
        self.assertEqual(updated["status"], "waiting")
        self.assertEqual(retried["reassignments"], 1)
        self.assertEqual(retried["agent"], "general")
        self.assertNotEqual(retried["task_id"], old_child_id)
        self.assertEqual(retried["prior_attempts"][0]["error"], "Output validation failed")

        self._work(retried["task_id"])
        self.engine.max_parallel = 1
        self.engine._workers["held"] = _HoldingThread()
        self.engine._workers["held"].start()
        self.engine._dispatch()
        self.engine._workers.pop("held")
        self.review_verdicts = ["approved"]
        self._work(parent["id"])

        finished = self.engine.get(parent["id"])
        self.assertEqual(finished["status"], "done")
        self.assertIn("reassigned once after 1 failed attempt", finished["result"])

    def test_finish_early_uses_completed_results_and_stops_pending_work(self):
        parent = self._create_waiting_team()
        assignments = parent["collaboration"]["assignments"]
        self._work(assignments[0]["task_id"])

        self.assertTrue(self.engine.cancel(parent["id"], finish=True))
        cancelled_child = self.engine.get(assignments[1]["task_id"])
        self.assertEqual(cancelled_child["status"], "cancelled")
        self.engine.max_parallel = 1
        self.engine._workers["held"] = _HoldingThread()
        self.engine._workers["held"].start()
        self.engine._dispatch()
        self.engine._workers.pop("held")
        self._work(parent["id"])

        finished = self.engine.get(parent["id"])
        self.assertEqual(finished["status"], "done")
        self.assertIn("cancelled", finished["result"])
        self.assertTrue(finished["collaboration"]["finish_early"])

    def test_parent_cancel_stops_all_assignments(self):
        parent = self._create_waiting_team()
        self.assertTrue(self.engine.cancel(parent["id"]))
        self.assertEqual(self.engine.get(parent["id"])["status"], "cancelled")
        for assignment in parent["collaboration"]["assignments"]:
            self.assertEqual(self.engine.get(assignment["task_id"])["status"], "cancelled")

    def test_simple_task_uses_one_selected_profile(self):
        self.plan = {"mode": "single", "agent": "writer"}
        task = self.engine.start("Write a short greeting.", collaboration="auto")
        self._work(task["id"])
        finished = self.engine.get(task["id"])
        self.assertEqual(finished["status"], "done")
        self.assertEqual(finished["agent"], "writer")
        self.assertFalse(finished["collaboration"]["assignments"])

    def test_invalid_or_duplicate_plans_fall_back_to_one_agent(self):
        parent = self.engine.start("A task", collaboration="auto")
        runner = collaboration.CollaborationRunner(
            self.engine, parent["id"], {"cancel": False, "finish": False}, self.ask)
        invalid = {
            "mode": "collaborative",
            "assignments": [
                {"id": "a1", "agent": "analyst", "objective": "same objective", "output": "x"},
                {"id": "a2", "agent": "writer", "objective": "same objective", "output": "y"},
            ],
        }
        profiles = self.engine.agents()
        self.assertIsNone(runner._validated_assignments(parent, invalid, profiles, 5))
        invalid["assignments"][1]["objective"] = "different"
        invalid["assignments"][1]["agent"] = "coordinator"
        self.assertIsNone(runner._validated_assignments(parent, invalid, profiles, 5))

        invalid["assignments"][1]["agent"] = "writer"
        invalid["assignments"][0]["depends_on"] = ["a2"]
        invalid["assignments"][1]["depends_on"] = ["a1"]
        self.assertIsNone(runner._validated_assignments(parent, invalid, profiles, 5))

    def test_worker_caps_tool_calls_per_model_turn(self):
        executed = []

        class CountingTools(_Tools):
            def execute(self, name, args):
                executed.append(name)
                return "ok"

        def ask(_system, turns, _decls):
            if any(turn.get("role") == "tool" for turn in turns):
                return {"text": "Finished within the tool-call cap.", "calls": []}
            return {"text": "", "calls": [
                {"id": f"call-{i}", "name": "safe_tool", "args": {"index": i}}
                for i in range(10)
            ]}

        self.engine._ask = ask
        self.engine._tools_factory = CountingTools
        task = self.engine.start("Use available tools.", collaboration="single")
        self._work(task["id"])
        self.assertEqual(len(executed), 8)
        tool_turn = next(turn for turn in self.engine.store.load_turns(task["id"])
                         if turn.get("role") == "tool")
        self.assertEqual(len(tool_turn["results"]), 10)
        self.assertTrue(all("limit reached" in result["result"]
                            for result in tool_turn["results"][-2:]))

    def test_dependency_gating_and_parallel_limit(self):
        parent = self.engine.start("Plan", collaboration="auto")
        a1, a2 = new_id(), new_id()
        self.engine.store.mutate(parent["id"], lambda t: (
            t["collaboration"].update(stage="waiting", assignments=[
                {"id": "a1", "task_id": a1, "status": "queued"},
                {"id": "a2", "task_id": a2, "status": "queued"},
            ]),
            t.update(status="waiting")))
        first = self.engine.start("first", collaboration="single", parent_id=parent["id"],
                                  assignment_id="a1", _task_id=a1, _wake=False)
        second = self.engine.start("second", collaboration="single", parent_id=parent["id"],
                                   assignment_id="a2", depends_on=["a1"], _task_id=a2, _wake=False)
        self.assertEqual(collaboration.dependencies_state(self.engine, second), ("wait", ""))

        self.engine.max_parallel = 2
        with patch.object(engine_module.threading, "Thread", _HoldingThread):
            self.engine._dispatch()
        self.assertIn(a1, self.engine._workers)
        self.assertNotIn(a2, self.engine._workers)

        self.engine.store.update(a1, status="done")
        self.engine._workers.clear()
        self.assertEqual(collaboration.dependencies_state(self.engine, second), ("ready", ""))
        with patch.object(engine_module.threading, "Thread", _HoldingThread):
            self.engine._dispatch()
        self.assertIn(a2, self.engine._workers)
        self.assertEqual(first["status"], "queued")

    def test_independent_assignments_run_concurrently_within_limit(self):
        parent = self.engine.start("Plan", collaboration="auto")
        ids = [new_id(), new_id()]
        self.engine.store.mutate(parent["id"], lambda t: (
            t["collaboration"].update(stage="waiting", assignments=[
                {"id": f"a{i}", "task_id": child_id, "status": "queued"}
                for i, child_id in enumerate(ids, 1)
            ]),
            t.update(status="waiting")))
        for i, child_id in enumerate(ids, 1):
            self.engine.start(f"independent {i}", parent_id=parent["id"],
                              assignment_id=f"a{i}", _task_id=child_id, _wake=False)
        self.engine.max_parallel = 2
        with patch.object(engine_module.threading, "Thread", _HoldingThread):
            self.engine._dispatch()
        self.assertEqual(set(self.engine._workers), set(ids))

    def test_failed_dependency_blocks_dependent_assignment(self):
        parent = self.engine.start("Plan", collaboration="auto")
        a1, a2 = new_id(), new_id()
        self.engine.store.mutate(parent["id"], lambda t: t["collaboration"].update(assignments=[
            {"id": "a1", "task_id": a1, "status": "failed"},
            {"id": "a2", "task_id": a2, "status": "queued"},
        ]))
        self.engine.start("failed prerequisite", parent_id=parent["id"],
                          assignment_id="a1", _task_id=a1, _wake=False)
        second = self.engine.start("dependent", parent_id=parent["id"], assignment_id="a2",
                                   depends_on=["a1"], _task_id=a2, _wake=False)
        self.engine.store.update(a1, status="failed", error="test failure")
        self.assertEqual(collaboration.dependencies_state(self.engine, second)[0], "blocked")

    def test_running_assignment_recovers_from_persisted_checkpoint(self):
        parent = self._create_waiting_team()
        assignment = parent["collaboration"]["assignments"][0]
        child_id = assignment["task_id"]
        self.engine.store.save_turns(child_id, [{"role": "user", "text": "saved checkpoint"}])
        self.engine.store.update(child_id, status="running", attempts=0)
        restarted = self._engine(root=self.root)
        child = restarted.get(child_id)
        self.assertEqual(child["status"], "queued")
        self.assertEqual(child["attempts"], 1)
        self.assertEqual(restarted.store.load_turns(child_id)[0]["text"], "saved checkpoint")
        recovered_parent = restarted.get(parent["id"])
        recovered_assignment = next(
            item for item in recovered_parent["collaboration"]["assignments"]
            if item["id"] == assignment["id"])
        self.assertEqual(recovered_assignment["status"], "queued")

    def test_profiles_skip_invalid_entries_and_fall_back_if_none_are_valid(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "valid.md").write_text(
                "---\nname: analyst\ntools: notes\n---\nAnalyze supplied information.",
                encoding="utf-8")
            (folder / "writer.md").write_text(
                "---\nname: writer\ntools: write_file\n---\nWrite supplied findings.",
                encoding="utf-8")
            (folder / "invalid.md").write_text("not a profile", encoding="utf-8")
            logs = []
            loaded = agent_profiles.load([folder], log=logs.append)
            self.assertIn("analyst", loaded)
            self.assertIn("writer", loaded)
            self.assertTrue(any("invalid.md skipped" in line for line in logs))

            (folder / "valid.md").unlink()
            (folder / "writer.md").unlink()
            self.assertIn("general", agent_profiles.load([folder], log=lambda _msg: None))

    def test_tool_permissions_reject_unknown_tools_and_isolate_web_from_memory(self):
        with tempfile.TemporaryDirectory() as temp:
            tools = TaskTools(Path(temp), ["search_web", "recall_memory", "computer_control"],
                              log=lambda _msg: None)
            self.assertIn("search_web", tools.names)
            self.assertNotIn("recall_memory", tools.names)
            self.assertNotIn("computer_control", tools.names)
            self.assertIn("not available", tools.execute("computer_control", {}))

    def test_cloud_child_file_access_stays_inside_its_own_workspace(self):
        from core.cloud import cloud_task_tools

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            task_dir = root / "task"
            shared = root / "workspace"
            task_dir.mkdir()
            shared.mkdir()
            (shared / "private.txt").write_text("another task's private file", encoding="utf-8")
            tools = cloud_task_tools(
                task_dir, ["file_processor"], SimpleNamespace(workspace=shared),
                extras=(), log=lambda _msg: None,
            )
            result = tools._read_file({"file_path": "private.txt"})
            self.assertIn("neither in this task's folder", result)

    def test_task_actions_expose_team_controls(self):
        from core.cloud import IMPORT_CHECK, MANIFEST, _DECLS

        properties = background_tasks.TOOL["parameters"]["properties"]
        self.assertIn("assignments", properties["action"]["enum"])
        self.assertIn("assignment_result", properties["action"]["enum"])
        self.assertIn("stop_assignment", properties["action"]["enum"])
        self.assertIn("steer_assignment", properties["action"]["enum"])
        self.assertIn("revise", properties["action"]["enum"])
        cloud_jobs = next(tool for tool in _DECLS if tool["name"] == "cloud_jobs")
        self.assertIn("steer_assignment", cloud_jobs["parameters"]["properties"]["action"]["enum"])
        self.assertIn("core/tasks/collaboration.py", MANIFEST)
        self.assertIn("core.tasks.collaboration", IMPORT_CHECK)
        for profile in ("analyst", "developer", "writer", "coordinator", "reviewer"):
            self.assertIn(f"agents/{profile}.md", MANIFEST)

    def test_atomic_task_write_failure_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "task.json"
            write_json(path, {"value": "original"})
            with patch("core.tasks.store.os.replace", side_effect=PermissionError), \
                    patch("core.tasks.store.time.sleep"):
                with self.assertRaises(PermissionError):
                    write_json(path, {"value": "replacement"})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"value": "original"})
            self.assertEqual(TaskStore(Path(temp)).all(), [])

    def test_assignment_limits_are_based_on_parent_budgets(self):
        task = self.engine.start("Small budget", collaboration="auto", minutes=2, rounds=8)
        runner = collaboration.CollaborationRunner(
            self.engine, task["id"], {"cancel": False, "finish": False}, self.ask)
        plan = {"assignments": [
            {"id": "a1", "agent": "analyst", "objective": "one", "output": "one"},
            {"id": "a2", "agent": "writer", "objective": "two", "output": "two"},
        ]}
        self.assertIsNone(runner._validated_assignments(task, plan, self.engine.agents(), 0))


if __name__ == "__main__":
    unittest.main()
