"""Runtime packaging, non-vacuous documentation checks and installed lifecycle."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs/validation/examples"))
from _check_docs import (AGENT_FACING_DOCS, check_runtime_docs, check_documented_cli,
                         _check_skill_result_table)
from _result_keys import result_mentions
from or_harness.cli import build_parser


class TestRuntimePackage(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="or-runtime-skill-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.runtime = self.base / "runtime-skill"
        for name in AGENT_FACING_DOCS:
            dest = self.runtime / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)

    def edit(self, name, before, after):
        path = self.runtime / name
        text = path.read_text()
        self.assertIn(before, text)
        path.write_text(text.replace(before, after, 1))

    def test_complete_package_has_eight_files_and_no_developer_dependency(self):
        files = {p.relative_to(self.runtime).as_posix() for p in self.runtime.rglob("*") if p.is_file()}
        self.assertEqual(files, set(AGENT_FACING_DOCS))
        self.assertEqual(check_runtime_docs(self.runtime), [])
        self.assertEqual(check_documented_cli(self.runtime, build_parser()), [])
        coverage, problems = result_mentions(self.runtime)
        self.assertEqual(problems, [])
        self.assertEqual(len(coverage), 13)
        self.assertTrue(all(coverage.values()))

    def test_unknown_result_and_wrong_command_result_are_rejected(self):
        for wrong in ("made_up_result", "execution_id"):
            with self.subTest(key=wrong):
                self.edit("references/commands.md", "Read `result.decision_action_id`", f"Read `result.{wrong}`")
                self.assertTrue(_check_skill_result_table(self.runtime))
                self.edit("references/commands.md", f"Read `result.{wrong}`", "Read `result.decision_action_id`")

    def test_empty_result_coverage_cannot_pass(self):
        path = self.runtime / "references/commands.md"
        path.write_text(re.sub(r"result\.[a-z_][a-z0-9_]*", "unqualified", path.read_text()))
        problems = _check_skill_result_table(self.runtime)
        self.assertTrue(any("empty result coverage" in problem for problem in problems))
        self.assertTrue(any("zero coverage" in problem for problem in problems))

    def test_missing_file_anchor_and_existing_developer_link_fail(self):
        doc = self.runtime / "SKILL.md"
        original = doc.read_text()
        developer = self.base / "docs/existing.md"
        developer.parent.mkdir()
        developer.write_text("# Exists but cannot be a runtime dependency\n")
        for link in ("references/missing.md", "references/modeling.md#absent-heading", "../docs/existing.md"):
            with self.subTest(link=link):
                doc.write_text(original + f"\n[invalid]({link})\n")
                self.assertTrue(check_runtime_docs(self.runtime))
        doc.write_text(original)
        (self.runtime / "references/self_check.md").unlink()
        self.assertTrue(check_runtime_docs(self.runtime))

    def test_unknown_flag_extra_resource_and_missing_complementary_case_fail(self):
        self.edit("references/commands.md", "orx profile --task", "orx profile --imaginary --task")
        self.assertTrue(check_documented_cli(self.runtime, build_parser()))
        (self.runtime / "references/developer.py").write_text("# cannot deploy this\n")
        self.edit("references/self_check.md", "### B018", "### removed-unit-example")
        problems = check_runtime_docs(self.runtime)
        self.assertTrue(any("unexpected runtime" in p for p in problems))
        self.assertTrue(any("B018" in p for p in problems))

    def test_complete_cir_example_is_accepted_by_real_profile(self):
        from or_harness.api import ORHarness
        task = json.loads(re.findall(r"(?ms)^```json\n(.*?)^```",
                                     (self.runtime / "references/modeling.md").read_text())[0])
        self.assertEqual(set(task["coupling"]), {"entities", "decisions", "constraints", "relations", "coupling_groups", "issues"})
        harness = ORHarness(self.base / "profile-home")
        try:
            profile = harness.profile(task)
            self.assertEqual(profile.problem_id, task["task_id"])
            self.assertEqual(profile.problem_class, "milp")
        finally:
            harness.close()

    def test_installed_harness_completes_isolated_runtime_lifecycle(self):
        python = os.environ.get("OR_RUNTIME_TEST_PYTHON")
        if not python:
            self.skipTest("set OR_RUNTIME_TEST_PYTHON to a separately installed Harness interpreter")
        clean = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        origin = subprocess.check_output([python, "-I", "-c",
            "import or_harness; print(or_harness.__file__)"], cwd=self.runtime, env=clean, text=True).strip()
        self.assertNotIn(str(ROOT), origin)
        self.assertIn("site-packages", origin)
        from unified_solving import run
        result = run("multi", self.base / "task-resources", installed_python=python, runtime_root=self.runtime)
        self.assertEqual(result["provider_calls"], 2)
        self.assertTrue(result["induction_status"]["completed"])
        self.assertEqual(len(result["execution_ids"]), 2)
        self.assertEqual(len(result["committed_answers"]), 2)
        for prep in result["task_preparations"]:
            self.assertNotIn("coupling", prep["original"])
            self.assertIn("coupling", prep["effective"])
            for key, value in prep["original"].items():
                self.assertEqual(prep["effective"][key], value)
        for closed in result["closes"]:
            self.assertTrue(any(row["benefit"].get("observed") == 1 for row in closed["evaluations"]))
        self.assertEqual(check_runtime_docs(self.runtime), [])
        # Neither the CLI nor the driver added resources inside the skill.
        self.assertEqual(len([p for p in self.runtime.rglob("*") if p.is_file()]), 8)
