"""Pruebas del registro y la reanudación con un backend simulado explícito."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from credit_xai.generation.prepare_global import prepare
from credit_xai.generation.experiment import GenerationRun, validate_configs


class GenerationRunTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        source = self.root / "source"
        source.mkdir()
        (source / "shap_global.json").write_text(json.dumps({"feature_names": ["PAY_0", "LIMIT_BAL"],
                "n_muestras_evaluadas": 100, "importancia_global_mean_abs_shap": {"PAY_0": 0.08, "LIMIT_BAL": 0.04}}))
        (source / "ejecucion.json").write_text(json.dumps({"run_id": "test-predictive"}))
        self.prepared = self.root / "prepared"
        prepare(source, self.prepared, top_k=2)
        self.model = json.loads((ROOT / "configs/models/qwen3_8b_pilot.json").read_text())
        self.experiment = json.loads((ROOT / "configs/experiments/global_explainer_pilot.json").read_text())
        self.output = self.root / "run"

    def new(self, resume=False):
        return GenerationRun(self.prepared, self.output, self.model, self.experiment, resume)

    def response(self, request, **changes):
        response = {"request_id": request["request_id"], "model_id": self.model["model_id"],
                    "revision": self.model["revision"], "seed": request["seed"],
                    "text": "TEXTO SIMULADO PARA PRUEBAS", "finish_reason": "stop",
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10}}
        response.update(changes)
        return response

    def test_completed_run_records_outputs_and_never_marks_verified(self):
        run = self.new()
        summary = run.execute(lambda requests, model: (self.response(r) for r in requests))
        self.assertEqual(summary["completed"], 3)
        self.assertEqual(summary["completion_tokens"], 30)
        self.assertEqual(summary["verification_status"], "not_evaluated")
        self.assertEqual(len(list((self.output / "02_narratives").glob("*.txt"))), 3)
        self.assertEqual(self.new(resume=True).pending(), [])

    def test_failure_preserves_first_result_and_resume_only_pending(self):
        run = self.new()
        def failing(requests, model):
            yield self.response(requests[0])
            raise RuntimeError("Simulated disconnect")
        with self.assertRaisesRegex(RuntimeError, "disconnect"):
            run.execute(failing)
        self.assertEqual(run.metadata["status"], "interrupted")
        resumed = self.new(resume=True)
        self.assertEqual([r["seed"] for r in resumed.pending()], [43, 44])
        summary = resumed.execute(lambda requests, model: (self.response(r) for r in requests))
        self.assertEqual(summary["completed"], 3)

    def test_existing_run_is_not_overwritten(self):
        self.new()
        with self.assertRaises(FileExistsError):
            self.new()

    def test_resume_refuses_changed_model_parameters(self):
        self.new()
        self.model["temperature"] = 0.8
        with self.assertRaisesRegex(ValueError, "reanudar"):
            self.new(resume=True)

    def test_resume_refuses_modified_results(self):
        run = self.new()
        run.execute(lambda requests, model: (self.response(r) for r in requests))
        path = next((self.output / "02_narratives").glob("*.json"))
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "alterado"):
            self.new(resume=True).pending()

    def test_incomplete_stream_is_not_success(self):
        run = self.new()
        with self.assertRaisesRegex(RuntimeError, "todas"):
            run.execute(lambda requests, model: iter([self.response(requests[0])]))
        self.assertEqual(run.metadata["status"], "interrupted")

    def test_truncation_and_empty_text_are_recorded_without_hidden_retries(self):
        run = self.new()
        def backend(requests, model):
            for i, request in enumerate(requests):
                yield self.response(request, finish_reason="length" if i == 0 else "stop", text="" if i == 1 else "SIMULADO")
        summary = run.execute(backend)
        self.assertEqual(summary["status"], "finished_with_issues")
        self.assertEqual((summary["truncated"], summary["empty"], summary["completed"]), (1, 1, 1))
        self.assertEqual(self.new(resume=True).pending(), [])

    def test_mismatched_response_is_not_saved_as_narrative(self):
        run = self.new()
        with self.assertRaisesRegex(ValueError, "otro modelo"):
            run.execute(lambda requests, model: iter([self.response(requests[0], revision="0" * 40)]))
        self.assertEqual(list((self.output / "02_narratives").glob("*.json")), [])

    def test_altered_evidence_refused_before_creating_run(self):
        path = self.prepared / "global_evidence.json"
        data = json.loads(path.read_text())
        data["sample"]["n"] = 200
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "evidencia"):
            self.new()
        self.assertFalse(self.output.exists())

    def test_pilot_limits_reject_excessive_requests_and_unfixed_revision(self):
        self.experiment["seeds"] = [1, 2, 3, 4]
        with self.assertRaisesRegex(ValueError, "tres"):
            validate_configs(self.model, self.experiment)
        self.experiment["seeds"] = [1]
        self.model["revision"] = "main"
        with self.assertRaisesRegex(ValueError, "commit fijo"):
            validate_configs(self.model, self.experiment)


if __name__ == "__main__":
    unittest.main()
