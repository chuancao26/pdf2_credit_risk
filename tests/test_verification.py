"""Contratos y métricas con salidas SIMULADAS; no son resultados del Verifier LLM."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from credit_xai.evaluation.detection import binary_metrics, report
from credit_xai.generation.experiment import GenerationRun, write_json
from credit_xai.generation.prepare_global import prepare
from credit_xai.mutations.global_benchmark import build, make_cases
from credit_xai.verification.experiment import VerificationRun, read_benchmark
from credit_xai.verification.rules import verify_rules
from credit_xai.verification.schema import DIMENSIONS, parse_verdict


def clean_verdict():
    return {"dimensions": {d: {"status": "pass", "findings": []} for d in DIMENSIONS}}


class SchemaMetricsTest(unittest.TestCase):
    def test_strict_json_and_four_dimensions(self):
        raw = json.dumps(clean_verdict())
        self.assertEqual(parse_verdict(raw, "text")["decision"], "pass")
        for invalid in ["```json\n" + raw + "\n```", raw + " trailing", '{"dimensions":{},"dimensions":{}}', '{"dimensions":NaN}', '{"dimensions":{}}']:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_verdict(invalid, "text")

    def test_quotes_must_exist_and_failure_must_have_finding(self):
        v = clean_verdict()
        v["dimensions"]["grounding"] = {"status": "fail", "findings": [{"quote": "invented quote", "reason": "unsupported"}]}
        with self.assertRaisesRegex(ValueError, "inexistente"):
            parse_verdict(json.dumps(v), "actual narrative")
        v["dimensions"]["grounding"]["findings"] = []
        with self.assertRaises(ValueError):
            parse_verdict(json.dumps(v), "actual narrative")

    def test_empty_quote_allowed_only_for_omission(self):
        v = clean_verdict()
        v["dimensions"]["coverage"] = {"status": "fail", "findings": [{"quote": "", "reason": "missing PAY_0"}]}
        self.assertEqual(parse_verdict(json.dumps(v), "text")["decision"], "fail")
        v["dimensions"]["grounding"] = v["dimensions"]["coverage"]
        with self.assertRaises(ValueError):
            parse_verdict(json.dumps(v), "text")

    def test_unknown_is_not_pass_and_known_failure_survives_other_abstentions(self):
        v = clean_verdict()
        v["dimensions"]["grounding"]["status"] = "not_assessable"
        self.assertEqual(parse_verdict(json.dumps(v), "text")["decision"], "undetermined")
        v["dimensions"]["coverage"] = {"status": "fail", "findings": [{"quote": "", "reason": "missing"}]}
        self.assertEqual(parse_verdict(json.dumps(v), "text")["decision"], "fail")

    def test_metrics_include_abstentions_and_correct_positive_orientation(self):
        m = binary_metrics([(True, True), (True, False), (True, None), (False, False), (False, True), (False, None)])
        self.assertEqual([m[k] for k in ("tp", "tn", "fp", "fn", "abstain_positive", "abstain_negative")], [1]*6)
        self.assertAlmostEqual(m["error_recall_all_cases"], 1/3)
        self.assertAlmostEqual(m["strict_accuracy"], 2/6)
        self.assertAlmostEqual(m["decision_coverage"], 4/6)
        self.assertEqual(m["precision_decided"], 0.5)
        self.assertIsNone(binary_metrics([])["strict_accuracy"])

    def test_rejecting_for_wrong_dimension_is_not_exact_diagnosis(self):
        labels = {"case_001": {"has_error": True, "mutation": "wrong_rank",
                  "dimensions": {d: d == "ranking_fidelity" for d in DIMENSIONS}}}
        v = clean_verdict()
        v["dimensions"]["coverage"] = {"status": "fail", "findings": [{"quote": "", "reason": "SIMULATED wrong diagnosis"}]}
        predictions = {"case_001": {"validation_status": "valid", "verdict": parse_verdict(json.dumps(v), "text")}}
        metrics = report(labels, predictions)
        self.assertEqual(metrics["overall"]["tp"], 1)
        self.assertEqual(metrics["dimensions"]["ranking_fidelity"]["fn"], 1)
        self.assertEqual(metrics["dimensions"]["coverage"]["fp"], 1)
        self.assertEqual(metrics["exact_dimension_match_all_cases"], 0)


class VerificationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        source = self.root / "source"
        source.mkdir()
        write_json(source / "shap_global.json", {"feature_names": ["PAY_0", "LIMIT_BAL", "PAY_AMT1"],
            "n_muestras_evaluadas": 4492, "importancia_global_mean_abs_shap": {"PAY_0": .08, "LIMIT_BAL": .04, "PAY_AMT1": .02}})
        write_json(source / "ejecucion.json", {"run_id": "synthetic-unit-test"})
        self.prepared = self.root / "prepared"
        prepare(source, self.prepared, top_k=3)
        self.benchmark = self.root / "benchmark"
        build(self.prepared, self.benchmark)
        self.evidence, self.cases, self.labels, _ = read_benchmark(self.benchmark)
        self.output = self.root / "run"
        self.model = json.loads((ROOT / "configs/models/qwen3_8b_verifier_pilot.json").read_text())

    def new(self, resume=False):
        return VerificationRun(self.benchmark, self.output, self.model, ROOT / "prompts/verifier/global_v1.txt", resume=resume)

    def response(self, request, **changes):
        response = {"request_id": request["request_id"], "model_id": self.model["model_id"], "revision": self.model["revision"],
                    "seed": request["seed"], "text": json.dumps(clean_verdict()), "finish_reason": "stop",
                    "usage": {"prompt_tokens": 100, "completion_tokens": 30}, "backend": "SIMULATED_UNIT_TEST"}
        response.update(changes)
        return response

    def test_twenty_cases_have_one_target_dimension_each_or_clean(self):
        self.assertEqual(len(self.cases), 20)
        self.assertEqual(sum(l["has_error"] for l in self.labels.values()), 16)
        for case in self.cases:
            label = self.labels[case["case_id"]]
            self.assertEqual(sum(label["dimensions"].values()), int(label["has_error"]))
            self.assertEqual(set(case), {"case_id", "narrative"})
            if label["change"]:
                self.assertNotEqual(label["change"]["before"], label["change"]["after"])
        public, labels = make_cases(self.evidence)
        self.assertEqual((public, labels), (self.cases, self.labels))

    def test_rules_detect_supported_mutations_without_claiming_semantic_pass(self):
        for case in self.cases:
            label = self.labels[case["case_id"]]
            result = verify_rules(case["narrative"], self.evidence)
            self.assertEqual(result["dimensions"]["grounding"]["status"], "not_assessable")
            if label["mutation"] in {"wrong_value", "wrong_sample", "wrong_rank", "omitted_feature"}:
                target = next(d for d, yes in label["dimensions"].items() if yes)
                self.assertEqual(result["dimensions"][target]["status"], "fail", label)
            elif not label["has_error"]:
                self.assertEqual(result["decision"], "undetermined")
                self.assertTrue(all(result["dimensions"][d]["status"] == "pass" for d in DIMENSIONS[:3]))

    def test_mere_order_of_mentions_is_not_a_rank_assertion(self):
        result = verify_rules("LIMIT_BAL y PAY_0 aparecen en el análisis.", self.evidence)
        self.assertEqual(result["dimensions"]["ranking_fidelity"]["status"], "not_assessable")

    def test_rounding_comma_sample_separator_and_duplicates(self):
        text = "PAY_0 (0,0800; posición 1); LIMIT_BAL (0,0400; posición 2); PAY_AMT1 (0,0200; posición 3). Muestra de 4.492 observaciones."
        result = verify_rules(text, self.evidence)
        self.assertEqual(result["dimensions"]["numeric_accuracy"]["status"], "pass")
        result = verify_rules(text + " PAY_0 (0.9000)", self.evidence)
        self.assertEqual(result["dimensions"]["numeric_accuracy"]["status"], "fail")

    def test_tied_positions_are_not_broken_by_order(self):
        evidence = copy.deepcopy(self.evidence)
        evidence["ranking"][1].update(rank=1, mean_abs_shap=.08)
        text = "LIMIT_BAL (0.0800; posición 1); PAY_0 (0.0800; posición 1); PAY_AMT1 (0.0200; posición 3). 4492 observaciones."
        self.assertEqual(verify_rules(text, evidence)["dimensions"]["ranking_fidelity"]["status"], "pass")

    def test_no_labels_or_mutation_metadata_in_llm_requests(self):
        run = self.new()
        for request in run.requests:
            payload = json.loads(request["messages"][1]["content"])
            self.assertEqual(set(payload), {"evidence", "narrative"})
            self.assertNotIn("has_error", request["messages"][1]["content"])
        self.assertEqual(run.metadata["requested"], 20)

    def test_invalid_and_truncated_outputs_are_preserved_and_counted_not_retried(self):
        run = self.new()
        def backend(requests, model):
            for i, r in enumerate(requests):
                yield self.response(r, text="MALFORMED" if i == 0 else json.dumps(clean_verdict()), finish_reason="length" if i == 1 else "stop")
        summary = run.execute(backend)
        self.assertEqual(summary["invalid"], 2)
        self.assertEqual(self.new(resume=True).pending(), [])
        evaluation = json.loads((self.output / "05_evaluation/detection_metrics.json").read_text())
        self.assertEqual(evaluation["llm"]["invalid_outputs"], 2)
        self.assertEqual(evaluation["llm"]["overall"]["n"], 20)
        self.assertEqual(evaluation["natural_narratives"], {})

    def test_resume_skips_preserved_result_and_rejects_alteration(self):
        run = self.new()
        def interrupted(requests, model):
            yield self.response(requests[0])
            raise RuntimeError("SIMULATED_DISCONNECT")
        with self.assertRaises(RuntimeError):
            run.execute(interrupted)
        self.assertEqual(len(self.new(resume=True).pending()), 19)
        p = next((self.output / "03_verifications").glob("case_*.json"))
        p.write_text("{}")
        with self.assertRaisesRegex(ValueError, "alterado"):
            self.new(resume=True).pending()

    def test_resume_rejects_changed_prompt_model_or_labels(self):
        self.new()
        self.model["top_p"] = .9
        with self.assertRaisesRegex(ValueError, "reanudar"):
            self.new(resume=True)

    def test_changed_benchmark_is_rejected_before_creating_run(self):
        (self.benchmark / "cases.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "alterado"):
            self.new()
        self.assertFalse(self.output.exists())

    def test_missing_prediction_is_not_silently_dropped_from_metrics(self):
        with self.assertRaisesRegex(ValueError, "Faltan"):
            report(self.labels, {})

    def test_natural_narratives_are_unlabelled_and_excluded_from_detection_denominators(self):
        natural_dir = self.root / "natural_run"
        model = json.loads((ROOT / "configs/models/qwen3_8b_pilot.json").read_text())
        experiment = json.loads((ROOT / "configs/experiments/global_explainer_pilot.json").read_text())
        generation = GenerationRun(self.prepared, natural_dir, model, experiment)
        generation.execute(lambda requests, config: ({"request_id": r["request_id"], "model_id": config["model_id"],
            "revision": config["revision"], "seed": r["seed"], "text": "SIMULATED natural narrative for unit test",
            "finish_reason": "stop", "usage": {"prompt_tokens": 100, "completion_tokens": 10}} for r in requests))
        run = VerificationRun(self.benchmark, self.output, self.model, ROOT / "prompts/verifier/global_v1.txt", natural_run=natural_dir)
        run.execute(lambda requests, config: (self.response(r) for r in requests))
        data = json.loads((self.output / "05_evaluation/detection_metrics.json").read_text())
        self.assertEqual(data["llm"]["overall"]["n"], 20)
        self.assertEqual(len(data["natural_narratives"]), 3)
        self.assertTrue(all(n["gold_label"] is None for n in data["natural_narratives"].values()))


if __name__ == "__main__":
    unittest.main()
