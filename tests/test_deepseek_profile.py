"""Comprueba el flujo DeepSeek con respuestas de prueba y sin llamadas externas."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from credit_xai.generation.deepseek_profile import (
    ENDPOINT, evaluate_completion, execute, request_completion, score, synthetic_inputs,
)
from credit_xai.generation.experiment import write_json


class DeepSeekProfileTest(unittest.TestCase):
    settings = {"model": "deepseek-flash", "runs": 10, "reasoning_effort": "low", "max_tokens": 4096, "timeout": 180}
    evidence = {
        "scope": "profile_global_context",
        "profile": {"test_position": 867, "values": {"LIMIT_BAL": 50000}},
        "prediction": {"score": 0.36371028, "threshold": 0.54, "predicted_class": 0},
        "global": {"sample": {"split": "test", "n": 4492}, "aggregation": "mean_absolute_shap",
                   "ranking": [{"feature": "LIMIT_BAL", "rank": 1, "mean_abs_shap": 0.0453}],
                   "required_features": ["LIMIT_BAL"]},
        "feature_dictionary": {"LIMIT_BAL": {"description": "Límite de crédito registrado", "unit": "NT$"}},
    }

    @staticmethod
    def completion(content, cot=None):
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": content, "reasoning_content": cot}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        }

    def test_api_transport_enables_thinking_and_json_only_for_verifier(self):
        response = Mock()
        response.read.return_value = b'{"choices":[]}'
        for role in ("explainer", "verifier"):
            with patch("credit_xai.generation.deepseek_profile.urlopen") as urlopen:
                urlopen.return_value.__enter__.return_value = response
                messages = [{"role": "user", "content": "Datos de prueba"}]
                request_completion("fake-key-for-test", messages, self.settings, role)
                request = urlopen.call_args.args[0]
                payload = json.loads(request.data)
                self.assertEqual(request.full_url, ENDPOINT)
                self.assertEqual(request.get_header("Authorization"), "Bearer fake-key-for-test")
                self.assertEqual(payload["messages"], messages)
                self.assertEqual(payload["thinking"], {"type": "enabled"})
                self.assertEqual(payload.get("response_format"),
                                 {"type": "json_object"} if role == "verifier" else None)

    def test_ten_cycles_resume_and_score_false_positives_and_abstentions(self):
        calls = []
        reviewed = [
            "None", "MissingCoT", "OmitFeature", "None", "SwapTopFeature", "None",
            "None", "None", "None", "None",
        ]

        def backend(messages, settings, role):
            calls.append(role)
            case = (len(calls) + 1) // 2
            if role == "explainer":
                return self.completion(f"Narrativa del caso {case}", None if case == 2 else "Revisé el umbral.")
            self.assertIn(f"Explanation\nNarrativa del caso {case}", messages[-1]["content"])
            self.assertIn("CoT\n\n\nExplanation" if case == 2 else "CoT\nRevisé el umbral.", messages[-1]["content"])
            if case == 3:
                return self.completion("Fallo de formato")
            error_type = {2: "MissingCoT", 4: "InsertHallucination"}.get(case, "None")
            return self.completion(json.dumps({
                "confidence": .8, "verdict": "accept" if error_type == "None" else "reject",
                "justification": "Juicio de prueba.", "error type": error_type,
            }))

        with tempfile.TemporaryDirectory() as temporary, patch("builtins.print"):
            directory = Path(temporary) / "run"
            metrics = execute(directory, self.evidence, self.settings, backend)
            self.assertEqual(calls, ["explainer", "verifier"] * 10)
            self.assertEqual(metrics["verifier"]["tokens"]["total_tokens"], 200)
            self.assertEqual(metrics["explanations_missing_cot"], 1)
            self.assertEqual(metrics["decision_coverage"], .9)

            review_path = directory / "review.json"
            review = json.loads(review_path.read_text())
            self.assertNotIn("judgment", review_path.read_text())
            for case, category in zip(review["cases"].values(), reviewed):
                case["expected_error_type"] = category
            write_json(review_path, review)

            self.assertEqual(execute(directory, self.evidence, self.settings, backend, resume=True), metrics)
            self.assertEqual(len(calls), 20)
            report = score(directory, review_path)
            self.assertEqual(report["scored_cases"], 10)
            overall = report["overall"]
            self.assertEqual(tuple(overall[key] for key in ("tp", "fp", "tn", "fn", "abstain_positive")),
                             (1, 1, 6, 1, 1))
            self.assertEqual(overall["f1_conservative"], .4)
            self.assertAlmostEqual(report["exact_error_type_match_positive_cases"], 1 / 3)

    def test_native_reasoning_is_separated_and_truncation_rejected(self):
        result = evaluate_completion(self.completion("Narrativa.", "Comprobé los valores."), "explainer")
        self.assertEqual(result["draft"], {"cot": "Comprobé los valores.", "narrative": "Narrativa."})
        self.assertEqual(result["tagged_output"], "<think>\nComprobé los valores.\n</think>\n\nNarrativa.")
        truncated = self.completion("Narrativa incompleta.")
        truncated["choices"][0]["finish_reason"] = "length"
        with self.assertRaisesRegex(ValueError, "incompleta"):
            evaluate_completion(truncated, "explainer")

    def test_altered_inputs_are_sent_only_to_explainer(self):
        spec = {
            "schema_version": "profile-synthetic-inputs/1",
            "profile_test_position": 867,
            "cases": [
                {"id": "wrong_value", "target_error_type": "InsertHallucination", "changes": [
                    {"path": ["profile", "values", "LIMIT_BAL"], "before": 50000, "after": 55000},
                ]},
                {"id": "missing_value", "target_error_type": "OmitFeature", "changes": [
                    {"path": ["profile", "values", "LIMIT_BAL"], "before": 50000},
                ]},
            ],
        }
        altered = synthetic_inputs(spec, self.evidence)
        self.assertEqual(altered["wrong_value"]["profile"]["values"]["LIMIT_BAL"], 55000)
        self.assertNotIn("LIMIT_BAL", altered["missing_value"]["profile"]["values"])
        self.assertEqual(self.evidence["profile"]["values"]["LIMIT_BAL"], 50000)
        calls = []

        def backend(messages, settings, role):
            content = messages[-1]["content"]
            payload = json.loads(content.split("XAI Content\n", 1)[1].split("\n\nCoT\n", 1)[0])
            value = payload["profile"]["values"].get("LIMIT_BAL")
            self.assertNotIn("target_error_type", content)
            self.assertNotIn("missing_value", content)
            calls.append((role, value))
            if role == "explainer":
                return self.completion(f"Se recibió el valor {value}.", "Revisé el perfil.")
            self.assertEqual(value, 50000)
            return self.completion(json.dumps({
                "confidence": .8, "verdict": "accept", "justification": "Prueba.", "error type": "None",
            }))

        with tempfile.TemporaryDirectory() as temporary, patch("builtins.print"):
            directory = Path(temporary) / "run"
            settings = {**self.settings, "runs": 4}
            operational = execute(directory, self.evidence, settings, backend, synthetic_spec=spec)
            self.assertEqual(len(calls), 8)
            self.assertCountEqual([value for role, value in calls if role == "explainer"],
                                  [None, 50000, 50000, 55000])
            self.assertEqual(operational["by_explainer_input"]["synthetic"]["runs"], 2)
            review_path = directory / "review.json"
            review = json.loads(review_path.read_text())
            plan = json.loads((directory / "inputs.json").read_text())["input_cases"]
            for case, draft in review["cases"].items():
                variant = plan[case]
                draft["expected_error_type"] = "InsertHallucination" if variant and variant["id"] == "wrong_value" else "None"
            write_json(review_path, review)
            report = score(directory, review_path)
            self.assertEqual(report["overall"]["fn"], 1)
            self.assertEqual(report["synthetic_input_outcomes"],
                             {"target_error_observed": 1, "no_error_observed": 1})


if __name__ == "__main__":
    unittest.main()
