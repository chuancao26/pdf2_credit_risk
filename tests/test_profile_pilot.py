"""Pruebas del flujo cruzado, sin inferencia ni conexión con Modal."""

from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from credit_xai.generation.profile_pilot import ProfilePilot
from credit_xai.generation.prepare_profile import definition
from credit_xai.generation.profile_protocol import PROFILE_DIMENSIONS
from credit_xai.generation.reasoning_response import split_thinking


class ProfilePilotTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "run"
        self.evidence = {
            "profile": {"test_position": 867, "values": {"LIMIT_BAL": 50000, "PAY_AMT1": 2200, "PAY_0": -1}},
            "prediction": {"score": .36371028, "threshold": .54, "predicted_class": 0,
                           "output_scale": "uncalibrated_sigmoid_score"},
            "scope": "profile_global_context",
            "population_reference": {"quartiles": {"PAY_AMT1": {"p50_mediana": 2100}}},
            "programmatic_checks": {"score_threshold_relation": "below"},
            "global": {
                "ranking": [{"feature": feature, "rank": i, "mean_abs_shap": .3 / i}
                            for i, feature in enumerate(("PAY_0", "PAY_AMT1", "LIMIT_BAL"), 1)],
                "required_features": ["PAY_0", "PAY_AMT1", "LIMIT_BAL"], "sample": {"n": 100},
                "aggregation": "mean_absolute_shap",
            },
            "limits": ["Sin atribución individual."],
            "feature_dictionary": {feature: definition(feature)
                                   for feature in ("LIMIT_BAL", "PAY_AMT1", "PAY_0")},
        }
        evidence_patch = patch("credit_xai.generation.profile_pilot.load_profile", return_value=self.evidence)
        evidence_patch.start()
        self.addCleanup(evidence_patch.stop)

    def test_each_mutation_changes_only_its_single_gold_fragment(self):
        pilot = ProfilePilot(self.output, "pilot")
        self.assertEqual(set(Counter(x["mutation"] for x in pilot.labels.values()).values()), {5})
        self.assertEqual(len(pilot.labels), 30)
        controls = {v["base"]: pilot.cases[k] for k, v in pilot.labels.items() if not v["has_error"]}
        self.assertEqual(len(controls), 5)
        for key, label in pilot.labels.items():
            if label["has_error"]:
                control = controls[label["base"]]
                expected = control["narrative"].replace(label["before"], label["after"], 1)
                self.assertEqual(pilot.cases[key], {**control, "narrative": expected})
                self.assertEqual(sum(label["dimensions"].values()), 1)

    def test_cross_pilot_same_draft_one_revision_and_conservative_f1(self):
        pilot = ProfilePilot(self.output, "pilot")
        clean = next(k for k, v in pilot.labels.items() if not v["has_error"])
        drafts = {}
        attempted = []
        exemplar = {**pilot.cases[clean], "checks_summary": [
            {"check": "salida del predictor", "status": "consistent",
             "evidence_paths": ["/prediction"], "note": "Comprobación simulada."},
        ]}

        def backend(family, requests, _config):
            for request in requests:
                identifier = request["request_id"]
                attempted.append(identifier)
                payload = json.loads(request["messages"][-1]["content"].split("\n\nDATOS JSON:\n")[-1])
                valid = {"request_id": identifier, "finish_reason": "stop", "reasoning": "Simulación"}
                if identifier.startswith(("initial_", "refine_")):
                    if identifier.startswith("refine_"):
                        self.assertEqual(set(payload), {"evidence", "draft", "feedback"})
                    self.assertEqual(payload["evidence"], pilot.explainer_evidence)
                    yield {**valid, "final": json.dumps(exemplar)}
                    continue

                self.assertEqual(set(payload), {"evidence", "draft"})
                dimensions = {d: {"status": "pass", "checked_claims": 1, "findings": [],
                                  "missing_evidence": []} for d in PROFILE_DIMENSIONS}
                if identifier.startswith("synthetic_"):
                    label = pilot.labels[identifier[-8:]]
                    if label["mutation"] == "wrong_profile_amount":
                        yield {**valid, "finish_reason": "length"}
                        continue
                    if label["has_error"]:
                        dimensions[label["dimension"]].update(
                            self.finding(label["after"], label["evidence_path"]),
                        )
                elif identifier.startswith("audit_"):
                    self.assertNotIn(f"audit_{family}_{family}", identifier)
                    natural = identifier.removeprefix("audit_").removesuffix(f"_{family}_{request['seed']}")
                    drafts.setdefault((natural, request["seed"]), []).append(payload["draft"])
                    if identifier == "audit_qwen3_gpt_oss_42":
                        quote = exemplar["narrative"].split(".")[0]
                        dimensions["numeric_accuracy"].update(self.finding(quote, "/prediction"))
                yield {**valid, "final": json.dumps({
                    "schema_version": "profile-verification/2", "dimensions": dimensions,
                })}

        with patch("builtins.print"):
            result = pilot.run(backend)
        self.assertEqual(result["responses_saved"], 182)
        self.assertEqual(result["planned_max_requests"], 300)
        self.assertEqual(len(attempted), len(set(attempted)))
        self.assertEqual(len(drafts), 30)
        self.assertTrue(all(len(group) == 2 and group[0] == group[1] for group in drafts.values()))
        self.assertEqual(len(result["natural"]), 6)
        self.assertEqual(result["natural"]["qwen3->gpt_oss"]["correction_attempted"], 1)
        self.assertEqual(result["natural_traces"]["qwen3_gpt_oss_42"]["final_status"], "accept")
        for synthetic in result["synthetic"].values():
            overall = synthetic["overall"]
            self.assertEqual((overall["tp"], overall["tn"], overall["abstain_positive"]), (20, 5, 5))
            self.assertAlmostEqual(overall["f1_conservative"], 40 / 45)
            self.assertIsNone(synthetic["dimensions"]["coverage"]["f1_conservative"])

    def test_resume_preserves_invalid_results_and_only_sends_pending(self):
        pilot = ProfilePilot(self.output, "smoke")
        sent = []

        def interrupted(_family, requests, _config):
            request_id = requests[0]["request_id"]
            sent.append(request_id)
            yield {"request_id": request_id, "finish_reason": "length"}
            raise RuntimeError("Interrupción simulada")

        def backend(_family, requests, _config):
            for request in requests:
                request_id = request["request_id"]
                self.assertNotIn(request_id, sent)
                yield {"request_id": request_id, "finish_reason": "length"}

        with patch("builtins.print"), self.assertRaisesRegex(RuntimeError, "Interrupción"):
            pilot.run(interrupted)
        with patch("builtins.print"):
            result = ProfilePilot(self.output, "smoke", resume=True).run(backend)
        self.assertEqual(result["planned_max_requests"], 15)
        self.assertEqual(result["responses_saved"], 9)
        self.assertEqual(result["natural"]["qwen3->gpt_oss"]["initial"]["invalid_initial_explanation"], 1)
        self.assertEqual(result["synthetic"]["qwen3"]["overall"]["abstain_positive"], 1)

    @staticmethod
    def finding(quote, path):
        return {"status": "fail", "findings": [{"draft_path": "/narrative", "quote": quote,
                "evidence_paths": [path], "reason": "Motivo de prueba", "correction": "Corrección de prueba"}]}

    def test_thinking_separation_accepts_prefill_and_requires_end_tag(self):
        self.assertEqual(split_thinking("Auditoría</think>\n{}"), ("Auditoría", "{}"))
        self.assertEqual(split_thinking("<think>Auditoría</think>\n{}"), ("Auditoría", "{}"))
        self.assertEqual(split_thinking("{}"), ("", ""))
