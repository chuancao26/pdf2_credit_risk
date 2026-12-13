"""Pruebas de aceptación locales con transporte vLLM simulado."""

from collections import Counter
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from credit_xai.generation.profile_protocol import evidence_for_agents
from credit_xai.profile_cross.audit import check_export, execute_batches, pending_requests, record_reader, save, seal_export
from credit_xai.profile_cross.protocol import digest, interpret, make_plan, phase_requests
from credit_xai.profile_cross.report import approve, blind_packet, check_approval, score, technical_report


def planned_fixture(mode):
    # Conserva los valores que las variantes esperan sin requerir el ZIP predictivo.
    values = {"PAY_0": -1, "LIMIT_BAL": 50000.0, "PAY_AMT1": 2321.0, "PAY_2": 0, "BILL_AMT1": 8700.0}
    evidence = {
        "scope": "profile_global_context",
        "provenance": {"predictive_run_id": "fixture"},
        "profile": {"test_position": 867, "values": values},
        "prediction": {"score": 0.36371028, "threshold": 0.5400000000000001, "predicted_class": 0},
        "global": {"sample": {"n": 4000}, "aggregation": "mean_absolute_shap", "required_features": list(values),
                   "ranking": [{"feature": key, "rank": i, "mean_abs_shap": 0.1 / i}
                               for i, key in enumerate(values, 1)]},
        "feature_dictionary": {},
    }
    with patch("credit_xai.profile_cross.protocol.load_profile", return_value=evidence):
        return make_plan(mode)


class TestProfileCross(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = planned_fixture("main")

    def test_main_plan_counts_balance_and_pairing(self):
        plan = self.plan
        self.assertEqual(plan, planned_fixture("main"))
        target = {r["id"]: r["target_error_type"] for r in plan["synthetic_inputs"]["cases"]}
        self.assertEqual(len(plan["phase_order"]), 6)
        draft = {"cot": "Comprobación {EXPLANATION} literal", "narrative": "Narrativa {COT} literal"}
        calls = Counter()
        generated = {}
        verified = {}
        for phase in plan["phase_order"]:
            role, model = phase.split("-")
            requests = phase_requests(plan, phase, lambda _, key: generated[key])
            if role == "explainer":
                self.assertEqual(len(requests), 100)
                variants = Counter(plan["cases"][r["id"]]["variant"] for r in requests)
                self.assertEqual(variants.pop(None), 50)
                self.assertEqual(set(variants.values()), {5})
                self.assertEqual(set(variants), set(target))
                self.assertEqual(set(Counter(target[k] for k in variants).values()), {2})
                for r in requests:
                    case = plan["cases"][r["id"]]
                    rendered = "\n".join(m["content"] for m in r["messages"])
                    original = json.dumps(evidence_for_agents(plan["evidence"]), ensure_ascii=False)
                    self.assertEqual(original in rendered, case["variant"] is None)
                    generated[r["id"]] = {"draft": draft}
            else:
                self.assertEqual(len(requests), 200)
                for r in requests:
                    exp = plan["cases"][r["id"]]["explainer"]
                    self.assertNotEqual(exp, model)
                    self.assertEqual("structured_final" in r, model == "deepseek")
                    calls[(exp, model)] += 1
                    rendered = "\n".join(m["content"] for m in r["messages"])
                    original = json.dumps(evidence_for_agents(plan["evidence"]), ensure_ascii=False)
                    self.assertIn(original, rendered)
                    self.assertIn(f"\nCoT\n{draft['cot']}\n\nExplanation\n{draft['narrative']}", rendered)
                    verified.setdefault(r["id"], set()).add(r["draft_sha256"])
        self.assertEqual(list(calls.values()), [100] * 6)
        self.assertEqual(verified, {key: {digest(draft)} for key in generated})

    def test_native_formats_and_invalid_abstentions(self):
        qwen = interpret({"role": "explainer", "model": "qwen"},
                         {"finish_reason": "stop", "text": "<think>Razón</think>Texto"})
        self.assertEqual(qwen["draft"], {"cot": "Razón", "narrative": "Texto"})
        gpt = interpret({"role": "explainer", "model": "gpt"}, {"finish_reason": "stop", "text":
                        "<|channel|>analysis<|message|>R<|end|><|start|>assistant<|channel|>final<|message|>T"})
        self.assertEqual(gpt["draft"], {"cot": "R", "narrative": "T"})
        deepseek = interpret({"role": "explainer", "model": "deepseek"},
                             {"finish_reason": "length", "text": "Razón incompleta", "prompt_has_open_think": True})
        self.assertEqual(deepseek["status"], "truncated")
        self.assertNotIn("draft", deepseek)
        qwen_truncated = interpret({"role": "explainer", "model": "qwen"},
                                   {"finish_reason": "length", "text": "<think>R</think>Texto parcial"})
        self.assertEqual(qwen_truncated["draft"]["narrative"], "Texto parcial")
        invalid = interpret({"role": "verifier", "model": "qwen"},
                            {"finish_reason": "stop", "text": "<think>R</think>\n```json\n{}\n```"})
        self.assertEqual(invalid["status"], "invalid")
        self.assertEqual(invalid["final"], "\n```json\n{}\n```")
        self.assertNotIn("verdict", invalid)

    def test_resume_and_budget_technical_checks(self):
        plan = planned_fixture("technical")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save(root / "plan.json", plan)
            seen = Counter()
            for phase in plan["phase_order"]:
                requests = phase_requests(plan, phase, record_reader(root))

                def run(batch):
                    seen.update((phase, req["id"]) for req in batch)
                    if phase == "explainer-qwen" and len(batch) > 4:
                        raise MemoryError("OOM")
                    return [mock_response(r) for r in batch]

                if phase == "explainer-qwen":
                    status = self.execute(root, phase, requests, run, "-first", 8, MemoryError)
                    self.assertTrue(status["interrupted"])
                    self.assertEqual(len(pending_requests(root, phase, requests)), 1)
                self.execute(root, phase, requests, run, "-last", oom=MemoryError)
            self.assertTrue(all(n == 1 for (phase, _), n in seen.items() if phase != "explainer-qwen"))
            self.assertEqual(len(list((root / "records" / "explainer-qwen").glob("*.json"))), 9)
            seal_export(root)
            result = technical_report(root)
            self.assertTrue(result["passed"])
            self.assertTrue(result["resumed_without_duplicate_requests"])
            self.assertEqual(len(result["valid_verdicts_per_pair"]), 6)
            self.assertEqual([r["valid"] for r in result["missing_cot"].values()], [1, 1, 1])
            self.assertEqual(sum(r["target"] for r in result["projection"]), 900)
            with self.assertRaises(FileNotFoundError):
                check_approval(root / "approval.json", self.plan, "im-simulated")
            approve(root, root / "approval.json", "Aprobación simulada")
            check_approval(root / "approval.json", self.plan, "im-simulated")
            modified = deepcopy(self.plan)
            modified["prompts"]["verifier"] += "\nUna modificación"
            with self.assertRaisesRegex(ValueError, "aprobación no coincide"):
                check_approval(root / "approval.json", modified, "im-simulated")

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Matplotlib se requiere para probar los gráficos")
    def test_complete_main_rebuild_from_audit_and_blind_labels(self):
        plan = self.plan
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save(root / "plan.json", plan)
            for phase in plan["phase_order"]:
                requests = phase_requests(plan, phase, record_reader(root))
                self.execute(root, phase, requests, lambda batch: [mock_response(r) for r in batch], "-main")
            seal_export(root)
            packet, keys = blind_packet(root, root / "blind.json")
            self.assertEqual(set(packet), {"schema", "evidence", "cases"})
            self.assertEqual(len(packet["cases"]), 297)
            for review_id, label in packet["cases"].items():
                key, _ = keys[review_id]
                label.update(error_type="OmitFeature" if key.endswith("002") else "None", notes="Comparación simulada")
            save(root / "labels.json", packet)
            result = score(root, root / "labels.json", root / "report")
            for row in result["detection"]:
                self.assertEqual(row["planned"], 100)
                self.assertEqual(row["auditable"], 99)
                self.assertEqual(row["abstain_positive"], 1)
                self.assertEqual(row["recall_N"], 1)
                self.assertEqual(row["recall"], 0.0)
                self.assertEqual(row["accuracy_n"], 98)
            paired = [r for r in result["paired_comparisons"] if r["measure"] == "detection"]
            self.assertEqual([r["pairs"] for r in paired], [99] * 3)
            self.assertTrue((root / "report/detection.pdf").exists())
            self.assertTrue((root / "report/diagnosis.tex").exists())
            self.assertTrue((root / "report/presentation.md").exists())
            (root / "records/explainer-qwen/qwen-002.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "integridad"):
                check_export(root)

    @staticmethod
    def execute(root, phase, requests, infer, suffix, stop=None, oom=MemoryError):
        attempt = phase + suffix
        outcome = execute_batches(root, phase, requests, infer, lambda: None, attempt, [8, 4, 2],
                                  lambda e: isinstance(e, oom), stop)
        save(root / "attempts" / f"{attempt}.json",
             {"phase": phase, "state": "interrupted" if outcome["interrupted"] else "completed",
              "modal_image_id": "im-simulated", "wall_seconds": 12,
              "loads": [{"seconds": 5, "active": 8, "status": "completed"}]})
        return outcome


def mock_response(request):
    role, model, key = (request[k] for k in ("role", "model", "id"))
    reasoning = "Comprobación simulada"
    if role == "explainer":
        final = f"Narrativa simulada {key}"
    else:
        missing = key.startswith("missing-cot-")
        final = json.dumps({"confidence": .8, "verdict": "reject" if missing else "accept",
                            "justification": "Comprobación", "error type": "MissingCoT" if missing else "None"})
    finish = "stop"
    if key.endswith("100") and role == "explainer":
        finish, final = "length", ""
    if key.endswith("002") and role == "verifier":
        final = "JSON roto"
    if model == "gpt":
        text = f"<|channel|>analysis<|message|>{reasoning}<|end|>"
        if final:
            text += f"<|start|>assistant<|channel|>final<|message|>{final}"
    elif model == "deepseek":
        text = f"{reasoning}</think>{final}"
    else:
        text = f"<think>{reasoning}</think>{final}"
    return {"finish_reason": finish, "text": text, "prompt_has_open_think": model == "deepseek",
            "usage": {"prompt_tokens": 120, "completion_tokens": 90}}
