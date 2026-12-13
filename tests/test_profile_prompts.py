"""Preparación del perfil, inyección de prompts y contratos de salida."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from credit_xai.generation.experiment import sha256, write_json
from credit_xai.generation.prepare_profile import load_profile, prepare
from credit_xai.generation.profile_protocol import (
    build_messages, parse_explainer_output, parse_profile_verdict, strict_json,
)


class ProfilePromptsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        write_json(self.source / "ejecucion.json", {"run_id": "unit-profile"})
        write_json(self.source / "shap_global.json", {"feature_names": ["PAY_0", "LIMIT_BAL"],
            "n_muestras_evaluadas": 100, "importancia_global_mean_abs_shap": {"PAY_0": .08, "LIMIT_BAL": .04}})
        write_json(self.source / "profile.json", {"run_id": "unit-profile", "indice_cliente_test": 0,
            "fila_fuente_0based": 8, "probabilidad_default": .12, "threshold_clasificacion": .54,
            "clase_predicha": 0, "clase_real": 1, "perfil_riesgo": "Minimo",
            "perfil_cliente_real": {"PAY_0": -2, "LIMIT_BAL": 500},
            "shap_local": {"PAY_0": -.2, "LIMIT_BAL": .1}, "top_5_factores_impacto": [{"feature": "PAY_0", "shap_value": -.2}]})
        write_json(self.source / "umbral.json", {"threshold": .54, "criterio": "unit-test", "calibracion_probabilidades": False})
        (self.source / "predicciones_test.csv").write_text("split,posicion_split,fila_fuente_0based,score_default,clase_predicha,threshold,target\ntest,0,8,0.12001234,0,0.54,1\n")
        self.rehash()
        self.evidence = load_profile(self.source, "profile.json", top_k=2)
        self.draft = {
            "cot": "La puntuación está por debajo del umbral.",
            "narrative": "El modelo predijo la clase 0.",
        }

    def rehash(self):
        write_json(self.source / "manifest.json", {p.name: {"sha256": sha256(p.read_bytes()), "bytes": p.stat().st_size}
                 for p in self.source.iterdir() if p.is_file() and p.name != "manifest.json"})

    def test_profile_uses_precise_output_and_excludes_local_and_true_labels(self):
        self.assertEqual(self.evidence["prediction"]["score"], .12001234)
        def check(value):
            if isinstance(value, dict):
                self.assertFalse(set(value) & {"shap_local", "top_5_factores_impacto", "clase_real", "target", "perfil_riesgo", "shap_expected_value"})
                for item in value.values():
                    check(item)
            elif isinstance(value, list):
                for item in value:
                    check(item)
        check(self.evidence)
        pay = self.evidence["feature_dictionary"]["PAY_0"]
        self.assertIn("septiembre de 2005", pay["description"])
        self.assertIn("−1 = pago puntual", pay["codes"])
        self.assertIn("no especifica el significado de 0 y −2", pay["codes"])

    def test_tampering_and_cross_run_profiles_are_rejected(self):
        p = self.source / "profile.json"
        p.write_text(p.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "manifiesto"):
            load_profile(self.source, "profile.json", 2)
        data = json.loads(p.read_text()); data["run_id"] = "other-run"
        write_json(p, data); self.rehash()
        with self.assertRaisesRegex(ValueError, "otra ejecución"):
            load_profile(self.source, "profile.json", 2)

    def test_classification_mismatch_rejected_even_with_valid_hash(self):
        p = self.source / "profile.json"
        data = json.loads(p.read_text()); data["clase_predicha"] = 1
        write_json(p, data); self.rehash()
        with self.assertRaisesRegex(ValueError, "Clasificación"):
            load_profile(self.source, "profile.json", 2)

    def test_preparation_snapshots_instructions_and_never_overwrites(self):
        out = self.root / "out"
        record = prepare(self.source, "profile.json", out, 2)
        for name, digest in record["files_sha256"].items():
            self.assertEqual(sha256((out/name).read_bytes()), digest)
        messages = json.loads((out / "explainer_qwen3_messages.json").read_text(encoding="utf-8"))
        self.assertIn("los 2 primeros factores", messages[0]["content"])
        self.assertIn("{XAI_CONTENT}", (out / "explainer_instructions.txt").read_text(encoding="utf-8"))
        with self.assertRaises(FileExistsError):
            prepare(self.source, "profile.json", out, 2)

    def test_qwen_and_deepseek_get_same_zero_shot_task_with_native_roles(self):
        qwen = build_messages("explainer", "qwen3", self.evidence)
        deepseek = build_messages("explainer", "deepseek_r1_distill", self.evidence)
        self.assertEqual([m["role"] for m in qwen], ["system", "user"])
        self.assertEqual([m["role"] for m in deepseek], ["user"])
        evidence = json.loads(qwen[1]["content"].removeprefix("XAI Content\n"))
        self.assertEqual(set(evidence), {"profile", "global", "prediction", "feature_dictionary"})
        self.assertEqual(evidence["profile"], {"values": self.evidence["profile"]["values"]})
        self.assertEqual(set(evidence["global"]), {"sample", "aggregation", "ranking"})
        self.assertEqual(evidence["global"]["ranking"], self.evidence["global"]["ranking"])
        self.assertEqual(evidence["prediction"], {
            "score": .12001234, "threshold": .54, "predicted_class": 0,
        })
        self.assertIn("Crédito otorgado", evidence["feature_dictionary"]["LIMIT_BAL"]["description"])
        self.assertIn(qwen[1]["content"], deepseek[0]["content"])
        self.assertIn("<think>...</think>", qwen[0]["content"])
        with self.assertRaisesRegex(ValueError, "zero-shot"):
            build_messages("explainer", "qwen3", self.evidence, self.draft)

    def test_verifier_receives_common_evidence_and_separate_text_sections(self):
        for family in ("qwen3", "gpt_oss", "deepseek_r1_distill"):
            with self.subTest(family=family):
                explainer = build_messages("explainer", family, self.evidence)
                verifier = build_messages("verifier", family, self.evidence, self.draft)
                evidence = explainer[-1]["content"].partition("XAI Content\n")[2].strip()
                self.assertIn(
                    f"XAI Content\n{evidence}\n\nCoT\n{self.draft['cot']}\n\n"
                    f"Explanation\n{self.draft['narrative']}",
                    verifier[-1]["content"],
                )

    def test_explanation_parsing_preserves_missing_cot_for_the_verifier(self):
        narrative = self.draft["narrative"]
        cot = self.draft["cot"]
        self.assertEqual(parse_explainer_output(f"<think>{cot}</think>\n{narrative}"), self.draft)
        self.assertEqual(parse_explainer_output(f"{cot}</think>\n{narrative}"), self.draft)
        for output in (narrative, f"<think> </think>\n{narrative}"):
            draft = parse_explainer_output(output)
            messages = build_messages("verifier", "qwen3", self.evidence, draft)
            self.assertIn(f"CoT\n\n\nExplanation\n{narrative}", messages[-1]["content"])
            self.assertIn("MissingCoT", messages[0]["content"])
        for output in ("", "<think>sin cierre", "<think>sin narrativa</think>"):
            with self.assertRaises(ValueError):
                parse_explainer_output(output)

    def test_placeholders_inside_explanation_are_treated_as_data(self):
        draft = {"cot": "{EXPLANATION}", "narrative": "{COT}"}
        messages = build_messages("verifier", "qwen3", self.evidence, draft)
        self.assertIn("CoT\n{EXPLANATION}\n\nExplanation\n{COT}", messages[-1]["content"])

    def test_local_attributions_fail_before_building_messages(self):
        self.evidence["shap_local"] = {"PAY_0": .9}
        with self.assertRaisesRegex(ValueError, "exclusivamente"):
            build_messages("explainer", "qwen3", self.evidence)

    def test_rejects_duplicate_keys_and_nonjson_outputs(self):
        for raw in ['{"a":1,"a":2}', '{"a":NaN}', '{} extra', '```json\n{}\n```']:
            with self.assertRaises(ValueError):
                strict_json(raw)

    def test_verdict_contract(self):
        accepted = {"confidence": .95, "verdict": "accept", "justification": "Coincide con la evidencia.",
                    "error type": "None"}
        self.assertEqual(parse_profile_verdict(json.dumps(accepted)), accepted)
        missing = {**accepted, "verdict": "reject", "error type": "MissingCoT",
                   "justification": "La sección CoT está vacía."}
        self.assertEqual(parse_profile_verdict(json.dumps(missing)), missing)
        for change in ({"confidence": True}, {"confidence": 1.01}, {"confidence": "0.8"},
                       {"verdict": "undetermined"}, {"verdict": "reject"},
                       {"error type": "MissingCoT"}, {"justification": ""}, {"extra": None}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                parse_profile_verdict(json.dumps(accepted | change))


if __name__ == "__main__":
    unittest.main()
