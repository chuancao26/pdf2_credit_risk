"""Contratos v2 y preparación sin etiquetas/SHAP local; sin inferencia simulada como resultado real."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from credit_xai.generation.experiment import sha256, write_json
from credit_xai.generation.prepare_profile import load_profile, prepare
from credit_xai.generation.profile_protocol import (PROFILE_DIMENSIONS, build_messages,
    parse_profile_verdict, resolve, strict_json, validate_explanation)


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
        write_json(self.source / "contexto_explicacion.json", {"modelo": {"shap_expected_value": .9},
            "estadisticas_poblacionales_train": {"tasa_base_default_pct": 90,
              "numericas": {"LIMIT_BAL": {"p25": 50, "p50_mediana": 100, "p75": 200}}}})
        (self.source / "predicciones_test.csv").write_text("split,posicion_split,fila_fuente_0based,score_default,clase_predicha,threshold,target\ntest,0,8,0.12001234,0,0.54,1\n")
        self.rehash()
        self.evidence = load_profile(self.source, "profile.json", top_k=2)
        self.draft = {"schema_version": "profile-explanation/2", "scope": "profile_global_context",
            "checks_summary": [{"check": "scope", "status": "consistent", "evidence_paths": ["/scope"], "note": "UNIT TEST ONLY"}],
            "narrative": "El perfil tiene un límite registrado de 500. No se explican impactos individuales.",
            "limitations": ["No hay SHAP local."]}

    def rehash(self):
        write_json(self.source / "manifest.json", {p.name: {"sha256": sha256(p.read_bytes()), "bytes": p.stat().st_size}
                 for p in self.source.iterdir() if p.is_file() and p.name != "manifest.json"})

    def verdict(self):
        return {"schema_version": "profile-verification/2", "dimensions": {
            d: {"status": "pass", "checked_claims": 1, "findings": [], "missing_evidence": []} for d in PROFILE_DIMENSIONS}}

    def test_profile_uses_precise_output_and_excludes_local_and_true_labels(self):
        self.assertEqual(self.evidence["prediction"]["score"], .12001234)
        self.assertEqual(self.evidence["programmatic_checks"]["population_comparisons"]["LIMIT_BAL"]["relation"], "above_p75")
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
        self.assertEqual((out / "explainer_instructions.txt").read_text(encoding="utf-8"),
                         messages[0]["content"])
        with self.assertRaises(FileExistsError):
            prepare(self.source, "profile.json", out, 2)

    def test_qwen_and_deepseek_get_same_zero_shot_task_with_native_roles(self):
        qwen = build_messages("explainer", "qwen3", self.evidence)
        deepseek = build_messages("explainer", "deepseek_r1_distill", self.evidence)
        self.assertEqual([m["role"] for m in qwen], ["system", "user"])
        self.assertEqual([m["role"] for m in deepseek], ["user"])
        payload = json.loads(qwen[1]["content"])
        self.assertEqual(set(payload), {"evidence"})
        evidence = payload["evidence"]
        self.assertEqual(set(evidence), {"scope", "profile", "global", "prediction"})
        self.assertEqual(evidence["profile"], {"values": self.evidence["profile"]["values"]})
        self.assertEqual(set(evidence["global"]), {"sample", "aggregation", "ranking"})
        self.assertEqual(evidence["global"]["ranking"], self.evidence["global"]["ranking"])
        self.assertEqual(evidence["prediction"], {
            "score": .12001234, "threshold": .54, "predicted_class": 0,
        })
        self.assertIn("Crédito otorgado, incluido el crédito individual y suplementario familiar (NT$)",
                      qwen[0]["content"])
        self.assertIn("Explica los 2 primeros factores", qwen[0]["content"])
        self.assertNotIn("{columnas}", qwen[0]["content"])
        self.assertEqual(json.loads(deepseek[0]["content"].split("\n\nDATOS JSON:\n")[-1]), payload)
        self.assertIn("razona paso a paso", qwen[0]["content"])
        with self.assertRaisesRegex(ValueError, "zero-shot"):
            build_messages("explainer", "qwen3", self.evidence, self.draft)

    def test_verifier_receives_only_evidence_and_structured_draft(self):
        messages = build_messages("verifier", "gpt_oss", self.evidence, self.draft)
        payload = json.loads(messages[1]["content"])
        self.assertEqual(set(payload), {"evidence", "draft"})
        self.assertIn("population_reference", payload["evidence"])
        self.assertNotIn('"status":"pass"', messages[0]["content"])

    def test_local_evidence_and_bad_draft_references_fail_before_inference(self):
        self.evidence["shap_local"] = {"PAY_0": .9}
        with self.assertRaisesRegex(ValueError, "exclusivamente"):
            build_messages("explainer", "qwen3", self.evidence)
        del self.evidence["shap_local"]
        self.draft["checks_summary"][0]["evidence_paths"] = ["/clase_real"]
        with self.assertRaisesRegex(ValueError, "inexistente"):
            validate_explanation(self.draft, self.evidence)

    def test_pointer_escaping_and_nonjson_outputs(self):
        self.assertEqual(resolve({"a/b": {"~key": [4]}}, "/a~1b/~0key/0"), 4)
        for pointer in ["/a~2b", "/missing", "https://example.com"]:
            with self.assertRaises(ValueError):
                resolve({}, pointer)
        for raw in ['{"a":1,"a":2}', '{"a":NaN}', '{} extra', '```json\n{}\n```']:
            with self.assertRaises(ValueError):
                strict_json(raw)

    def test_verdict_derived_locally_and_abstention_not_acceptance(self):
        v = self.verdict()
        self.assertEqual(parse_profile_verdict(json.dumps(v), self.draft, self.evidence)["decision"], "accept")
        v["dimensions"]["grounding"].update(status="insufficient_evidence", missing_evidence=["Definición no suministrada"])
        self.assertEqual(parse_profile_verdict(json.dumps(v), self.draft, self.evidence)["decision"], "undetermined")
        v["decision"] = "accept"
        with self.assertRaisesRegex(ValueError, "Contrato"):
            parse_profile_verdict(json.dumps(v), self.draft, self.evidence)

    def test_pass_without_reported_checks_is_invalid(self):
        v = self.verdict()
        v["dimensions"]["numeric_accuracy"]["checked_claims"] = 0
        with self.assertRaisesRegex(ValueError, "comprobación declarada"):
            parse_profile_verdict(json.dumps(v), self.draft, self.evidence)

    def test_wrong_quotes_paths_and_inconsistent_status_rejected(self):
        finding = {"draft_path": "/narrative", "quote": "un límite registrado de 500", "evidence_paths": ["/profile/values/LIMIT_BAL"],
                   "reason": "SIMULATED finding", "correction": "SIMULATED correction"}
        v = self.verdict()
        v["dimensions"]["numeric_accuracy"].update(status="fail", findings=[finding])
        self.assertEqual(parse_profile_verdict(json.dumps(v), self.draft, self.evidence)["decision"], "reject")
        for change in [{"quote": "not in draft"}, {"evidence_paths": ["/invented"]}, {"draft_path": "/limitations"}]:
            changed = copy.deepcopy(v); changed["dimensions"]["numeric_accuracy"]["findings"][0].update(change)
            with self.assertRaises(ValueError):
                parse_profile_verdict(json.dumps(changed), self.draft, self.evidence)


if __name__ == "__main__":
    unittest.main()
