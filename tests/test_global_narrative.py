"""Preparación global sin GPU ni llamadas a LLMs."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from credit_xai.generation.prepare_global import load_evidence, prepare


class GlobalNarrativeTest(unittest.TestCase):
    def source(self, root, scores=None, csv=None):
        scores = scores or {"PAY_0": 0.08, "LIMIT_BAL": 0.04}
        source = root / "predictive"
        source.mkdir()
        data = {"feature_names": list(scores), "n_muestras_evaluadas": 100,
                "importancia_global_mean_abs_shap": scores,
                "importancia_global_promedio_con_signo": {name: -0.02 for name in scores},
                "threshold_clasificacion": 0.54, "shap_expected_value": 0.32}
        (source / "shap_global.json").write_text(json.dumps(data))
        (source / "ejecucion.json").write_text(json.dumps({"run_id": "predictive-fixed"}))
        if csv is not None:
            (source / "importancia_global.csv").write_text(csv)
        manifest = {p.name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
                    for p in source.iterdir()}
        (source / "manifest.json").write_text(json.dumps(manifest))
        return source

    def test_preparation_preserves_source_and_excludes_local_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = self.source(root)
            before = {p.name: p.read_bytes() for p in source.iterdir()}
            record = prepare(source, root / "prepared", top_k=2)
            evidence = json.loads((root / "prepared/global_evidence.json").read_text())
            self.assertTrue(evidence["provenance"]["manifest_verified_for_inputs"])
            self.assertEqual(record["status"], "prepared_without_inference")
            self.assertNotIn("threshold_clasificacion", evidence)
            self.assertNotIn("importancia_global_promedio_con_signo", evidence)
            self.assertNotIn("clase_real", evidence)
            self.assertIn("EVIDENCIA GLOBAL:", (root / "prepared/explainer_prompt.txt").read_text())
            self.assertEqual(before, {p.name: p.read_bytes() for p in source.iterdir()})
            with self.assertRaises(FileExistsError):
                prepare(source, root / "prepared", top_k=2)

    def test_csv_retains_precision_and_orders_before_rounding(self):
        with tempfile.TemporaryDirectory() as temp:
            source = self.source(Path(temp), {"A": 0.04, "B": 0.04},
                                 "feature,mean_abs_shap\nA,0.04001\nB,0.04004\n")
            evidence = load_evidence(source, 1)
            self.assertEqual(evidence["required_features"], ["B"])
            self.assertEqual(evidence["ranking"][0]["mean_abs_shap"], 0.04004)

    def test_zip_matches_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = self.source(root)
            archive = root / "predictive.zip"
            with zipfile.ZipFile(archive, "w") as stream:
                for path in source.iterdir():
                    stream.write(path, path.name)
            self.assertEqual(load_evidence(source, 2), load_evidence(archive, 2))

    def test_rejects_tampered_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            source = self.source(Path(temp))
            with (source / "shap_global.json").open("a") as stream:
                stream.write(" ")
            with self.assertRaisesRegex(ValueError, "manifiesto"):
                load_evidence(source, 2)

    def test_rejects_incompatible_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            source = self.source(Path(temp), csv="feature,mean_abs_shap\nPAY_0,0.5\nLIMIT_BAL,0.04\n")
            with self.assertRaisesRegex(ValueError, "incompatibles"):
                load_evidence(source, 2)

    def test_ties_at_boundary_are_kept(self):
        with tempfile.TemporaryDirectory() as temp:
            source = self.source(Path(temp), {"A": 0.1, "B": 0.1, "C": 0.02})
            evidence = load_evidence(source, 1)
            self.assertEqual(evidence["required_features"], ["A", "B"])
            self.assertEqual([r["rank"] for r in evidence["ranking"]], [1, 1, 3])

    def test_rejects_invalid_importance(self):
        for bad in (-0.1, float("nan"), float("inf"), True):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as temp:
                source = self.source(Path(temp), {"PAY_0": bad})
                with self.assertRaises(ValueError):
                    load_evidence(source, 1)


if __name__ == "__main__":
    unittest.main()
