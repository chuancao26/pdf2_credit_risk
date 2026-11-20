"""Integración sin red: modelo pequeño y datos sintéticos, nunca resultados de tesis."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]

BOOTSTRAP = r'''
import runpy, sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
import ucimlrepo
import rtdl_revisiting_models as rtdl
torch.set_num_threads(1)
rng = np.random.default_rng(123)
frame = pd.DataFrame(rng.normal(size=(320, 23)), columns=[f"X{i}" for i in range(1,24)])
for index in [2,3,4,6,7,8,9,10,11]:
    frame[f"X{index}"] = rng.integers(1,3,size=320)
target = pd.DataFrame({"target": rng.binomial(1,0.25,size=320)})
frame.iloc[-1] = frame.iloc[0]
target.iloc[-1] = 1 - target.iloc[0]
ucimlrepo.fetch_ucirepo = lambda **kw: SimpleNamespace(data=SimpleNamespace(
    features=frame, targets=target, ids=pd.DataFrame({"ID": np.arange(1,321)})))
defaults = rtdl.FTTransformer.get_default_kwargs()
defaults.update(n_blocks=1, d_block=16, attention_n_heads=2, _is_default=False)
rtdl.FTTransformer.get_default_kwargs = staticmethod(lambda: defaults)
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
'''


class PipelineEvidenceTest(unittest.TestCase):
    def execute(self, output, *options):
        return subprocess.run([sys.executable, "-B", "-c", BOOTSTRAP, str(ROOT / "model.py"),
                               "--output-dir", str(output), "--epochs", "1", *options],
                              cwd=ROOT, text=True, capture_output=True, timeout=180)

    def test_full_pipeline_checkpoint_and_mismatched_data(self):
        import numpy as np
        import pandas as pd
        from sklearn.metrics import f1_score, roc_auc_score

        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            result = self.execute(output / "full")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            run = next((output / "full").iterdir())
            if run.suffix == ".zip":
                run = run.with_suffix("")
            meta = json.loads((run / "ejecucion.json").read_text())
            self.assertEqual(meta["estado"], "completado")
            predictions = pd.read_csv(run / "predicciones_test.csv")
            metrics = json.loads((run / "metricas.json").read_text())["test"]
            self.assertAlmostEqual(metrics["auc"], roc_auc_score(predictions.target, predictions.score_default))
            self.assertAlmostEqual(metrics["f1"], f1_score(predictions.target, predictions.clase_predicha))
            splits = pd.read_csv(run / "particiones.csv")
            self.assertEqual(len(splits), 319)
            self.assertEqual(splits.fila_fuente_0based.nunique(), 319)
            self.assertEqual(splits.uci_ID.nunique(), 319)
            cleaning = json.loads((run / "limpieza.json").read_text())
            self.assertEqual(cleaning["duplicados_eliminados"], 1)
            self.assertEqual(cleaning["grupos_mismo_X_etiqueta_distinta"], 1)
            self.assertNotIn(320, splits.uci_ID.to_list())
            with np.load(run / "shap_completo.npz") as values:
                np.testing.assert_allclose(values["expected_value"] + values["values"].sum(axis=1),
                                           values["probabilities"], atol=1e-5)
            profiles = json.loads((run / "perfiles_seleccionados.json").read_text())
            self.assertEqual(len(profiles), 5)
            self.assertTrue(all((run / p["archivo"]).is_file() for p in profiles))
            with zipfile.ZipFile(str(run) + ".zip") as archive:
                manifest = json.loads(archive.read("manifest.json"))
                for name, record in manifest.items():
                    self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), record["sha256"])
            (run / "resultado_adicional.txt").write_text("resultado posterior", encoding="utf-8")
            repack = subprocess.run([sys.executable, "-B", str(ROOT / "evidence.py"), "--pack", str(run)],
                                    text=True, capture_output=True)
            self.assertEqual(repack.returncode, 0, repack.stderr)
            with zipfile.ZipFile(str(run) + ".zip") as archive:
                self.assertIn("resultado_adicional.txt", json.loads(archive.read("manifest.json")))

            checkpoint = str(run / "ft_transformer_best.pt")
            result = self.execute(output / "reload", "--checkpoint", checkpoint, "--skip-shap")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            reload_run = next(p for p in (output / "reload").iterdir() if p.is_dir())
            reloaded = pd.read_csv(reload_run / "predicciones_test.csv")
            np.testing.assert_allclose(predictions.score_default, reloaded.score_default)
            self.assertFalse((reload_run / "historial_entrenamiento.csv").exists())

            result = self.execute(output / "mismatch", "--checkpoint", checkpoint, "--seed", "43", "--skip-shap")
            self.assertNotEqual(result.returncode, 0)
            failed_run = next(p for p in (output / "mismatch").iterdir() if p.is_dir())
            failure = json.loads((failed_run / "ejecucion.json").read_text())
            self.assertEqual(failure["estado"], "fallo")
            self.assertIn("incompatible", failure["error"])
            with zipfile.ZipFile(str(failed_run) + ".zip") as archive:
                self.assertIn("ejecucion.log", archive.namelist())


if __name__ == "__main__":
    unittest.main()
