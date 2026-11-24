# Detección de errores: global_qwen3_8b_verifier_dev_v1

Conjunto de desarrollo: 20 casos dependientes de dos plantillas y una misma evidencia. No es evaluación final.

| Método | TP | FN | FP | TN | Abstenciones | Precisión | Recall de errores | Cobertura de decisión |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reglas parciales | 8 | 0 | 0 | 0 | 12 | 100.0% | 50.0% | 40.0% |
| Qwen3-8B Verifier | 7 | 7 | 0 | 4 | 2 | 100.0% | 43.8% | 90.0% |

Positivo = narrativa con error. TP/FN/FP/TN incluyen solo decisiones; las abstenciones se muestran aparte. Recall = TP / todos los errores conocidos, incluidas abstenciones e inválidos. Precisión = TP / (TP + FP); — indica denominador cero. La cobertura mide decisiones emitidas, no cobertura de factores en la narrativa.

Las reglas no evalúan sustento semántico y pueden abstenerse. Un dictamen del LLM no sustituye la etiqueta de evaluación. Las narrativas naturales no entran en estas métricas.

Coincidencia exacta de las cuatro dimensiones del LLM: 35.0%. Un rechazo por una razón equivocada puede ser TP binario y fallar esta comprobación.

## Desglose del LLM por dimensión

| Dimensión | TP | FN | FP | TN | Abstenciones |
| --- | ---: | ---: | ---: | ---: | ---: |
| numeric_accuracy | 1 | 1 | 3 | 13 | 2 |
| ranking_fidelity | 1 | 1 | 0 | 16 | 2 |
| coverage | 0 | 2 | 4 | 12 | 2 |
| grounding | 4 | 4 | 0 | 10 | 2 |

## Narrativas originales (sin etiqueta independiente)

- rep_001_seed_42: pass. Ver detalle en `03_verifications/natural_001.json`.
- rep_002_seed_43: pass. Ver detalle en `03_verifications/natural_002.json`.
- rep_003_seed_44: pass. Ver detalle en `03_verifications/natural_003.json`.
