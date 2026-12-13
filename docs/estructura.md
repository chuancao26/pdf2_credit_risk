# Organización del proyecto

El [flujo del perfil](prompts_perfil_v2.md) vincula la predicción con los valores
registrados y el ranking SHAP global. El Explicador devuelve el razonamiento y
la narrativa por separado. En el [experimento cruzado](../deployments/modal/profile_867.md),
los otros dos modelos verifican cada explicación auditable con la evidencia
original. La comprobación local con DeepSeek por API usa el mismo contrato de
perfil.

| Ubicación | Contenido |
|---|---|
| `artifacts/predictive/` | Paquetes y registros de procedencia del modelo predictivo |
| `configs/experiments/` | Variantes de evidencia usadas para el perfil 867 |
| `prompts/` | Instrucciones del Explicador y del Verificador |
| `src/credit_xai/` | Preparación de evidencia, validación de respuestas y métricas |
| `deployments/modal/` | Ejecución y documentación del experimento cruzado |
| `experiments/runs/` | Registros y resultados locales de las ejecuciones, excluidos de Git |
| `tools/revision_ciega/` | Revisión local de las explicaciones frente a la evidencia original |
| `legacy/exploratory/` | Datos y resultados históricos del flujo por API |
| `tests/` | Pruebas locales de los contratos y de los flujos explicativos |

La corrida cruzada usa los resultados del modelo predictivo guardado, con una
puntuación y un umbral fijos para el perfil original. Los verificadores reciben
ese perfil, el glosario y el ranking global. Las alteraciones se aplican a la
evidencia que recibe el Explicador. Los resultados respecto a la condición de
entrada se calculan a partir de los veredictos. La revisión ciega posterior
anota errores en la narrativa y el razonamiento.

Las exportaciones locales de las ejecuciones retiradas se conservan en
`experiments/runs/` como respaldo. Los pesos y datos históricos del flujo API
se pueden consultar en `legacy/exploratory/`. Los comandos que escriben
resultados históricos deben ejecutarse sobre una copia de trabajo.

El [README principal](../README.md) conserva las instrucciones del modelo
predictivo y del orquestador histórico de DeepSeek.
