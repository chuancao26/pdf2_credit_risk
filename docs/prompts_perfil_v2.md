# Prompts v2: perfil de usuario con contexto SHAP global

## Alcance acordado y estado

Se preparan narrativas sobre los datos registrados de un perfil, la salida del
modelo y su contexto de importancia global. El usuario confirmó expresamente
**solo perfil y SHAP global, sin explicar causas de su puntuación**. No se usan
SHAP locales, signos individuales, reconstrucción aditiva ni etiquetas reales.
Por tanto, el producto es un informe contextual del perfil y del modelo; no es
una explicación de las contribuciones a esa predicción individual.

Los prompts, los contratos y el lanzador cruzado están implementados y
comprobados localmente. La prueba de GPU se hace mediante
[`deployments/modal/profile_pilot.py`](../deployments/modal/README.md#piloto-cruzado-del-perfil-867-v2).

## Cambios de los prompts

| Parte | Versión global v1 | Perfil v2 |
| --- | --- | --- |
| Entrada | Ranking global y muestra | Perfil, SHAP global y predicción en JSON. Definiciones de columnas en el texto de las instrucciones del Explicador. |
| Explainer | Solo narrativa, thinking desactivado | Zero-shot CoT solicitado, razonamiento nativo y respuesta final separados |
| Respuesta final | Texto libre | Resumen auditable de comprobaciones, narrativa y límites |
| Verifier | Cuatro dimensiones, plantilla ejemplificada en pass | Meta-instrucción de auditoría con seis criterios, sin veredicto predeterminado |
| Hallazgos | Cita y motivo | Campo del borrador, cita, rutas de evidencia, motivo y corrección propuesta |
| Evidencia insuficiente | not_assessable | insufficient_evidence con datos faltantes explícitos |
| Decisión | Derivada por programa | También derivada por programa; nunca equivale a certificación bancaria |

El [Explainer](../prompts/explainer/profile_v2.txt) separa tres capas: hechos del
perfil, salidas del predictor y estadísticas globales. Puede informar que una
variable es globalmente importante y describir su valor en el perfil; debe evitar
concluir que ese valor incrementó o redujo el score del usuario.

El [Verifier](../prompts/verifier/profile_v2.txt) distribuye la auditoría entre
cifras, fidelidad de atribuciones globales, cobertura, sustento de afirmaciones,
coherencia del resumen y cumplimiento del alcance. El resumen del Explicador no
es evidencia independiente. Los estados, citas y rutas son validados por código;
la validación estructural no prueba que el diagnóstico sea correcto.

## Revisión para el piloto cruzado

La sección II del [artículo de Mermigkis et al.](https://arxiv.org/html/2604.12543v1)
guía la generación sin ejemplos, el procedimiento de auditoría y la preparación de
hallazgos para la corrección. Su plantilla SHAP publicada para ACS Income describe
importancias medias absolutas y después pide explicar la predicción individual.
Aquí el Explicador vincula valores registrados y posiciones globales como contexto
descriptivo. La narrativa incluye score, umbral, clase, muestra, variables exigidas
y límites de interpretación. El Explicador recibe la fila del perfil, el
ranking y una predicción con puntuación, umbral y clase predicha. El texto de
las instrucciones da el número de factores que debe explicar a partir del
ranking ordenado. Los números viajan con la precisión del artefacto. El texto
redondea al presentar y conserva más decimales cuando hace falta distinguirlos.

La asignación de errores sigue el criterio más específico. Una magnitud SHAP
incorrecta se etiqueta como exactitud numérica, una posición incorrecta como
fidelidad de atribuciones y una atribución individual inferida del ranking global
como incumplimiento del alcance. Una omisión de contenido obligatorio queda en
cobertura. El contrato rechaza `pass` si `checked_claims` vale cero. Esa cifra
recoge las comprobaciones declaradas por el Verificador y requiere evaluación
independiente para determinar si fueron correctas.

Ambos prompts y el texto visible para el analista están en español. Las claves,
estados e identificadores técnicos conservan su forma original para mantener
estable el contrato. El Verificador revisa el idioma de la narrativa como parte
del alcance. Se usará el mismo idioma en todas las duplas del piloto.

El meta-prompt dirige un procedimiento de auditoría y genera hallazgos
estructurados. Ante un rechazo válido en el piloto completo, el Explicador
original recibe junto con esos hallazgos el borrador y la evidencia. Puede
corregirlo una vez y el mismo Verificador revisa esa versión.

## Zero-shot y CoT

No hay demostraciones resueltas en el prompt del Explicador. Una definición de
campos o una referencia JSON Pointer no es un ejemplo de explicación resuelta.
Qwen usa `enable_thinking=true` y se le pide razonar paso a paso antes de
redactar. El adaptador guarda la salida nativa y la respuesta final por
separado. Una ejecución truncada, sin respuesta final o sin razonamiento
nativo se registra como fallo de protocolo.

`checks_summary` es una síntesis verificable que recibe el Verifier; no sustituye
el registro del razonamiento nativo ni prueba que ese texto revele fielmente el
proceso interno. La narrativa que leerá el analista se obtiene de `narrative`.

## Modelos y entorno

La [configuración](../configs/experiments/profile_prompt_v2.json) fija una
revisión de pesos por modelo. Los tres cumplen ambos roles con cruces:

- **Qwen3-8B:** misma revisión de pesos que el piloto v1,
  BF16, thinking activado, temperatura 0.6, top-p 0.95 y top-k 20.
- **DeepSeek-R1-Distill-Qwen-7B:** basado en Qwen2.5, instrucciones enteramente
  en user, temperatura 0.6 y top-p 0.95.
- **GPT-OSS-20B:** cuantización nativa MXFP4, formato Harmony, esfuerzo de
  razonamiento medium, temperatura 1 y top-p 1.

Se usa vLLM 0.11.0 y una L4 con carga secuencial de los modelos. La prueba corta
comprueba la compatibilidad en GPU, incluido el backend MXFP4 de GPT-OSS. El
límite de 4,096 tokens por llamada incluye razonamiento y respuesta final.
Se comprueba entrada más salida contra el contexto de 16,384 tokens.

## Preparación de un perfil real, sin GPU ni red

Desde `pdf2_credit_risk`:

```bash
PYTHONPATH=src python -B -m credit_xai.generation.prepare_profile \
  --source artifacts/predictive/20261120T152513_489187Z/20261120T152513_489187Z.zip \
  --profile-file cliente_riesgo_medio_idx867_xai.json \
  --output data/evidence/profile_global_v2_idx867_review2
```

El destino debe ser nuevo. La preparación revisa hashes de entradas, vincula la
fila del perfil con su predicción test y utiliza el score del CSV, con más
precisión que el JSON redondeado. Comprueba clasificación por `score >= umbral`
y calcula comparaciones descriptivas con cuartiles de train; no estima un
percentil exacto. No reentrena el modelo ni recalcula SHAP.

El paquete contiene:

- `evidence.json`: evidencia que se guarda localmente. Incluye las
  referencias poblacionales que usa el banco sintético.
- `explainer_instructions.txt`: instrucciones renderizadas con el glosario y
  el número de factores seleccionados.
- `verifier_instructions.txt`: copia exacta de las instrucciones de auditoría.
- `explainer_*_messages.json`: mensajes completos de los tres modelos para
  revisión local.
- `model_plan.json` y `preparation.json`: plan, procedencia y hashes.

En las duplas, el mensaje del Verificador se construye con la evidencia y el
borrador inicial de la generación correspondiente. Para el banco sintético se
usa el mismo contrato con las redacciones de control o sus variantes.

El glosario usa los meses, importes y categorías que documenta la ficha de UCI.
Los estados de pago 0 y −2 se presentan como códigos registrados, ya que la
fuente no les asigna significado. Para el nivel educativo, los valores 5 y 6
se presentan como desconocidos según la convención del proyecto. Las etiquetas
exportadas se conservan. La puntuación se presenta como salida no calibrada y el
umbral como regla de clasificación del predictor.
[Ficha de datos de UCI](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients).

## Evaluación y comprobaciones

Los contratos v2 tienen seis dimensiones y una entrada distinta de v1. El
benchmark v2 contiene cinco controles y 25 mutaciones de una sola oración.
Incluye datos de perfil, relación con el umbral, ranking global, comparaciones
poblacionales y falsas atribuciones individuales. Las etiquetas se guardan
localmente y quedan fuera de las solicitudes de inferencia.

Se conservan los fallos anteriores como referencia de desarrollo. La selección
de modelo/prompt se hará en desarrollo y luego se fijará antes de la evaluación
reservada. No se afirmará que una mejora se debe solamente al tamaño del modelo
si cambian a la vez el prompt, el contrato o la evidencia.

```bash
python -B -m unittest discover -s tests -p 'test_profile*.py' -v
```

Las pruebas revisan integridad, pertenencia del perfil a la corrida, exclusión de
SHAP local/clase real, precisión del score, roles de mensajes, citas, referencias
y estados. No generan métricas científicas ni prueban calidad de los LLMs.

## Fuentes de configuración

- [Qwen3-8B: thinking y parámetros recomendados](https://huggingface.co/Qwen/Qwen3-8B).
- [DeepSeek-R1-Distill-Qwen-7B: recomendaciones de uso](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B).
- [GPT-OSS-20B: Harmony y MXFP4](https://huggingface.co/openai/gpt-oss-20b).
- [Receta oficial de vLLM para GPT-OSS](https://docs.vllm.ai/projects/recipes/en/latest/OpenAI/GPT-OSS.html).
