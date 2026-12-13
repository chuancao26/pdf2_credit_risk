# Explicación y verificación con contexto SHAP global

## Evidencia compartida

La preparación lee los artefactos predictivos, comprueba sus hashes y vincula
la fila de prueba con el perfil exportado. Usa la puntuación y el umbral
originales del CSV y comprueba que la clase concuerde con la regla de decisión.
Las magnitudes SHAP provienen del archivo de mayor precisión disponible y el
ranking incluye el tamaño de la muestra y los empates. El glosario define
las variables, unidades y códigos de la base. Las etiquetas exportadas se
conservan y los códigos sin definición se presentan como valores registrados.

El ranking describe la magnitud media absoluta de los aportes SHAP en la
muestra de prueba. El perfil aporta el valor registrado de cada variable.
La narrativa distingue estos hechos de los efectos individuales y causales.

## Contrato de los agentes

1. El [Explicador](../prompts/explainer/profile_v2.txt) recibe las
   instrucciones y la evidencia inyectada en `XAI Content`. Aplica
   *zero-shot CoT* y escribe su razonamiento entre `<think>` y `</think>`,
   seguido de la narrativa en español. Explica la clasificación y los
   factores globales seleccionados usando los valores del cliente.
2. `parse_explainer_output` separa el texto en `cot` y `narrative`.
   Una narrativa con CoT vacío llega al Verificador como un caso verificable.
   Si falta la narrativa o hay una etiqueta de apertura sin cierre, la salida
   se considera incompleta.
3. El [Verificador](../prompts/verifier/profile_v2.txt) recibe la misma
   evidencia y los textos inyectados en `CoT` y `Explanation`. Comprueba
   ambos contra la evidencia y emite un objeto JSON con `confidence`,
   `verdict`, `justification` y `error type`. La ausencia de CoT corresponde
   a un rechazo por `MissingCoT`. El veredicto de aceptación usa `None`.
4. `parse_profile_verdict` valida el formato y la coherencia entre el veredicto
   y el tipo de error. La justificación documenta por qué el Verificador
   llegó a su decisión.

El procedimiento se inspira en el [artículo de Mermigkis et al.](https://arxiv.org/html/2604.12543v1#S2)
y adapta la verificación al ranking global y a la predicción del modelo de
riesgo crediticio.

## Preparación local de los mensajes

Desde `pdf2_credit_risk`:

```bash
PYTHONPATH=src python -B -m credit_xai.generation.prepare_profile \
  --source artifacts/predictive/20261120T152513_489187Z/20261120T152513_489187Z.zip \
  --profile-file cliente_riesgo_medio_idx867_xai.json \
  --output data/evidence/profile_867_prompt_review
```

La preparación escribe la evidencia, las plantillas, los mensajes renderizados
del Explicador y un manifiesto de hashes en un destino nuevo. El mensaje
del Verificador se ensambla con `build_messages` cuando están disponibles
la narrativa y el CoT.

## Comprobación local con DeepSeek API

Desde `pdf2_credit_risk`, en Bash, introduce la clave creada en la
[plataforma de DeepSeek](https://platform.deepseek.com/api_keys) cuando la terminal
la pida. La clave queda en la variable de entorno de esa sesión.

```bash
read -rsp 'Clave de DeepSeek: ' DEEPSEEK_API_KEY
printf '\n'
export DEEPSEEK_API_KEY
PYTHONPATH=src python3 -B -m credit_xai.generation.deepseek_profile run \
  --output-dir experiments/runs/deepseek_profile_867_local
```

El proceso local carga el perfil 867 y llama a `deepseek-flash` en ambos roles,
con razonamiento activado. La evidencia y el texto se envían a la API de
DeepSeek. Hace diez ciclos y hasta veinte solicitudes. Una explicación sin
narrativa queda registrada como inválida y se omite su verificación. Si hay
narrativa con CoT vacío, se envía al Verificador. Para continuar una corrida
interrumpida, repite el comando con `--resume` y la misma configuración.
Las respuestas recibidas se guardan una a una. La salida del Explicador guarda
las etiquetas `<think>` alrededor del razonamiento devuelto por la API.
[API de DeepSeek](https://api-docs.deepseek.com/api/create-chat-completion/) ·
[Modo de razonamiento](https://api-docs.deepseek.com/guides/thinking_mode/)

`metrics.json` resume validez de respuestas, cobertura de decisión,
aceptaciones, rechazos, tiempos y tokens. Para medir detección, revisa
`review.json`, que contiene la evidencia, el CoT y las narrativas sin sus
veredictos. Sustituye cada `null` de `expected_error_type` por `"None"` si
el caso es correcto o por el tipo de error principal si detectas uno.
Después ejecuta:

```bash
PYTHONPATH=src python3 -B -m credit_xai.generation.deepseek_profile score \
  --output-dir experiments/runs/deepseek_profile_867_local
```

`detection_metrics.json` contiene la matriz de confusión, precisión, recall,
F1 conservador, falsos positivos, cobertura y aciertos por tipo. Las salidas
inválidas del Verificador se registran como abstenciones. Las explicaciones sin
narrativa figuran como ciclos sin caso auditable. La evaluación usa
repeticiones de un perfil y un modelo en ambos roles.

## Prueba local con entradas sintéticas

El [archivo de variantes del perfil 867](../configs/experiments/profile_867_synthetic_inputs.json)
documenta diez alteraciones con sus valores originales y modificados. Cada
variante parte del perfil original. Los intercambios modifican una pareja de
posiciones y las omisiones retiran un valor de un factor exigido.

Con la clave de DeepSeek cargada, ejecuta:

```bash
PYTHONPATH=src python3 -B -m credit_xai.generation.deepseek_profile run \
  --runs 20 --synthetic-inputs configs/experiments/profile_867_synthetic_inputs.json \
  --output-dir experiments/runs/deepseek_profile_867_synthetic_20
```

El orden mezcla diez entradas originales y diez alteradas de forma reproducible.
El Explicador recibe la entrada de cada caso. El Verificador siempre recibe la
evidencia original, el CoT y la narrativa. La categoría que busca inducir cada
mutación se guarda en `inputs.json` para el análisis local. El archivo
`review.json` conserva la revisión ciega a la condición y al veredicto.

Al etiquetar, evalúa el CoT y la narrativa realmente generados contra la
evidencia original. Una entrada alterada puede terminar con el error buscado,
con un error diferente o con una explicación correcta. Aplica `score` a la
nueva carpeta cuando hayas completado las etiquetas de referencia. El reporte
distingue los resultados observados de la categoría buscada por cada mutación.
`MissingCoT` se evalúa con un CoT ausente en la salida del Explicador.
