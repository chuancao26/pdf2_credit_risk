# Verificación de narrativas globales: protocolo de desarrollo v1

Se evalúa fidelidad a una evidencia SHAP global fija. No se mide utilidad para
expertos, comprensión de lectores, calidad del modelo predictivo ni calidad de
SHAP. El modelo crediticio y sus outputs originales permanecen intactos.

## Dimensiones y decisiones

| Dimensión | Criterio |
| --- | --- |
| `numeric_accuracy` | Cifras SHAP y tamaño de muestra coinciden; se admite redondeo a cuatro decimales. |
| `ranking_fidelity` | Las afirmaciones de posición y orden respetan ranking y empates. El orden de mención no basta para atribuir una afirmación de ranking. |
| `coverage` | Aparecen factores requeridos, magnitudes, posición relativa y tamaño de muestra. Una cifra equivocada se clasifica como error numérico, no como omisión. |
| `grounding` | Afirmaciones adicionales sustentadas por la evidencia o las definiciones permitidas; sin dirección, causalidad ni semántica temporal no suministradas. |

Cada dimensión admite `pass`, `fail` o `not_assessable`. La decisión global es
`fail` si existe algún fallo; `pass` solo si las cuatro pasan; en los demás casos,
`undetermined`. No se impone longitud ni estilo al texto para este experimento.
No se interpreta una negación de causalidad como afirmación causal.

El LLM devuelve JSON con citas literales y motivos. El código rechaza markdown,
JSON con claves duplicadas, dimensiones ausentes, citas inexistentes y hallazgos
incompatibles con el estado. Para omisiones se permite una cita vacía. No se
repara el JSON automáticamente. Salidas truncadas o inválidas se conservan y
cuentan como casos no resueltos. Validar el formato no demuestra que el dictamen
sea verdadero.

## Dos verificadores separados

1. **Reglas parciales:** presencia de identificadores y extracción de formatos
   explícitos de magnitudes, posiciones y muestra. Comprueban todas las cifras
   reconocidas, incluso menciones repetidas contradictorias. Para una cifra con
   `d` decimales se usa tolerancia de media unidad del último decimal; menos de
   cuatro decimales no se certifican. Las reglas se abstienen ante formatos que
   no reconocen y siempre se abstienen en sustento semántico. No certifican toda
   la prosa por no encontrar coincidencias.
2. **Qwen3-8B Verifier:** examina las cuatro dimensiones con
   `prompts/verifier/global_v1.txt`. Usa los mismos pesos fijados del primer
   Explicador, en un trabajo remoto posterior, sin alojar dos modelos a la vez.
   Es una primera dupla del mismo modelo; todavía no contrasta familias de LLM.

Los resultados se presentan separados. Las reglas no corrigen en silencio los
dictámenes del LLM ni las narrativas. La temperatura del Verifier es cero y la
semilla 42; esto no garantiza identidad bit a bit entre entornos CUDA distintos.

## Casos y etiquetas

`data/benchmarks/development/global_verifier_v1/` contiene 20 casos construidos
desde dos plantillas y una misma evidencia. Hay cuatro controles sin error,
incluidos dos con negaciones explícitas, y dos ejemplos por cada mutación:

- magnitud SHAP incorrecta;
- tamaño de muestra incorrecto;
- posición incorrecta;
- omisión de un factor requerido;
- afirmación direccional sin sustento;
- afirmación causal sin sustento;
- correspondencia temporal no suministrada;
- variable inventada.

Cada mutación altera un único fragmento o añade una afirmación. Las etiquetas
proceden de esta intervención controlada y de la dimensión principal fijada en
el contrato. Se conservan el fragmento anterior y posterior. Los controles se
construyen con hechos presentes en la evidencia; no son narrativas aceptadas
por un LLM convertidas automáticamente en verdad.

`cases.json` y `labels.json` están separados. El Verifier recibe únicamente
evidencia, narrativa e instrucciones. No recibe etiquetas, tipo de mutación,
plantilla de origen ni nombres de archivos que revelen el error. Los IDs son
opacos y los casos se mezclan de forma determinista. Los hashes del benchmark
quedan registrados antes de inferencia.

Las tres narrativas naturales del piloto anterior se verifican aparte. No
tienen etiqueta independiente y no entran en los denominadores de las métricas
de detección. Sus dictámenes son observaciones del Verifier, no medidas de su
propia exactitud ni etiquetas para evaluar futuras correcciones.

## Métricas y denominadores

La clase positiva es **narrativa con error**:

- TP: error conocido y decisión `fail`.
- FN: error conocido y decisión `pass`.
- FP: control sin error y decisión `fail`.
- TN: control sin error y decisión `pass`.
- Abstenciones positivas/negativas: `undetermined` o salida inválida, separadas
  según la etiqueta. No se mezclan con TN ni se eliminan del conjunto.

La precisión sobre decisiones es `TP/(TP+FP)`. El recall conservador usa todos
los errores: `TP/(TP+FN+abstenciones positivas)`. La exactitud estricta es
`(TP+TN)/N`, con todos los casos. La cobertura de decisión mide la proporción
de decisiones no abstencionistas; es distinta de la dimensión de cobertura de
contenido. El F1 conservador usa
`2TP/(2TP+FP+FN+abstenciones positivas)`. Denominadores cero producen `null`, no
un cero inventado. También se guardan métricas por dimensión y tipo de mutación.
La coincidencia exacta exige acertar las cuatro etiquetas dimensionales: rechazar
un texto por un error que no contiene puede contar como acierto binario y fallar
esta medida. Un buen recall global no demuestra que el diagnóstico sea correcto.

Los resultados de reglas y LLM tienen distinto alcance. La cobertura de decisión
es indispensable para interpretar una alta precisión de las reglas parciales.

Este conjunto es **de desarrollo**: solo dos plantillas, una evidencia y casos
dependientes. No se calculan intervalos suponiendo independencia ni se presenta
la tabla como validación final. La siguiente evaluación deberá reservar otras
redacciones y operadores de error antes de ajustar prompts, y separar los
resultados sintéticos de la calidad de narrativas naturales. Repetir semillas
no crea nuevas muestras de clientes.

## Ejecución reproducible

Desde `pdf2_credit_risk`, con la evidencia global ya preparada:

```bash
PYTHONPATH=src python -B -m credit_xai.mutations.global_benchmark \
  --prepared-dir data/evidence/global_reference_v1 \
  --output-dir data/benchmarks/development/global_verifier_v1
```

El destino debe ser nuevo. Para comprobar entradas y guardar el baseline sin
red, SDK ni GPU:

```bash
PYTHONPATH=src python -B -m credit_xai.verification.experiment \
  --benchmark-dir data/benchmarks/development/global_verifier_v1 \
  --output-dir experiments/runs/global_qwen3_8b_verifier_dev_v1 \
  --natural-run experiments/runs/global_qwen3_8b_pilot_v1
```

Para ejecutar el LLM, con el SDK autenticado indicado en
[la documentación de Modal](../deployments/modal/README.md), reanudar esa carpeta:

```bash
/tmp/credit-xai-modal/bin/modal run deployments/modal/verifier.py --resume
```

Sin la preparación local previa se omite `--resume`. El piloto limita a 23
solicitudes, 768 tokens por respuesta, una L4 y un contenedor; el timeout de
función es de 900 segundos. Reutiliza el volumen de pesos existente. No publica
un endpoint. Un fallo de arranque puede ser reintentado por Modal; comprobar la
aplicación y detenerla si se repite antes de relanzar otra. Al interrumpirse, se
reanuda con las mismas entradas y se omiten respuestas locales conservadas.

Los resultados inválidos no se repiten en una reanudación. Cambiar el prompt
requiere otra ejecución para conservar errores y falsas alarmas del intento
original. Las entradas, las etiquetas, el código y los resultados tienen hashes
de integridad. Las respuestas originales están en `03_verifications/`, las
métricas en `05_evaluation/` y el resumen en `06_reports/`.

Después de completar todas las respuestas:

```bash
PYTHONPATH=src python -B -m credit_xai.evaluation.tables \
  --run-dir experiments/runs/global_qwen3_8b_verifier_dev_v1
```

Produce tablas Markdown y LaTeX. Las corridas completas quedan fuera de Git;
los productos seleccionados y el benchmark de desarrollo se conservan en el
repositorio. Las métricas no incluyen coste económico: se consulta en Modal.

Pruebas locales específicas:

```bash
python -B -m unittest discover -s tests -p test_verification.py -v
```

## Resultado observado del primer piloto

`global_qwen3_8b_verifier_dev_v1` completó 23 respuestas en Modal el 23 de
noviembre de 2026. La aplicación quedó detenida y sin contenedores activos.
Las [tablas seleccionadas](../reports/tables/global_qwen3_8b_verifier_dev_v1/detection_table.md)
incluyen también un fragmento LaTeX y JSON sin redondear.

En los 20 casos controlados, el LLM rechazó 7 de los 16 textos con errores,
aceptó 7 y dejó 2 sin resolver por incumplimiento de formato/contrato. Los cuatro
controles correctos fueron aceptados. El recall conservador fue 43.75 %, la
exactitud estricta 55 % y la coincidencia exacta de las cuatro dimensiones 35 %.
La precisión binaria de 100 % se apoya únicamente en siete rechazos y cuatro
controles; no demuestra que el Verificador sea fiable.

Las reglas parciales rechazaron los ocho casos de cifras, muestra, posición u
omisión y se abstuvieron en los otros doce casos. Su cobertura de decisión es
40 %; no equivalen a un verificador semántico completo.

Los [ejemplos diagnósticos originales](../reports/examples/global_qwen3_8b_verifier_dev_v1/context.json)
conservan fallos concretos: una posición equivocada rechazada por una supuesta
omisión inexistente, una afirmación direccional aceptada, una respuesta con texto
adicional después del JSON y otra con cinco hallazgos donde el contrato permite
como máximo tres. No se repararon ni se descartaron del denominador.

Las tres narrativas naturales recibieron `pass`, incluida la primera, que añade
correspondencias temporales no suministradas. La aceptación del LLM no resuelve
esa observación ni constituye validación independiente. Este resultado justifica
revisar el prompt y el reparto de tareas antes de ampliar las corridas: mantener
controles numéricos programáticos y exigir un diagnóstico semántico más fiable.
Todavía no se implementaron ni evaluaron correcciones automáticas.
