# Organización de la metodología explicativa

## Estado actual

La revisión más reciente añade [prompts de perfil v2](prompts_perfil_v2.md): datos
registrados del usuario y contexto SHAP global, sin atribuciones locales ni
explicación de las contribuciones a su score individual. El banco sintético y
la ejecución cruzada se describen en el
[lanzador de Modal](../deployments/modal/README.md#piloto-cruzado-del-perfil-867-v2).
Los párrafos y comandos siguientes describen el piloto global v1.

El alcance del piloto v1 es generar y evaluar narrativas de importancia SHAP global.
Los perfiles individuales y las atribuciones locales quedan como antecedentes
históricos y no forman parte de la entrada de esta metodología. El modelo se
conserva y solo se consumen sus outputs.

Se implementaron la preparación global, un prompt inicial, el registro reanudable
de generaciones y un piloto remoto con Qwen3-8B. Hay un Verificador LLM,
reglas parciales, ocho tipos de error sintético y métricas de detección en un
benchmark de desarrollo. El [protocolo](validacion_narrativas.md) especifica
etiquetas, abstenciones y límites. La evaluación reservada y las correcciones
siguen pendientes.
Los cinco scripts de la raíz conservan exactamente su contenido.

El repositorio LaTeX, sus figuras y las evidencias de `../resultados/` permanecen
en su ubicación. El repositorio descargado de Mermigkis también permanece aparte
como material de consulta; no es una dependencia de ejecución.

## Responsabilidades

| Ruta | Responsabilidad futura |
|---|---|
| `configs/models/` | Identificador y revisión de pesos, precisión/cuantización, motor y parámetros de inferencia |
| `configs/experiments/` | Casos, semillas, duplas explícitas, versiones de prompts, límites y protocolo de evaluación |
| `prompts/explainer/` | Generación inicial de la narrativa |
| `prompts/verifier/` | Detección de errores frente a la evidencia |
| `prompts/refinement/` | Revisión con borrador previo y lista de errores |
| `src/credit_xai/evidence/` | Destino reservado para utilidades compartidas de evidencia global |
| `src/credit_xai/attributions/` | Lectura futura de outputs y diagnósticos; sin reentrenamiento ni recálculo |
| `src/credit_xai/generation/` | Adaptadores de inferencia y generación de narrativas |
| `src/credit_xai/verification/` | Verificación programática y por LLM, con validación de respuestas |
| `src/credit_xai/mutations/` | Errores sintéticos, controles correctos y etiquetas conocidas |
| `src/credit_xai/refinement/` | Iteraciones de corrección y actualización del borrador |
| `src/credit_xai/evaluation/` | Métricas, comparación inicial/final e incertidumbre |
| `deployments/modal/` | Ejecución remota por lotes y recursos de inferencia |
| `tests/` | Comprobaciones locales sin inferencia remota ni gasto de GPU |

Las duplas se definirán en el protocolo experimental, no mediante nombres de
carpetas que implícitamente seleccionen un modelo. El primer Explicador es
Qwen3-8B, con una revisión fija y tres semillas en `configs/`. La documentación
del piloto está en `deployments/modal/README.md`.

## Datos y referencias

- `artifacts/predictive/<run_id>/`: paquetes predictivos originales y registros
  de procedencia. El ZIP de referencia se conserva cerrado; al extraerlo se
  utilizará un destino explícito, sin mezclarlo con una ejecución exploratoria.
- `data/evidence/`: paquetes reutilizables de importancia global derivados de
  una corrida predictiva identificada. No se generan nuevas predicciones ni
  nuevas estimaciones SHAP por cada dupla. Las repeticiones generan narrativas
  diferentes sobre el mismo ranking; no representan muestras independientes
  de clientes ni justifican generalización a otros modelos o datasets.
- `data/benchmarks/development/`: casos para construir y depurar el procedimiento.
  `global_verifier_v1/` contiene 20 casos de dos plantillas, con etiquetas y
  modificaciones conocidas separadas de las entradas del LLM.
- `data/benchmarks/evaluation/`: casos y etiquetas reservados para la evaluación.
  No se utilizarán para ajustar prompts. Esta carpeta sigue reservada y vacía;
  no contiene una evaluación final.
- `legacy/exploratory/`: pesos, datos, contexto, perfiles, logs y dictámenes
  históricos. Se preservan como referencia; trabajar sobre una copia si se
  ejecutan los scripts anteriores.

Las etiquetas de errores sintéticos se mantendrán fuera de las entradas de los
agentes. No se suministran etiquetas reales de clientes ni decisiones locales.
La media absoluta SHAP permite evaluar magnitudes, ranking y cobertura; no
permite deducir que valores altos o bajos aumenten o reduzcan el riesgo.

## Una ejecución explicativa

`experiments/templates/run/` es únicamente una plantilla de directorios. Cada
ejecución futura tendrá un identificador propio en `experiments/runs/<run_id>/`:

```text
<run_id>/
├── 00_manifest/       # Configuración efectiva, versiones, hashes y estado
├── 01_inputs/         # Ranking global, procedencia y benchmark
├── 02_narratives/     # Borradores por evidencia global, modelo y repetición
├── 03_verifications/  # Veredictos iniciales por borrador y Verificador
├── 04_refinements/    # Cada rama de corrección, con su historial completo
├── 05_evaluation/     # Resultados frente a etiquetas y controles externos
└── 06_reports/        # Tablas, figuras, ejemplos y resumen de consumo
```

Cada artefacto deberá identificar evidencia global, modelo efectivo, repetición y origen.
Las correcciones pertenecerán a una dupla explícita y conservarán su relación
con el borrador inicial. Los errores sintéticos y las narrativas naturales se
evaluarán por separado. Una aceptación del Verificador no es una etiqueta de
corrección para la evaluación.

Esta organización permite generar los borradores con un modelo y guardar el
estado. El ejecutor del piloto omite respuestas ya guardadas al reanudar y
rechaza cambios de datos o configuración. La comparación con otro modelo y
las ramas de corrección todavía deben implementarse.

## Productos

Las métricas detalladas pertenecen a cada ejecución, en `05_evaluation/`.
Las tablas de detección, corrección e inicial/final se producirán en
`06_reports/`. `reports/tables/`, `reports/figures/` y `reports/examples/`
contendrán únicamente productos seleccionados para comparar ejecuciones o
exportar a LaTeX, siempre con referencia al identificador de origen.

Los archivos completos de ejecución quedan fuera de Git; deberán exportarse y
respaldarse. Git conserva el código, la configuración, la documentación, las
plantillas y los productos seleccionados. No se subirán credenciales ni pesos
de LLMs al repositorio.

## Compatibilidad y movimientos

El notebook conserva sus instrucciones de Colab y ahora se encuentra en
`notebooks/tesis.ipynb`. Los scripts de la raíz y las pruebas existentes no se
han movido. `model.py` continúa escribiendo las corridas predictivas en el
destino indicado por `--output-dir`; aún no utiliza la plantilla explicativa.

Los comandos sobre artefactos históricos deben seleccionar
`--run-dir legacy/exploratory` o una copia de esa carpeta. El archivo
`docs/reorganizacion_20261123.json` enumera las rutas anteriores y nuevas, los
tamaños y hashes SHA-256 de todos los archivos movidos.
