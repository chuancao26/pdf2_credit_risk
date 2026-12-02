# Riesgo crediticio y evaluación de narrativas XAI

**Piloto cruzado v2.** Usa el perfil 867 con contexto SHAP global y compara
Qwen3-8B, GPT-OSS-20B y DeepSeek-R1-Distill-Qwen-7B en ambos roles. Están
disponibles los [prompts y criterios](docs/prompts_perfil_v2.md) y el
[lanzador de Modal](deployments/modal/README.md#piloto-cruzado-del-perfil-867-v2).
La prueba técnica en GPU confirmó la carga de los tres modelos y reveló fallos
en los contratos de salida. Las secciones siguientes describen el piloto global
v1.

El proyecto se organiza para evaluar duplas Explicador–Verificador, errores
sintéticos y correcciones de narrativas basadas en la importancia SHAP global.
Se conserva el modelo predictivo y se utilizan sus outputs existentes. La
preparación global y el ejecutor del Explicador están disponibles. El piloto de
Modal genera tres narrativas. Está implementado un primer Verificador, un
baseline de reglas y un benchmark de desarrollo con errores controlados.

## Estructura de trabajo

```text
pdf2_credit_risk/
├── configs/                 # Modelos y protocolos experimentales
├── prompts/                 # Explicador, Verificador y corrección
├── src/credit_xai/          # Preparación y registro de generaciones; módulos futuros
├── deployments/modal/      # Piloto efímero Qwen3-8B
├── data/
│   ├── evidence/            # Evidencia global vinculada al modelo predictivo
│   └── benchmarks/
│       ├── development/     # Casos para desarrollar prompts y controles
│       └── evaluation/      # Casos reservados para evaluación final
├── experiments/
│   ├── templates/run/       # Estructura de una ejecución explicativa
│   └── runs/                # Ejecuciones nuevas, excluidas de Git
├── reports/                 # Tablas, figuras y ejemplos seleccionados
├── artifacts/predictive/    # Paquetes predictivos de referencia
├── legacy/exploratory/      # Artefactos y narrativas exploratorias anteriores
├── notebooks/              # Notebook de Colab existente
├── docs/                   # Organización y registro de movimientos
├── tests/                  # Pruebas existentes y futuras
├── model.py                # Pipeline predictivo actual
├── baseline.py             # Comparación predictiva actual
├── orquestador_xai.py       # Orquestador DeepSeek actual
└── evidence.py             # Registro y empaquetado actual
```

Lee [docs/estructura.md](docs/estructura.md) para conocer el recorrido de los
datos, la plantilla de ejecución y los límites de esta reorganización.

## Preparar una narrativa global sin ejecutar un LLM

Desde la raíz del repositorio:

```bash
PYTHONPATH=src python -m credit_xai.generation.prepare_global \
  --source artifacts/predictive/20261120T152513_489187Z/20261120T152513_489187Z.zip \
  --output data/evidence/global_reference_v1 \
  --top-k 5
```

El comando lee los outputs directamente del ZIP (o de una carpeta extraída),
comprueba sus hashes si hay manifiesto y utiliza el CSV global con precisión
completa cuando está disponible. No carga los pesos ni recalcula SHAP.
El directorio de salida debe ser nuevo para evitar sobrescribir otra preparación.

Produce `global_evidence.json`, `explainer_prompt.txt` y `preparation.json`.
Todavía no genera texto mediante un LLM ni consume Modal/API. La plantilla está
en [prompts/explainer/global_v1.txt](prompts/explainer/global_v1.txt).
La entrada contiene el ranking completo y selecciona cinco factores para el
texto por defecto, incluyendo empates en el límite. Se excluyen perfiles,
umbrales locales, etiquetas de clientes y promedios SHAP con signo.

La narrativa se limitará a importancia global: no interpretará efectos de
valores altos/bajos ni causalidad. Las repeticiones sobre un mismo ranking
permitirán estudiar variabilidad de generación, no equivaldrán a nuevos clientes.

Pruebas sin dependencias científicas ni inferencia:

```bash
python -B -m unittest discover -s tests -p test_global_narrative.py -v
```

## Generar narrativas con Qwen3-8B en Modal

El piloto usa la evidencia global anterior y conserva por separado cada
repetición, la configuración, el uso de tokens y los tiempos. Se ejecuta una
sola L4 y no se publica un servicio permanente. Lee
[deployments/modal/README.md](deployments/modal/README.md) para instalar el SDK,
comprobar la preparación sin gasto y ejecutar o reanudar las tres generaciones.

Las narrativas generadas no se consideran verificadas. El modelo predictivo,
sus pesos y las atribuciones SHAP no cambian al ejecutar este piloto.

## Verificar narrativas y medir detección de errores

El [protocolo de desarrollo](docs/validacion_narrativas.md) define cuatro
dimensiones: cifras, ranking, cobertura y sustento. Incluye 20 casos con etiquetas
conocidas, separadas de las entradas del Verifier, y comprobaciones independientes
mediante reglas parciales. Qwen3-8B realiza una revisión posterior en Modal.
Se guardan respuestas originales, errores de formato, abstenciones y métricas de
detección. Las tres narrativas naturales se revisan aparte, sin atribuirles una
etiqueta de verdad a partir de la aceptación del propio Verifier.

Las tablas de este piloto pertenecen a desarrollo; la evaluación reservada y
las iteraciones de corrección todavía no se han implementado.

Los scripts se mantienen en la raíz para conservar las rutas utilizadas por el
notebook y por `evidence.py`. La extracción a módulos de `src/credit_xai/` se hará
en la siguiente etapa. El notebook está en [notebooks/tesis.ipynb](notebooks/tesis.ipynb).

## Pipeline predictivo y explicativo existente

`model.py` es el único pipeline de preparación, entrenamiento, evaluación y SHAP.
`baseline.py` compara los modelos clásicos sobre sus artefactos; `orquestador_xai.py`
genera explicaciones con DeepSeek. `evidence.py` registra y empaqueta las ejecuciones.

Los pesos y resultados exploratorios antes ubicados en la raíz están ahora en
`legacy/exploratory/`. El ZIP predictivo y su registro de noviembre están en
`artifacts/predictive/20261120T152513_489187Z/`. Su contenido no se ha alterado.
El ZIP debe extraerse a una carpeta propia antes de utilizar `--run-dir`.

Para trabajar con los artefactos históricos, prepara una copia de
`legacy/exploratory/` y selecciónala explícitamente desde la raíz del repositorio:

```bash
python baseline.py --run-dir /ruta/a/la/copia_de_trabajo
python orquestador_xai.py --run-dir /ruta/a/la/copia_de_trabajo
```

Estos comandos ejecutan modelos o llamadas a DeepSeek y escriben resultados en
la copia seleccionada. Se muestran como referencia de compatibilidad, no como pasos de
validación de la nueva metodología. Los resultados explicativos nuevos se
guardan en `experiments/runs/`.

## Colab

Activa una GPU en **Entorno de ejecución → Cambiar tipo de entorno de ejecución**.
Después de clonar el repositorio, sitúate en la carpeta que contiene `model.py`:

```python
%cd /content/pdf2_credit_risk
%pip install -r requirements.txt
```

Adapta esa ruta al nombre de tu clon. Estos cambios deben estar publicados en la
rama `consolidar-modelo-evidencias-colab` antes de poder obtenerlos mediante un clon remoto.

### Entrenamiento desde cero y ejecución completa

```python
!python -u model.py --output-dir /content/credit_risk_runs
```

No carga automáticamente los pesos históricos incluidos en el repositorio.
Cada ejecución crea una carpeta UTC distinta y un ZIP hermano:

```text
/content/credit_risk_runs/
    20261120T...Z/
    20261120T...Z.zip
```

Para conservar resultados progresivamente incluso si Colab pierde la sesión,
monta Drive y elige una carpeta allí como salida:

```python
from google.colab import drive
drive.mount('/content/drive')
!python -u model.py --output-dir /content/drive/MyDrive/tesis_credit_risk/runs
```

El log y los artefactos se escriben durante la ejecución. El ZIP se construye al
terminar, también ante errores de Python. Si el proceso se mata o la sesión se
desconecta abruptamente, puede no ejecutarse el empaquetado; los archivos ya
escritos en Drive permanecen disponibles. Se registra el estado completado,
fallido o incompleto.

### Descargar el ZIP

En una celda posterior, elige explícitamente el ZIP de la ejecución deseada:

```python
from pathlib import Path
from google.colab import files

carpeta = Path('/content/credit_risk_runs')  # o la ruta elegida en Drive
for paquete in sorted(carpeta.glob('*.zip')):
    print(paquete)
files.download('/content/credit_risk_runs/ID_DE_EJECUCION.zip')
```

También puedes descargarlo desde el explorador de archivos de Colab.

### Evaluar pesos existentes o recuperar una ejecución antes de SHAP

```python
!python -u model.py --checkpoint /content/credit_risk_runs/ID_ANTERIOR/ft_transformer_best.pt --output-dir /content/credit_risk_runs
```

El checkpoint debe tener a su lado su `data_artefacts.pkl` original. Se comprueba
que las matrices y etiquetas regeneradas de train/validación/test coincidan
exactamente antes de usar esos pesos. Usa la misma semilla y versiones del
entorno original; el historial anterior no se inventa ni se reconstruye.

Para una evaluación sin el coste de SHAP:

```python
!python -u model.py --checkpoint /content/credit_risk_runs/ID_ANTERIOR/ft_transformer_best.pt --skip-shap --output-dir /content/credit_risk_runs
```

Opciones: `--seed 42`, `--epochs 50`, `--batch-size 256`, `--shap-nsamples 150`.
Con `--skip-shap` no se producen contexto ni perfiles para el orquestador.

## Evidencias guardadas

| Archivos | Uso |
|---|---|
| `ejecucion.json`, `ejecucion.log` | Estado, configuración, semilla, hardware, tiempos, commit y cambios locales |
| Copias de scripts, `requirements.txt`, `entorno_instalado.txt` | Código y versiones exactas de paquetes de esa ejecución |
| `manifest.json` | Tamaños y hashes SHA-256 para comprobar integridad |
| `datos_originales.csv`, `datos_limpios.csv` | Datos descargados y muestra utilizada |
| `limpieza.json`, `auditoria_duplicados.csv` | Cambios, nulos, duplicados y número de grupos con etiquetas contradictorias |
| `particiones.csv`, `particiones_resumen.json` | Identificación de cada fila, ID UCI cuando existe, posición y clase en cada split |
| `data_artefacts.pkl`, `arquitectura.json` | Matrices, escalador, encoders, características, cardinalidades y parámetros reales de arquitectura |
| `ft_transformer_best.pt` | Pesos del modelo evaluado |
| `historial_entrenamiento.csv`, `curvas_entrenamiento.png` | Pérdidas, AUC de validación, learning rate y duración por época; solo cuando se entrena |
| `busqueda_umbral.csv`, `umbral.json` | Barrido F1 sobre validación y umbral elegido |
| `predicciones_validation.csv`, `predicciones_test.csv` | Puntuación sin redondear, etiqueta, decisión e identificadores por observación |
| `metricas.json`, `resultados_modelo.csv`, `tabla_modelo.tex` | AUC, F1, precision, recall, accuracy, average precision, Brier y TN/FP/FN/TP |
| `reporte_clasificacion_*.json` | Métricas por clase |
| `curva_*.png`, `matriz_confusion.png` | ROC, precision-recall, calibración y matriz de confusión |
| `shap_background.npz` | Filas de referencia, posiciones, centros y pesos de K-means |
| `shap_completo.npz`, `shap_diagnostico.json` | Atribuciones completas sin redondear, entradas, valor base, predicciones, residuos de aditividad y tiempo |
| `importancia_global.csv`, `importancia_global.png`, `shap_global.json` | Ranking global y resumen para el LLM |
| `contexto_explicacion.json`, `diccionario_categorias.json` | Semántica y estadísticas de entrenamiento suministradas al LLM |
| `perfiles_seleccionados.json`, `cliente_riesgo_*_xai.json` | Selección reproducible y cinco perfiles para auditoría retrospectiva |

Las puntuaciones sigmoides no se presentan como probabilidades calibradas. El
umbral maximiza F1, no una función económica. SHAP es aproximado y no causal;
su valor base corresponde al fondo resumido, no a la tasa real de default.
Los nombres mínimo/bajo/medio/alto/máximo corresponden a posiciones del ranking
de puntuaciones, no a categorías bancarias validadas.

Para mantener el protocolo comparable, se conserva la deduplicación por X y el
LabelEncoder ajustado antes de dividir. Ambos quedan registrados explícitamente;
corregir esas decisiones requiere un experimento metodológico diferenciado.
El código `-2` de PAY se marca como semántica no verificada y no se interpreta
como pago puntual. Las demás definiciones históricas también deben contrastarse
con la documentación del dataset antes de afirmar su validación semántica.

## Baselines y agentes sobre una ejecución

Desde la carpeta del código:

```python
!python baseline.py --run-dir /content/credit_risk_runs/ID_DE_EJECUCION
!python orquestador_xai.py --run-dir /content/credit_risk_runs/ID_DE_EJECUCION
```

El orquestador requiere `DEEP_SEEK_KEY` en el entorno o en `.env`. Lee los cinco
archivos de `perfiles_seleccionados.json`, sin asumir que sus índices son los de
la ejecución histórica. Se mantiene el modo anterior sin `--run-dir` para esos
resultados históricos.

Tras añadir resultados de baselines o agentes, actualiza el ZIP y los hashes:

```python
!python evidence.py --pack /content/credit_risk_runs/ID_DE_EJECUCION
```

## Verificación del pipeline

```bash
python -m unittest discover -s tests -v
```

La prueba usa datos sintéticos y un FT-Transformer pequeño, sin red ni llamadas
a DeepSeek. Verifica exportación, cálculo de métricas, aditividad, ZIP/hashes,
recarga de pesos y rechazo de particiones incompatibles. No genera resultados
científicos para la tesis.
