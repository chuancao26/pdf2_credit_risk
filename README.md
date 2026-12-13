# Riesgo crediticio y evaluación de narrativas XAI

El FT-Transformer estima el riesgo de incumplimiento. El flujo explicativo usa
la predicción, los valores del perfil y la importancia SHAP global para generar
una narrativa en español. En el [experimento cruzado del perfil 867](deployments/modal/profile_867.md),
cada modelo actuó como Explicador y como Verificador de las explicaciones de
los otros dos.

## Flujos de trabajo

- [Experimento cruzado en Modal](deployments/modal/profile_867.md) para preparar
  el plan, verificar la corrida y reconstruir los resultados.
- [Preparación del perfil y comprobación con DeepSeek por API](docs/prompts_perfil_v2.md)
  para consultar el contrato de los agentes o ejecutar el flujo local.
- [Organización del proyecto](docs/estructura.md) para localizar la evidencia
  predictiva, los resultados y el material de respaldo.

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
