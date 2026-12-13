# Experimento cruzado del perfil 867 en Modal

Desde `pdf2_credit_risk`, usa el SDK de `deployments/modal/requirements.txt`, un
perfil autenticado de Modal y el paquete predictivo del 20 de noviembre de 2026.
El preparador verifica el manifiesto de ese paquete. Si está en otra ubicación,
pásala mediante `--source` tanto en la planificación como en Modal.

```bash
PYTHONPATH=src python -m credit_xai.profile_cross plan \
  --output experiments/runs/profile_867_plan.json
```

El plan congela el orden, las semillas, los prompts y las revisiones de pesos.
Cada modelo explica 50 entradas originales y 50 alteradas. Cada una de las diez
variantes se repite cinco veces por Explicador. Las auditorías reciben la
evidencia original y una copia idéntica del CoT y la narrativa de cada caso. El
plan comprende 300 generaciones y hasta 600 verificaciones, en tres fases por
rol. Se registra la falta de narrativa auditable en ambas duplas del Explicador.
La narrativa parcial separada de su CoT se conserva para revisión. Una
verificación truncada o con JSON inválido se conserva y cuenta como abstención.

Los pesos de Qwen3-30B-A3B FP8 y GPT-OSS-20B MXFP4 vienen de sus autores.
Para DeepSeek-R1-Distill-Qwen-14B se usa el checkpoint AWQ INT4 de
`casperhansen`. vLLM carga una revisión por fase y empieza con ocho
secuencias. Ante falta de memoria reduce los lotes a cuatro o dos.
Cada fase tiene un contenedor de un solo uso con una L40S. El Explicador
dispone de 4096 tokens de salida y el Verificador de 2560. Los límites incluyen
el razonamiento. Las solicitudes fuera de contexto quedan registradas.
El archivo de plan indica las versiones y el digest de la imagen base, y cada
intento GPU registra el identificador de la imagen de Modal y su entorno.

## Prueba técnica y proyección

```bash
modal run deployments/modal/profile_867.py --mode technical
```

Esta ejecución consume cómputo. Guarda los pesos en `credit-xai-model-cache`
y la auditoría en `credit-xai-profile-867-audit`. La prueba técnica reserva
los tiempos máximos de CPU, memoria y GPU antes de cada lanzamiento y detiene
nuevos lanzamientos si la reserva acumulada más el margen de USD 0,45 supera
USD 5. Los costos medidos se estiman a las tarifas publicadas. Facturación,
almacenamiento y cargos de plataforma se consultan en Modal. La proyección
del experimento principal se construye a partir del tiempo observado con lotes
llenos y de seis cargas de modelo. También se calcula el costo de una carga
adicional por fase.

La prueba prevé 25 generaciones y hasta 53 verificaciones. Cada Explicador
recibe una entrada original y entre siete y ocho entradas alteradas. Guarda
ocho resultados de Qwen, interrumpe esa fase y la reanuda en otro contenedor.
La comprobación de reanudación cuenta las solicitudes
persistidas en cada intento y verifica que el segundo ejecute solo la
pendiente. Incluye las seis duplas y un control sintético con CoT vacío para
cada Verificador. El control conserva la narrativa de una explicación
generada. La detección de ausencia se registra también cuando el JSON es
válido y el Verificador da otro veredicto.

En el Verificador DeepSeek, vLLM decodifica hasta 1792 tokens de razonamiento
y continúa el mismo turno mediante una gramática de objeto JSON. Ambos
segmentos comparten el límite de 2560 tokens. Se conservan las emisiones de
cada segmento. La corrección siguió a dos pruebas técnicas que conservaron
los dictámenes inválidos en exportaciones independientes. Una nueva
calificación técnica puede reutilizar las otras cinco fases mediante
`--technical-base <directorio>`. Se comprueba la identidad de sus solicitudes
y se guarda el hash del manifiesto de origen.

`technical.json` incluye las comprobaciones, la proyección y las hipótesis de
extrapolación. Se escribe en `experiments/runs/profile_867_cross_technical/`.
Para reconstruirlo desde la copia local:

```bash
PYTHONPATH=src python -m credit_xai.profile_cross technical \
  --run experiments/runs/profile_867_cross_technical
```

Después de que el usuario apruebe la proyección, registra la aprobación y
ejecuta el plan principal.

```bash
PYTHONPATH=src python -m credit_xai.profile_cross approve \
  --run experiments/runs/profile_867_cross_technical \
  --by 'Nombre de quien aprobó' \
  --output experiments/runs/profile_867_approval.json

modal run deployments/modal/profile_867.py --mode main \
  --approval experiments/runs/profile_867_approval.json
```

El lanzamiento principal valida el informe técnico, el registro de aprobación,
el identificador de imagen y la configuración fijada. Si se interrumpe el
cliente, repite el mismo comando cuando termine la llamada activa. El
ejecutor consulta el volumen y procesa solo las solicitudes pendientes.
`--export-only` recupera los archivos sin lanzar inferencia. Cada lote se
confirma en el volumen antes de avanzar. La copia local incluye
`integrity.json` con SHA-256 y tamaño de cada archivo. Si cambia el plan se
requiere otro directorio de salida.

## Concordancia con la condición de entrada

Las métricas presentadas en la tesis se reconstruyen a partir de la corrida
principal, usando como clase positiva la evidencia alterada que recibió el
Explicador.

```bash
PYTHONPATH=src python -m credit_xai.profile_cross input-condition-metrics \
  --run experiments/runs/profile_867_cross_main \
  --output experiments/runs/profile_867_cross_main/results/alteraciones
```

Las tablas incluyen resultados por dupla, por Verificador y por familia de
alteración programada. La revisión ciega del texto permite evaluar aparte qué
errores se manifestaron realmente en el razonamiento o la narrativa.

## Revisión ciega y evaluación del texto

```bash
PYTHONPATH=src python -m credit_xai.profile_cross blind-review \
  --run experiments/runs/profile_867_cross_main \
  --output experiments/runs/profile_867_review.json
```

Usa únicamente la ficha generada para contrastar el CoT y la narrativa con la
evidencia original, antes de consultar los veredictos. Cada explicación se
etiqueta una vez para ambas duplas. Indica el error principal que aparece en el
texto y documenta la comparación en `notes`. El valor JSON `null` representa
una etiqueta pendiente. La categoría textual `"None"` representa una
explicación sin error. Cuando haya duda marca `needs_discussion` y revisa el
caso con el usuario antes de cerrar la etiqueta. Se verifica que los textos
y la evidencia de la ficha coincidan con la auditoría.

Instala Matplotlib para los gráficos. Las tablas y gráficos se reconstruyen
localmente a partir de los archivos guardados y las etiquetas finalizadas.

```bash
PYTHONPATH=src python -m credit_xai.profile_cross score \
  --run experiments/runs/profile_867_cross_main \
  --labels experiments/runs/profile_867_review.json \
  --output experiments/runs/profile_867_cross_main/results
```

- `detection.csv`, `detection.tex` y `confusion.tex` contienen la matriz, las
  abstenciones, los denominadores y la cobertura. La precisión se calcula
  sobre rechazos válidos. Recall y F1 incluyen las abstenciones positivas.
  La exactitud cuenta aciertos sobre todos los casos con narrativa auditable.
- `diagnosis.csv` y `diagnosis.tex` cruzan la categoría observada con el
  acierto del tipo. `input_outcomes.csv` cuenta qué errores aparecieron bajo
  cada condición de entrada.
- `paired_comparisons.csv` y `paired_comparisons.tex` muestran cuántos casos
  acertó solo uno de los verificadores, ambos o ninguno sobre los mismos textos.
- `operations.csv` y `operations.tex` incluyen tokens, carga, tiempos de
  inferencia, GPU-segundos y costo estimado por fase. El tiempo del cliente
  también incluye espera y transporte.
- Las figuras están en PNG y PDF. `presentation.md` resume resultados para la
  presentación. El análisis se circunscribe al perfil 867.

## Fuentes

- [Modal · GPU](https://modal.com/docs/guide/gpu)
- [Modal · Volúmenes](https://modal.com/docs/guide/volumes)
- [Modal · Tarifas](https://modal.com/pricing)
- [Qwen3-30B-A3B FP8](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8)
- [GPT-OSS-20B](https://huggingface.co/openai/gpt-oss-20b)
- [DeepSeek-R1-Distill-Qwen-14B AWQ](https://huggingface.co/casperhansen/deepseek-r1-distill-qwen-14b-awq)
