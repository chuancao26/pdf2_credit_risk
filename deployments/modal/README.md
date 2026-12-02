# Piloto del Explicador global en Modal

Ejecuta Qwen3-8B en una única L4 por lotes. No publica un endpoint ni cambia el
modelo crediticio. Utiliza el ranking SHAP global preparado previamente.

## Configuración fijada

- Pesos: `Qwen/Qwen3-8B`, revisión
  `b968826d9c46dd6066d109eabc6255188de91218`.
- Motor remoto: vLLM 0.11.0, BF16 sin cuantización, modo thinking desactivado.
- Contexto máximo: 8,192 tokens; se rechazan entradas que no dejan espacio para
  la salida, sin truncar la evidencia.
- Semillas 42, 43 y 44; hasta 768 tokens de salida por generación.
- Un contenedor L4, cuatro CPU y 16 GiB de RAM de sistema solicitados.
- Timeout de función: 900 segundos; timeout de arranque: 600 segundos.
- Escalado mínimo cero, máximo uno y ventana de inactividad de dos segundos.
  No se configuran reintentos de inferencia. Modal puede reintentar el arranque
  de contenedores que fallan antes de entrar en la función; si se repite un error
  de arranque, detener la aplicación y corregirlo antes de reanudar.

Los límites acotan esta prueba técnica; no son una garantía de coste exacto ni
una validación científica. Modal factura recursos asignados, incluyendo carga
e inactividad aplicable. El timeout de arranque y el de ejecución son distintos.
Las versiones de pesos y motor quedan registradas en cada respuesta.

## Preparación local

Desde la raíz de `pdf2_credit_risk`, crea un entorno de Python e instala solo el
SDK de despliegue. No es necesario instalar PyTorch o vLLM en tu computadora:

```bash
python -m venv /tmp/credit-xai-modal
/tmp/credit-xai-modal/bin/python -m pip install -r deployments/modal/requirements.txt
/tmp/credit-xai-modal/bin/modal token new
```

El último comando solo es necesario si aún no hay un perfil autenticado. Las
credenciales permanecen en la configuración de Modal; nunca en el repositorio.

Primero prepara `data/evidence/global_reference_v1` con las instrucciones del
README principal. Si la preparación ya existe, puedes reutilizarla.

Para comprobar y guardar la configuración sin conectarse a Modal ni ejecutar
inferencia, utiliza un directorio de salida nuevo:

```bash
PYTHONPATH=src python -m credit_xai.generation.experiment \
  --prepared-dir data/evidence/global_reference_v1 \
  --output-dir experiments/runs/preflight_global_v1 \
  --model-config configs/models/qwen3_8b_pilot.json \
  --experiment-config configs/experiments/global_explainer_pilot.json
```

## Ejecución real

Este comando consume cómputo de Modal:

```bash
/tmp/credit-xai-modal/bin/modal run deployments/modal/pilot.py
```

Por defecto guarda en `experiments/runs/global_qwen3_8b_pilot_v1/`. Se puede
cambiar el destino con `--output-dir`. La primera ejecución construye una imagen
y descarga los pesos. Se reutilizan mediante el volumen `credit-xai-model-cache`;
ese volumen es almacenamiento persistente y puede generar cargos. Las únicas
entradas enviadas para inferencia son el prompt global y su configuración.

Para reanudar la misma ejecución tras una interrupción:

```bash
/tmp/credit-xai-modal/bin/modal run deployments/modal/pilot.py --resume
```

La reanudación exige los mismos datos y parámetros. Omite resultados guardados
correctamente. Si una llamada remota terminó pero su resultado no llegó a
guardarse localmente, puede ser necesario repetirla. Las salidas truncadas y
vacías se conservan y no se repiten silenciosamente; para cambiar límites debe
crearse otra ejecución.

No ejecutar `modal deploy` para este piloto. `modal run` finaliza la aplicación
efímera al terminar. Si se interrumpe el cliente, comprobar el estado en el panel
de Modal antes de iniciar otra ejecución.

## Productos

```text
<run_id>/
├── 00_manifest/run.json                # Estado, configuración y hashes
├── 01_inputs/                         # Copias exactas de evidencia y prompt
├── 02_narratives/
│   ├── rep_001_seed_42.json            # Respuesta, tokens, tiempos y entorno
│   ├── rep_001_seed_42.txt             # Texto literal, sin modificaciones
│   └── ...
└── 06_reports/generation_summary.json  # Recuento y uso de tokens
```

`completed` solo significa que el backend terminó de generar texto sin agotar
el límite. No significa que la narrativa sea correcta. Todas las salidas llevan
`verification_status: not_evaluated`. No se corrigen narrativas mediante reglas
ocultas ni se eliminan etiquetas o frases del texto recibido.

Los tiempos de cada respuesta separan carga del modelo e inferencia; el tiempo
de carga repetido en los registros corresponde a la misma carga y no debe
sumarse tres veces. La factura real se consulta en Modal e incluye más conceptos.

Las ejecuciones están excluidas de Git: respaldar la carpeta completa. Para
revisar texto basta con abrir los `.txt`; no se necesita una GPU.

## Resultado del primer piloto

El 23 de noviembre de 2026 se completó `global_qwen3_8b_pilot_v1` en una NVIDIA
L4. Se recibieron tres textos sin truncamiento, con 2,338 tokens de entrada por
solicitud y 1,121 tokens de salida en total. La aplicación efímera quedó detenida.

| Semilla | Palabras por espacios | Tokens de salida | Inferencia (s) |
| --- | ---: | ---: | ---: |
| 42 | 201 | 349 | 22.76 |
| 43 | 220 | 421 | 26.72 |
| 44 | 203 | 351 | 22.23 |

La carga del modelo tardó 93.86 segundos, una sola vez en el intento exitoso.
Estos tiempos no incluyen todos los conceptos facturados. Hubo dos intentos
anteriores sin narrativas: incompatibilidad del SDK y un error de ruta remota.
Sus detalles quedan en `00_manifest/operational_attempts.json` de la ejecución.

Los [textos originales seleccionados](../../reports/examples/global_qwen3_8b_pilot_v1/)
incluyen un archivo de procedencia con hashes. La
[tabla técnica](../../reports/tables/global_qwen3_8b_pilot_v1.json) conserva los
valores sin redondear. El registro completo permanece en `experiments/runs/` e
incluye una copia del código utilizado en `00_manifest/source/`.

Las tres narrativas siguen sin evaluar. En la lectura preliminar, la semilla 42
añade interpretaciones temporales de variables que no aparecen en la evidencia
ni en las definiciones permitidas del prompt. Esto ofrece un caso concreto para
el futuro Verificador; esta observación no constituye una métrica de fidelidad.

## Pruebas locales

```bash
python -B -m unittest discover -s tests -p 'test_g*.py' -v
```

Incluyen integridad de entradas, reanudación parcial, rechazo de cambios de
configuración, resultados truncados/vacíos y errores de formato del backend.
Los textos simulados pertenecen únicamente a pruebas unitarias.

## Piloto posterior del Verificador

`verifier.py` reutiliza la imagen y el volumen de pesos para revisar 20 casos
de desarrollo y las tres narrativas anteriores. Qwen3-8B se carga después del
trabajo del Explicador, en una única L4. Los límites son 23 solicitudes y 768
tokens por respuesta, temperatura cero y semilla 42. Las etiquetas permanecen
locales y no se incluyen en los mensajes.

La preparación sin red, los comandos de ejecución y reanudación, las métricas y
la exportación de tablas están en
[docs/validacion_narrativas.md](../../docs/validacion_narrativas.md).
Usar el módulo Python allí indicado para preparar sin conectarse a Modal;
`modal run ... --dry-run` inicializa una aplicación de Modal aunque no haga
inferencia. El conjunto reservado para evaluación final permanece sin utilizar.

## Fuentes técnicas

- [Modelo oficial Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B).
- [vLLM: inferencia por lotes](https://docs.vllm.ai/en/v0.11.0/api/vllm/entrypoints/llm.html).
- [Modal: GPU](https://modal.com/docs/guide/gpu).
- [Modal: timeouts](https://modal.com/docs/guide/timeouts).
- [Modal: precios](https://modal.com/pricing).

## Piloto cruzado del perfil 867 (v2)

`profile_pilot.py` carga Qwen3-8B, GPT-OSS-20B y DeepSeek-R1-Distill-Qwen-7B
por turnos en una L4. Usa el paquete predictivo de referencia, los prompts
en español y las revisiones de pesos fijadas en
[`profile_prompt_v2.json`](../../configs/experiments/profile_prompt_v2.json).
El ZIP predictivo debe estar disponible en la ruta fijada en ese archivo.
Cada modelo usa su formato nativo de razonamiento. La imagen precarga el
vocabulario de Harmony para GPT-OSS y comprueba su SHA-256. La compatibilidad
de los tres modelos se comprueba con la prueba corta.
[Procedimiento de vLLM para Harmony](https://docs.vllm.ai/projects/recipes/en/latest/OpenAI/GPT-OSS.html).

| Modo | Borradores iniciales | Auditorías cruzadas | Auditorías sintéticas | Máximo de solicitudes |
| --- | ---: | ---: | ---: | ---: |
| `smoke` | 3 | 6 | 6 | 15 |
| `pilot` | 30 | 60 | 90 | 300 |

Los dos verificadores distintos del autor reciben el mismo borrador. En
`smoke` cada modelo verifica también un control y su versión con un efecto
local inventado. En `pilot` cada modelo verifica cinco controles y 25
alteraciones de una sola oración. Por cada rechazo válido de un borrador
natural, `pilot` admite una corrección y una nueva auditoría. Si el
borrador incumple el contrato, ambas duplas conservan ese caso en su
denominador y se omiten sus llamadas dependientes.

Comprueba primero las entradas en un destino nuevo, desde `pdf2_credit_risk`:

```bash
PYTHONPATH=src python -B -m credit_xai.generation.profile_pilot \
  --size smoke --output-dir experiments/runs/preflight_profile_867_v2
```

Prueba técnica en Modal, con uso de GPU:

```bash
/tmp/credit-xai-modal/bin/modal run deployments/modal/profile_pilot.py --size smoke
```

Tras comprobar los tres adaptadores y las salidas JSON, el comando para el
piloto completo es:

```bash
/tmp/credit-xai-modal/bin/modal run deployments/modal/profile_pilot.py --size pilot
```

Cada modo escribe en un destino distinto (`profile_867_smoke_v2` y
`profile_867_pilot_v2`, bajo `experiments/runs/`). Añade `--resume` con el
mismo modo y destino para continuar una corrida interrumpida. El plan, el
código, la evidencia y los prompts se comprueban antes de reanudar. Si la
corrida se planificó con el módulo local y se quiere reutilizar su carpeta,
indica `--output-dir` y `--resume`. La aplicación es efímera y el volumen de
pesos `credit-xai-model-cache` se reutiliza entre corridas.

- `inputs.json` guarda el plan, los hashes de código, la evidencia, los
  prompts, los casos y sus etiquetas. Las etiquetas se usan localmente para
  calcular las métricas.
- `responses/` guarda cada mensaje, salida nativa, respuesta final, tokens,
  tiempos y estado del contrato. Cada respuesta se guarda al recibirla.
- `report.json` contiene precisión, recall, F1 conservador, cobertura de
  decisión, exactitud y falsos positivos para los casos etiquetados, por
  modelo verificador. El F1 incluye las abstenciones positivas en su
  denominador. Los criterios sin positivos se muestran con F1 indefinido.
  Para las seis duplas naturales se informa el estado inicial, las
  correcciones intentadas y la decisión posterior. Esas decisiones
  requieren anotación independiente para medir la calidad final.

Los casos comparten un solo perfil. Las cifras describen este banco de
desarrollo y los resultados de la prueba corta sirven para comprobar
el funcionamiento del lanzador.

### Resultado de la prueba corta

La L4 cargó los tres modelos. Se guardaron 13 respuestas tras reanudar
la corrida que alcanzó el límite local de 25 minutos. El borrador
inválido de DeepSeek impidió dos de las seis verificaciones cruzadas.
Qwen y GPT-OSS devolvieron borradores estructuralmente válidos. GPT-OSS
aceptó el control limpio con el único dictamen válido de las diez
verificaciones ejecutadas. Las otras nueve fueron abstenciones por
incumplimiento del contrato o por agotar el límite de salida.

Las respuestas guardadas sumaron 26,5 minutos de generación. Las cargas
registradas sumaron 9,2 minutos contando cada llamada remota una vez.
El tiempo transcurrido también incluyó construcción de la imagen, esperas
de arranque y el trabajo interrumpido. Los archivos están en
`experiments/runs/profile_867_smoke_v2/`. El piloto completo sigue pendiente.
