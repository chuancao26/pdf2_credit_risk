# Revisión ciega local del perfil 867

Desde `pdf2_credit_risk`, ejecuta:

```bash
python3 tools/revision_ciega/servidor.py
```

Abre `http://127.0.0.1:8765`. La página lee
`experiments/runs/profile_867_review.json` y guarda cada envío en
`experiments/runs/profile_867_review_labeled.json`. Al volver a iniciar el
servidor, se recupera el progreso. Puedes detenerlo con Ctrl+C.

- **Enviar error** guarda la categoría seleccionada y tu nota.
- **Sin error** registra que la explicación concuerda con la evidencia.
- **Marcar duda** guarda tu nota y deja el caso en la vista **Dudas**.
- **Todos los casos** permite regresar a una explicación y actualizar su veredicto.

Cuando se cierren las etiquetas y las dudas, usa
`experiments/runs/profile_867_review_labeled.json` como argumento `--labels` del
comando de análisis.
