"""Comprobaciones técnicas, revisión ciega y evaluación local del perfil 867."""

from collections import Counter
import csv
import math
from pathlib import Path

from credit_xai.evaluation.detection import binary_metrics, divide
from credit_xai.generation.deepseek_profile import read_json
from credit_xai.generation.profile_protocol import PROFILE_ERROR_TYPES, evidence_for_agents
from credit_xai.profile_cross.audit import check_export, pending_requests, record_reader, save
from credit_xai.profile_cross.protocol import MODELS, PHASES, digest, phase_requests

ERRORS = PROFILE_ERROR_TYPES[:-1]


def configuration_id(plan):
    return digest({key: plan[key] for key in ("settings", "evidence", "prompts", "synthetic_inputs")})


def rate(plan, gpu=True):
    settings = plan["settings"]
    rates, resource = settings["rates"], settings["resource"]
    mib = resource["memory_mib"] if gpu else resource["preload_memory_mib"]
    return ((rates["gpu_per_sec"] if gpu else 0) + resource["vcpus"] / 2 * rates["physical_cpu_per_sec"]
            + mib / 1024 * rates["gib_per_sec"])


def complete_phases(root, plan):
    read = record_reader(root)
    phases = {}
    for phase in plan["phase_order"]:
        requests = phase_requests(plan, phase, read)
        pending = pending_requests(root, phase, requests)
        if pending:
            raise ValueError(f"Faltan {len(pending)} solicitudes de {phase}")
        phases[phase] = [read(phase, r["id"]) for r in requests]
    return phases


def operations(root, plan, phases):
    attempts = {path.stem: read_json(path) for path in sorted((root / "attempts").glob("*.json"))}
    events = [read_json(p) for p in (root / "events").glob("*-client.json")]
    receipts = {e["attempt"]: e for e in events}
    batches = {key: [read_json(p) for p in sorted((root / "batches" / key).glob("*.json"))] for key in attempts}
    reservations = {p.stem: read_json(p) for p in (root / "reservations").glob("*.json")}
    rows = []
    for phase, records in {"preload": [], **phases}.items():
        gpu = phase != "preload"
        selected = {key: item for key, item in attempts.items() if item["phase"] == phase}
        loads = [item for a in selected.values() for item in a.get("loads", [])]
        links = [batch for key in selected for batch in batches[key]]
        completed = [batch for batch in links if batch["outcome"] == "completed"]
        measured = sum(a.get("wall_seconds", 0) for a in selected.values())
        unknown = ({key for key, a in selected.items() if "wall_seconds" not in a}
                   | {key for key, a in reservations.items() if a["phase"] == phase and key not in selected}
                   | {e["attempt"] for e in events if e["phase"] == phase and e["attempt"] not in selected})
        usage = [r["response"]["usage"] for r in records]
        resource = plan["settings"]["resource"]
        memory_mib = resource["memory_mib"] if gpu else resource["preload_memory_mib"]
        output_tokens = sum(u["completion_tokens"] for u in usage)
        batch_seconds = sum(b["seconds"] for b in completed)
        rows.append({"phase": phase, "calls": len(selected), "requests": len(records),
                     "valid": sum(r["status"] == "valid" for r in records),
                     "truncated": sum(r["status"] == "truncated" for r in records),
                     "reasoning_segment_truncated": sum(
                         r["response"].get("reasoning_segment", {}).get("finish_reason") == "length" for r in records),
                     "context_limit": sum(r["status"] == "context_limit" for r in records),
                     "invalid": sum(r["status"] == "invalid" for r in records),
                     "prompt_tokens": sum(u["prompt_tokens"] for u in usage),
                     "completion_tokens": output_tokens,
                     "completion_tokens_per_batch_second": divide(output_tokens, batch_seconds),
                     "load_seconds": sum(item["seconds"] for item in loads),
                     "batch_seconds": batch_seconds,
                     "oom_seconds": sum(b["seconds"] for b in links if b["outcome"] == "oom"),
                     "worker_seconds": measured, "gpu_seconds": measured if gpu else 0,
                     "cpu_vcpu_seconds": measured * resource["vcpus"],
                     "memory_gib_seconds": measured * memory_mib / 1024,
                     "client_seconds": sum(receipts[k]["elapsed_seconds"] for k in selected if k in receipts),
                     "incomplete_timing": len(unknown),
                     "estimated_usd": measured * rate(plan, gpu), "rate_usd_per_second": rate(plan, gpu)})
    return rows, attempts, batches


def technical_report(root):
    plan, export_id = check_export(root)
    if plan["mode"] != "technical":
        raise ValueError("Se requiere la exportación de la prueba técnica")
    phases = complete_phases(root, plan)
    rows, attempts, batches = operations(root, plan, phases)
    pairs, missing, formats = {}, {}, {}
    for model in MODELS:
        generated = phases[f"explainer-{model}"]
        audited = phases[f"verifier-{model}"]
        formats[model] = {
            "explanation_with_both_channels": sum(r["status"] == "valid" and bool(r.get("cot", "").strip())
                                                   for r in generated),
            "verdict_with_both_channels": sum(r["status"] == "valid" and bool(r.get("cot", "").strip())
                                               for r in audited),
        }
        for explainer in MODELS.keys() - {model}:
            selected = [r for r in audited if r["request"]["id"].startswith(explainer + "-")]
            pairs[f"{explainer}->{model}"] = sum(r["status"] == "valid" for r in selected)
        controls = [r for r in audited if r["request"]["id"] == f"missing-cot-{model}"]
        missing[model] = {"calls": len(controls), "valid": sum(r["status"] == "valid" for r in controls),
                          "detected": sum(r.get("verdict", {}).get("error type") == "MissingCoT" for r in controls)}

    qwen = phases["explainer-qwen"]
    interrupted = {key for key, attempt in attempts.items()
                   if attempt["phase"] == "explainer-qwen" and attempt["state"] == "interrupted"}
    initial = {key for attempt in interrupted for b in batches[attempt] if b["outcome"] == "completed"
               for key in b["requests"]}
    saved = [(b["requests"], key) for key, attempt in attempts.items() if attempt["phase"] == "explainer-qwen"
             for b in batches[key] if b["outcome"] == "completed"]
    occurrences = Counter(key for keys, _ in saved for key in keys)
    resumed = (len(initial) == 8 and len(qwen) == 9
               and occurrences == Counter(r["request"]["id"] for r in qwen)
               and all((r["batch"]["attempt"] in interrupted) == (r["request"]["id"] in initial) for r in qwen))

    projected = []
    for row in rows:
        phase = row["phase"]
        if phase == "preload":
            continue
        measured = [b for key, attempt in attempts.items() if attempt["phase"] == phase for b in batches[key]
                    if b["outcome"] == "completed"]
        phase_attempts = [a for a in attempts.values() if a["phase"] == phase and a.get("loads")]
        load = max((sum(item["seconds"] for item in a["loads"]) for a in phase_attempts), default=0)
        active = min((b["active"] for b in measured), default=0)
        # Se usa el lote más lleno medido con el tamaño finalmente viable.
        examples = [b for b in measured if b["active"] == active]
        fullness = max((len(b["requests"]) for b in examples), default=0)
        batch_seconds = max((b["seconds"] for b in examples if len(b["requests"]) == fullness), default=0)
        target = 100 if phase.startswith("explainer") else 200
        seconds = load + math.ceil(target / fullness) * batch_seconds if fullness else None
        overhead = max((a.get("wall_seconds", 0) - sum(b["seconds"] for b in batches[key])
                        - sum(item["seconds"] for item in a.get("loads", []))
                        for key, a in attempts.items() if a["phase"] == phase), default=0)
        seconds = seconds + max(0, overhead) if seconds is not None else None
        resource = plan["settings"]["resource"]
        projected.append({"phase": phase, "target": target, "active": active, "measured_batch_size": fullness,
                          "measured_batch_seconds": batch_seconds, "load_seconds": load,
                          "estimated_gpu_seconds": seconds,
                          "estimated_cpu_vcpu_seconds": seconds * resource["vcpus"] if seconds is not None else None,
                          "estimated_memory_gib_seconds": seconds * resource["memory_mib"] / 1024
                          if seconds is not None else None,
                          "estimated_usd": seconds * rate(plan) if seconds is not None else None,
                          "additional_reload_usd": load * rate(plan)})
    image_ids = sorted({a["modal_image_id"] for a in attempts.values() if a.get("modal_image_id")})
    passed = (all(pairs.values()) and all(all(c.values()) for c in formats.values())
              and all(c["valid"] == 1 for c in missing.values()) and resumed and len(image_ids) == 1
              and all(p["measured_batch_size"] for p in projected))
    result = {
        "schema": "profile-867-technical/1", "passed": passed, "export_sha256": export_id,
        "main_configuration_sha256": configuration_id(plan), "modal_image_ids": image_ids,
        "valid_verdicts_per_pair": pairs, "formats": formats, "missing_cot": missing,
        "resumed_without_duplicate_requests": resumed, "operations": rows, "projection": projected,
        "estimated_900_passes_usd": sum(p["estimated_usd"] or 0 for p in projected),
        "estimated_with_extra_reload_per_phase_usd": sum((p["estimated_usd"] or 0) + p["additional_reload_usd"]
                                                        for p in projected),
        "rates": plan["settings"]["rates"],
        "deepseek_verifier_final": plan["settings"].get("deepseek_verifier_final"),
        "assumptions": "Estimación lineal por lote observado, seis cargas y tarifas asignadas. "
                       "La sensibilidad añade otra carga por fase. La proyección depende de la longitud de las salidas.",
    }
    save(root / "technical.json", result)
    return result


def approve(technical_root, path, approver):
    if not approver.strip():
        raise ValueError("Identifica quién aprobó la proyección")
    report = technical_report(technical_root)
    if not report["passed"]:
        raise ValueError("Las comprobaciones de la prueba técnica deben pasar antes de aprobar")
    approval = {"schema": "profile-867-approval/1", "approved_by": approver,
                "technical_root": str(technical_root.resolve()), "report_sha256": digest(report)}
    save(path, approval)


def check_approval(path, plan, image_id):
    approval = read_json(path)
    if approval.get("schema") != "profile-867-approval/1" or not approval["approved_by"].strip():
        raise ValueError("Se requiere el registro de aprobación de la proyección")
    report = technical_report(Path(approval["technical_root"]))
    if (not report["passed"] or digest(report) != approval["report_sha256"]
            or report["main_configuration_sha256"] != configuration_id(plan)
            or report["modal_image_ids"] != [image_id]):
        raise ValueError("La aprobación no coincide con la prueba técnica, configuración o imagen")


def blind_packet(root, target):
    plan, _ = check_export(root)
    if plan["mode"] != "main":
        raise ValueError("La revisión ciega usa exclusivamente la corrida principal")
    lookup = {}
    for phase in (phase for phase in PHASES if phase.startswith("explainer")):
        read = record_reader(root)
        requests = phase_requests(plan, phase, read)
        if pending_requests(root, phase, requests):
            raise ValueError("Completa las tres fases de generación antes de preparar la revisión")
        for request in requests:
            record = read(phase, request["id"])
            if "draft" in record:
                review_id = digest([plan["evidence"]["provenance"], request["id"], record["draft"]])[:20]
                if review_id in lookup:
                    raise ValueError("Identificador de revisión duplicado")
                lookup[review_id] = (request["id"], record["draft"])
    packet = {"schema": "profile-867-blind-review/1", "evidence": evidence_for_agents(plan["evidence"]),
              "cases": {review_id: {**draft, "error_type": None, "notes": "", "needs_discussion": False}
                        for review_id, (_, draft) in sorted(lookup.items())}}
    if target is not None:
        if target.exists():
            raise FileExistsError(f"Ya existe la ficha de revisión: {target}")
        save(target, packet)
    return packet, lookup


def reviewed_labels(root, reviewed):
    template, lookup = blind_packet(root, None)
    labels = read_json(reviewed)
    if (labels.get("schema") != template["schema"] or labels.get("evidence") != template["evidence"]
            or set(labels["cases"]) != set(lookup)):
        raise ValueError("La ficha de etiquetas difiere de la revisión ciega exportada")
    final = {}
    for review_id, (key, draft) in lookup.items():
        label = labels["cases"][review_id]
        if (any(label.get(k) != v for k, v in draft.items())
                or label.get("needs_discussion") is not False
                or label.get("error_type") not in PROFILE_ERROR_TYPES
                or not isinstance(label.get("notes"), str) or not label["notes"].strip()):
            raise ValueError(f"Revisa la etiqueta, la justificación o la discusión pendiente de {review_id}")
        final[key] = label["error_type"]
    return final


def predicted_error(record):
    if record["status"] == "valid":
        return record["verdict"]["error type"]
    return None


def measure_detection(explainer, verifier, planned, records, labels):
    predictions = {r["request"]["id"]: predicted_error(r) for r in records}
    metric = binary_metrics([
        (labels[key] != "None", pred != "None" if pred is not None else None)
        for key, pred in predictions.items()
    ])
    tp, tn, fp, fn = (metric[key] for key in ("tp", "tn", "fp", "fn"))
    positives = tp + fn + metric["abstain_positive"]
    negatives = tn + fp + metric["abstain_negative"]
    decided = tp + tn + fp + fn
    coverage = {
        "auditable_coverage": (len(records), planned),
        "decision_coverage": (decided, len(records)),
        "end_to_end_coverage": (decided, planned),
        "precision": (tp, tp + fp),
        "recall": (tp, positives),
        "f1_conservative": (2 * tp, 2 * tp + fp + fn + metric["abstain_positive"]),
        "accuracy": (tp + tn, len(records)),
        "false_positive_rate": (fp, negatives),
    }
    row = {"explainer": explainer, "verifier": verifier, "planned": planned, "auditable": len(records),
           "without_auditable_narrative": planned - len(records), "decided": decided,
           "tp": tp, "tn": tn, "fp": fp, "fn": fn,
           "abstain_positive": metric["abstain_positive"], "abstain_negative": metric["abstain_negative"]}
    for name, (num, den) in coverage.items():
        row.update({name: divide(num, den), f"{name}_n": num, f"{name}_N": den})
    diagnostic = []
    for kind in (*ERRORS, "any_error"):
        keys = [key for key in predictions
                if labels[key] == kind or (kind == "any_error" and labels[key] != "None")]
        detected = sum(predictions[key] not in (None, "None") for key in keys)
        correct = sum(predictions[key] == labels[key] for key in keys)
        diagnostic.append({"explainer": explainer, "verifier": verifier, "error_type": kind,
                           "actual_errors": len(keys), "detected_errors": detected, "type_hits": correct,
                           "abstentions": sum(predictions[key] is None for key in keys),
                           "detection_recall": divide(detected, len(keys)),
                           "type_accuracy": divide(correct, len(keys)),
                           "type_accuracy_given_detection": divide(correct, detected)})
    return row, diagnostic, predictions


def count_paired(first, second, keys, correctness):
    counts = Counter((correctness(key, first[key]), correctness(key, second[key])) for key in keys)
    return {"pairs": len(keys), "both_correct": counts[True, True], "first_only": counts[True, False],
            "second_only": counts[False, True], "neither_correct": counts[False, False],
            "first_minus_second": divide(counts[True, False] - counts[False, True], len(keys))}


def matched_comparisons(predictions, labels):
    comparisons = []
    for exp in MODELS:
        first, second = [name for name in MODELS if name != exp]
        a, b = (predictions[(exp, v)] for v in (first, second))
        if a.keys() != b.keys():
            raise ValueError(f"Las auditorías para {exp} no cubren los mismos textos")
        keys = list(a)
        for name, subset, correct in (
            ("detection", keys, lambda k, p: p is not None and (p != "None") == (labels[k] != "None")),
            ("error_type", [k for k in keys if labels[k] != "None"], lambda k, p: p == labels[k]),
        ):
            comparisons.append({"explainer": exp, "first_verifier": first, "second_verifier": second,
                                "measure": name, **count_paired(a, b, subset, correct)})
    return comparisons


def propagation_rows(plan, labels):
    targets = {record["id"]: record["target_error_type"] for record in plan["synthetic_inputs"]["cases"]}
    results = {}
    for key, case in plan["cases"].items():
        target = targets.get(case["variant"], "original")
        label = labels.get(key, "without_narrative")
        results.setdefault((case["explainer"], target), Counter())[label] += 1
    return [{"explainer": model, "input_target": target, "planned": sum(counts.values()), **{
        kind: counts[kind] for kind in (*PROFILE_ERROR_TYPES, "without_narrative")
    }} for (model, target), counts in sorted(results.items())]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fraction(n, total):
    return f"{100 * n / total:.1f}% ({n}/{total})" if total else f"-- ({n}/{total})"


def latex_table(path, headers, rows, *, compact=False):
    def escape(value):
        escapes = {"%": r"\%", "_": r"\_", "&": r"\&", "#": r"\#", "$": r"\$"}
        return "".join(escapes.get(char, char) for char in str(value))

    lines = [r"\begin{tabular}{" + "l" + "r" * (len(headers) - 1) + "}", r"\hline"]
    for row in [headers, *rows]:
        lines.append(" & ".join(map(escape, row)) + r" \\")
        if row == headers:
            lines.append(r"\hline")
    lines.extend([r"\hline", r"\end{tabular}"])
    if compact:
        lines = [r"\begingroup", r"\small", r"\setlength{\tabcolsep}{1.5pt}",
                 r"\ifdefined\setstretch\setstretch{1}\fi", *lines, r"\endgroup"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_tables(target, detection, diagnosis, operational, matched, propagation):
    for name, rows in (("detection", detection), ("diagnosis", diagnosis), ("operations", operational),
                       ("paired_comparisons", matched), ("input_outcomes", propagation)):
        write_csv(target / f"{name}.csv", rows)

    def pair(row):
        return f"{row['explainer']} / {row['verifier']}"

    measures = ("precision", "recall", "f1_conservative", "accuracy", "false_positive_rate")
    latex_table(target / "detection.tex", ["Dupla", "Precisión", "Recall", "F1", "Exactitud", "Falsos positivos"], [
        [pair(row), *(fraction(row[f"{key}_n"], row[f"{key}_N"]) for key in measures)]
        for row in detection
    ])
    latex_table(target / "confusion.tex", ["Dupla", "VP", "VN", "FP", "FN", "Abs. pos.", "Abs. neg.", "Auditables", "Válidos"], [
        [pair(r), r["tp"], r["tn"], r["fp"], r["fn"], r["abstain_positive"], r["abstain_negative"],
         f"{r['auditable']}/{r['planned']}", f"{r['decided']}/{r['auditable']}"] for r in detection
    ])
    latex_table(target / "diagnosis.tex", ["Dupla", "Error", "Casos", "Detectados", "Tipo correcto"], [
        [pair(r), r["error_type"], r["actual_errors"], fraction(r["detected_errors"], r["actual_errors"]),
         fraction(r["type_hits"], r["actual_errors"])] for r in diagnosis
    ])
    latex_table(target / "operations.tex", ["Fase", "Solicitudes", "Tokens entrada", "Tokens salida", "Carga (s)",
                                            "GPU (s)", "USD est."], [
        [r["phase"], r["requests"], r["prompt_tokens"], r["completion_tokens"], f"{r['load_seconds']:.1f}",
         f"{r['gpu_seconds']:.1f}", f"{r['estimated_usd']:.2f}"] for r in operational
    ])
    latex_table(target / "paired_comparisons.tex",
                ["Explicador / verificadores", "Medida", "Pares", "Ambos", "Solo 1", "Solo 2", "Ninguno"],
                [[f"{r['explainer']} / {r['first_verifier']} y {r['second_verifier']}", r["measure"],
                  r["pairs"], r["both_correct"], r["first_only"], r["second_only"], r["neither_correct"]]
                 for r in matched])


def plots(target, detection, diagnosis, operations_rows):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    def save_figure(fig, name):
        for extension in ("png", "pdf"):
            fig.savefig(target / f"{name}.{extension}", dpi=180, bbox_inches="tight")
        plt.close(fig)

    labels = [f"{row['explainer']} → {row['verifier']}" for row in detection]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    measures = (("recall", "Recall de error", "#18566b"), ("end_to_end_coverage", "Cobertura de punta a punta", "#b04b25"))
    for ax, (measure, title, color) in zip(axes, measures):
        values = [row[measure] or 0 for row in detection]
        bars = ax.barh(labels, values, color=color, height=.62)
        ax.bar_label(bars, labels=[f"{r[f'{measure}_n']}/{r[f'{measure}_N']}" for r in detection], padding=4)
        ax.set_xlim(0, 1.2)
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(title)
        ax.invert_yaxis()
    fig.suptitle("Detección y cobertura · perfil 867")
    save_figure(fig, "detection")

    data = [[r for r in diagnosis if f"{r['explainer']} → {r['verifier']}" == label and
             r["error_type"] != "any_error"] for label in labels]
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    image = ax.imshow([[r["type_accuracy"] or 0 for r in row] for row in data], vmin=0, vmax=1, cmap="Blues")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks(range(len(ERRORS)), ERRORS, rotation=30, ha="right")
    for i, row in enumerate(data):
        for j, r in enumerate(row):
            ax.text(j, i, f"{r['type_hits']}/{r['actual_errors']}", ha="center", va="center",
                    color="white" if (r["type_accuracy"] or 0) > .6 else "#102a3d")
    fig.colorbar(image, ax=ax, format=PercentFormatter(1))
    ax.set_title("Diagnóstico exacto por tipo observado · perfil 867")
    save_figure(fig, "diagnosis")

    data = [r for r in operations_rows if r["phase"] != "preload"]
    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    bars = ax.barh([r["phase"] for r in data], [r["gpu_seconds"] for r in data], color="#18566b")
    ax.bar_label(bars, labels=[f"{r['estimated_usd']:.2f} USD" for r in data], padding=4)
    ax.margins(x=.22)
    ax.invert_yaxis()
    ax.set_xlabel("GPU-segundos medidos")
    ax.set_title("Cómputo por fase · perfil 867")
    save_figure(fig, "operations")


def score(root, reviewed, target):
    plan, export_id = check_export(root)
    if plan["mode"] != "main":
        raise ValueError("Los resultados finales requieren el plan principal")
    labels = reviewed_labels(root, reviewed)
    phases = complete_phases(root, plan)
    operational, _, _ = operations(root, plan, phases)
    detection, diagnosis, predictions = [], [], {}
    for exp in MODELS:
        planned = sum(case["explainer"] == exp for case in plan["cases"].values())
        for ver in MODELS:
            if exp == ver:
                continue
            records = [record for record in phases[f"verifier-{ver}"]
                       if plan["cases"][record["request"]["id"]]["explainer"] == exp]
            row, types, cases = measure_detection(exp, ver, planned, records, labels)
            detection.append(row)
            diagnosis.extend(types)
            predictions[(exp, ver)] = cases
    matched = matched_comparisons(predictions, labels)
    propagation = propagation_rows(plan, labels)
    target.mkdir(parents=True, exist_ok=True)
    export_tables(target, detection, diagnosis, operational, matched, propagation)
    plots(target, detection, diagnosis, operational)

    summary = ["# Experimento cruzado del perfil 867", "",
               f"Se etiquetaron {len(labels)} de las {len(plan['cases'])} generaciones planificadas.",
               "Cada dupla compara 100 intentos por Explicador. La clase positiva es una explicación con error.", "",
               "| Explicador | Verificador | Auditables | Recall | F1 | Exactitud | Decisiones válidas |",
               "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in detection:
        metrics = [fraction(row[f"{k}_n"], row[f"{k}_N"]) for k in
                   ("auditable_coverage", "recall", "f1_conservative", "accuracy", "decision_coverage")]
        summary.append("| " + " | ".join([row["explainer"], row["verifier"], *metrics]) + " |")
    summary.extend(["", "## Comparación sobre los mismos textos", ""])
    for row in matched:
        if row["measure"] == "detection":
            summary.append(f"- **{row['explainer']}** · {row['pairs']} textos. Solo {row['first_verifier']} acertó "
                           f"en {row['first_only']} y solo {row['second_verifier']} en {row['second_only']}. "
                           f"Ambos acertaron en {row['both_correct']}.")
    gpu_seconds = sum(row["gpu_seconds"] for row in operational)
    cost = sum(row["estimated_usd"] for row in operational)
    unknown = sum(row["incomplete_timing"] for row in operational)
    summary.extend([
        "", "## Operación", "",
        f"Se midieron {gpu_seconds:.1f} GPU-segundos. El costo de cómputo estimado es USD {cost:.2f}. "
        f"Hay {unknown} intentos con tiempos incompletos.", "",
        "Las abstenciones permanecen en los denominadores del recall y la exactitud. El F1 conservador "
        "trata las abstenciones positivas como falsos negativos. Los errores de diagnóstico se cuentan "
        "según la etiqueta observada en CoT y narrativa. Las seis duplas usan el mismo perfil 867, "
        "por lo que los recuentos describen este perfil.", "",
        "DeepSeek generó el razonamiento del Verificador y continuó el mismo turno con una gramática JSON. "
        "El registro operativo incluye ambos segmentos dentro del mismo límite de salida.", "",
    ])
    (target / "presentation.md").write_text("\n".join(summary), encoding="utf-8")
    result = {"schema": "profile-867-results/1", "audit_manifest_sha256": export_id,
              "labels_sha256": digest(read_json(reviewed)), "positive_class": "explanation_has_error",
              "detection": detection, "diagnosis": diagnosis,
              "operations": operational, "paired_comparisons": matched, "input_outcomes": propagation}
    save(target / "results.json", result)
    return result
