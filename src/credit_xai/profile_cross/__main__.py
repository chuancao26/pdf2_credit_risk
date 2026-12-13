"""Planificación, revisión ciega y reconstrucción de resultados sin Modal."""

import argparse
import json
from pathlib import Path

from credit_xai.generation.deepseek_profile import DEFAULT_SOURCE
from credit_xai.profile_cross.audit import save
from credit_xai.profile_cross.input_conditions import input_condition_metrics
from credit_xai.profile_cross.protocol import digest, make_plan
from credit_xai.profile_cross.report import approve, blind_packet, score, technical_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="materializa casos, semillas, orden y prompts")
    plan.add_argument("--mode", choices=("technical", "main"), default="main")
    plan.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    plan.add_argument("--output", type=Path, required=True)
    tech = commands.add_parser("technical", help="reconstruye la proyección desde la exportación")
    tech.add_argument("--run", type=Path, required=True)
    approval = commands.add_parser("approve", help="registra una aprobación de la proyección ya concedida")
    approval.add_argument("--run", type=Path, required=True)
    approval.add_argument("--by", required=True)
    approval.add_argument("--output", type=Path, required=True)
    review = commands.add_parser("blind-review", help="exporta solo evidencia original, CoT y narrativa")
    review.add_argument("--run", type=Path, required=True)
    review.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("score", help="genera métricas, tablas y gráficos en CPU")
    report.add_argument("--run", type=Path, required=True)
    report.add_argument("--labels", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    conditions = commands.add_parser("input-condition-metrics", help="mide concordancia con la condición de entrada")
    conditions.add_argument("--run", type=Path, required=True)
    conditions.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        run = make_plan(args.mode, args.source)
        save(args.output, run)
        print(f"{len(run['cases'])} generaciones, {2 * len(run['cases'])} verificaciones emparejadas previstas")
        print(f"SHA-256 del plan {digest(run)}")
    elif args.command == "technical":
        print(json.dumps(technical_report(args.run), ensure_ascii=False, indent=2))
    elif args.command == "approve":
        approve(args.run, args.output, args.by)
    elif args.command == "blind-review":
        packet, _ = blind_packet(args.run, args.output)
        print(f"{len(packet['cases'])} explicaciones para revisión ciega")
    elif args.command == "score":
        score(args.run, args.labels, args.output)
        print(f"Resultados: {args.output}")
    elif args.command == "input-condition-metrics":
        input_condition_metrics(args.run, args.output)
        print(f"Resultados por condición de entrada: {args.output}")


if __name__ == "__main__":
    main()
