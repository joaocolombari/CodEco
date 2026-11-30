"""Command line entry point: ``uv run -m codeco.classify [--test]``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from codeco.codeco_path import CodecoPath
from codeco.classify import MODEL_ORDER, classification_heads, run


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classifica embeddings de foundation models em ordem deterministica."
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Executa o fluxo de teste em data/tests/classify; as demais opcoes valem apenas com --test.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_ORDER,
        default=list(MODEL_ORDER),
        help="Modelos a processar; BirdNET sempre precede Perch.",
    )
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--head", choices=("linear", "mlp"), default="mlp")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--embeddings-index", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-early-stopping", action="store_true")
    parser.add_argument("--plot-training-curves", action="store_true")
    return parser.parse_args()


def main() -> None:
    arguments = _parse_arguments()
    if not arguments.test:
        tables = CodecoPath.discover().tables
        embeddings_indices = {
            model: tables / f"{model}_embeddings.csv" for model in MODEL_ORDER
        }
        for head in classification_heads():
            run(head=head, embeddings_indices=embeddings_indices)
        return
    run(
        models=arguments.models,
        datasets=arguments.datasets,
        head=arguments.head,
        seed=arguments.seed,
        embeddings_index=arguments.embeddings_index,
        checkpoint_path=arguments.checkpoint,
        force=arguments.force,
        early_stopping=not arguments.no_early_stopping,
        plot_training_curves=arguments.plot_training_curves,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except Exception as error:
        print(f"Falha no pipeline de classificacao: {error}", file=sys.stderr)
        raise SystemExit(1) from None
