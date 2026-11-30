"""Command line entry point: ``uv run -m codeco.embeddings [--test]``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from codeco.embeddings import MODEL_ORDER, run


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gera embeddings de foundation models em ordem deterministica."
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Executa o fluxo de teste em data/tests/embeddings; as demais opcoes valem apenas com --test.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_ORDER,
        default=list(MODEL_ORDER),
        help="Modelos a processar; BirdNET sempre precede Perch.",
    )
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--codecs", nargs="+")
    parser.add_argument("--max-clips-per-dataset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-batch-size", type=int, default=512)
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.85)
    parser.add_argument("--encodec-memory-fraction", type=float, default=0.8)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    if arguments.max_clips_per_dataset < 0:
        parser.error("--max-clips-per-dataset nao pode ser negativo.")
    if arguments.batch_size < 1:
        parser.error("--batch-size deve ser maior que zero.")
    if arguments.max_batch_size < arguments.batch_size:
        parser.error("--max-batch-size deve ser maior ou igual a --batch-size.")
    if not 0 < arguments.gpu_memory_fraction < 1:
        parser.error("--gpu-memory-fraction deve estar entre zero e um.")
    if not 0 < arguments.encodec_memory_fraction < 1:
        parser.error("--encodec-memory-fraction deve estar entre zero e um.")
    return arguments


def main() -> None:
    arguments = _parse_arguments()
    if not arguments.test:
        from codeco.prepare_table import load_baseline

        run(baseline=load_baseline(), max_clips_per_dataset=None)
        return
    run(
        models=arguments.models,
        datasets=arguments.datasets,
        codecs=arguments.codecs,
        max_clips_per_dataset=(
            None
            if arguments.max_clips_per_dataset == 0
            else arguments.max_clips_per_dataset
        ),
        seed=arguments.seed,
        batch_size=arguments.batch_size,
        max_batch_size=arguments.max_batch_size,
        gpu_memory_fraction=arguments.gpu_memory_fraction,
        encodec_memory_fraction=arguments.encodec_memory_fraction,
        checkpoint_path=arguments.checkpoint,
        force=arguments.force,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except Exception as error:
        print(f"Falha no pipeline de embeddings: {error}", file=sys.stderr)
        raise SystemExit(1) from None
