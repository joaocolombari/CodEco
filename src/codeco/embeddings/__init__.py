"""Generic foundation-model embedding pipeline.

This module is the stable orchestration entry point for the BirdNET and Perch
embedding backends.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from codeco.codeco_path import CodecoPath
from codeco.environment import EnvironmentState, configure_model_environment
from codeco.prepare_table import BaselineState, load_standalone_examples
from codeco.shared import _ordered_models as shared_ordered_models


MODEL_ORDER = ("birdnet", "perch")


@dataclass(frozen=True)
class EmbeddingRun:
    """Arguments shared by foundation-model embedding backends."""

    datasets: tuple[str, ...] | None
    codecs: tuple[str, ...] | None
    max_clips_per_dataset: int | None
    seed: int
    batch_size: int
    max_batch_size: int
    gpu_memory_fraction: float
    encodec_memory_fraction: float
    checkpoint_path: Path | None
    force: bool
    baseline: BaselineState
    environment: EnvironmentState | None
    artifact_directory: Path | None


@dataclass(frozen=True)
class EmbeddingBackend:
    name: str
    run: Callable[[EmbeddingRun], Path]
    migrated: bool


def _run_birdnet(arguments: EmbeddingRun) -> Path:
    from codeco.embeddings.birdnet import run

    return run(
        baseline=arguments.baseline,
        environment=arguments.environment,
        datasets=arguments.datasets,
        codecs=arguments.codecs,
        max_clips_per_dataset=arguments.max_clips_per_dataset,
        seed=arguments.seed,
        batch_size=arguments.batch_size,
        max_batch_size=arguments.max_batch_size,
        gpu_memory_fraction=arguments.gpu_memory_fraction,
        encodec_memory_fraction=arguments.encodec_memory_fraction,
        checkpoint_path=arguments.checkpoint_path,
        force=arguments.force,
        artifact_directory=arguments.artifact_directory,
    )


def _run_perch(arguments: EmbeddingRun) -> Path:
    from codeco.embeddings.perch import run

    return run(arguments)


BACKENDS = {
    "birdnet": EmbeddingBackend("birdnet", _run_birdnet, migrated=True),
    "perch": EmbeddingBackend("perch", _run_perch, migrated=True),
}


def _ordered_models(models: Sequence[str] | None) -> tuple[str, ...]:
    return shared_ordered_models(models, MODEL_ORDER, BACKENDS)


def run(
    models: Sequence[str] | None = None,
    datasets: Sequence[str] | None = None,
    codecs: Sequence[str] | None = None,
    max_clips_per_dataset: int | None = None,
    seed: int = 42,
    batch_size: int = 32,
    max_batch_size: int = 512,
    gpu_memory_fraction: float = 0.85,
    encodec_memory_fraction: float = 0.8,
    checkpoint_path: Path | None = None,
    force: bool = False,
    baseline: BaselineState | None = None,
    environment: EnvironmentState | None = None,
) -> list[Path]:
    configure_model_environment(CodecoPath.discover())
    selected = _ordered_models(models)
    standalone = baseline is None
    selected_baseline = baseline or load_standalone_examples()
    paths = CodecoPath.discover()
    artifact_directory = paths.tests / "embeddings" if standalone else None
    if artifact_directory is not None:
        artifact_directory.mkdir(parents=True, exist_ok=True)
    selected_checkpoint = checkpoint_path or (
        artifact_directory / "checkpoints.sqlite3"
        if artifact_directory is not None
        else None
    )
    arguments = EmbeddingRun(
        datasets=tuple(datasets) if datasets is not None else None,
        codecs=tuple(codecs) if codecs is not None else None,
        max_clips_per_dataset=max_clips_per_dataset,
        seed=seed,
        batch_size=batch_size,
        max_batch_size=max_batch_size,
        gpu_memory_fraction=gpu_memory_fraction,
        encodec_memory_fraction=encodec_memory_fraction,
        checkpoint_path=selected_checkpoint,
        force=force,
        baseline=selected_baseline,
        environment=environment,
        artifact_directory=artifact_directory,
    )
    outputs = []
    for number, model in enumerate(selected, 1):
        backend = BACKENDS[model]
        print("\n" + "=" * 72)
        print(f"EMBEDDINGS {number}/{len(selected)} | {model.upper()}")
        print("=" * 72)
        outputs.append(backend.run(arguments))
    return outputs
