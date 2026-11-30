"""Generic classification orchestration for cached foundation embeddings.

BirdNET and Perch share the original experimental protocols and are processed
in deterministic order while retaining separate result files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from codeco.codeco_path import CodecoPath
from codeco.shared import _ordered_models as shared_ordered_models


MODEL_ORDER = ("birdnet", "perch")


@dataclass(frozen=True)
class ClassificationRun:
    datasets: tuple[str, ...] | None
    head: str
    seed: int
    checkpoint_path: Path | None
    force: bool
    early_stopping: bool
    plot_training_curves: bool
    embeddings_indices: dict[str, Path]
    artifact_directory: Path | None


@dataclass(frozen=True)
class ClassificationBackend:
    name: str
    run: Callable[[ClassificationRun], list[Path]]
    migrated: bool


def _run_birdnet(arguments: ClassificationRun) -> list[Path]:
    from codeco.classify.common import run

    return run(
        datasets=arguments.datasets,
        head=arguments.head,
        seed=arguments.seed,
        embeddings_index=arguments.embeddings_indices["birdnet"],
        checkpoint_path=arguments.checkpoint_path,
        force=arguments.force,
        early_stopping=arguments.early_stopping,
        plot_training_curves=arguments.plot_training_curves,
        foundation_model="birdnet",
        artifact_directory=arguments.artifact_directory,
    )


def _run_perch(arguments: ClassificationRun) -> list[Path]:
    from codeco.classify.common import run

    return run(
        datasets=arguments.datasets,
        head=arguments.head,
        seed=arguments.seed,
        embeddings_index=arguments.embeddings_indices["perch"],
        checkpoint_path=arguments.checkpoint_path,
        force=arguments.force,
        early_stopping=arguments.early_stopping,
        plot_training_curves=arguments.plot_training_curves,
        foundation_model="perch",
        artifact_directory=arguments.artifact_directory,
    )


CLASSIFICATION_HEADS_FILE_NAME = "classification_heads.json"
VALID_HEADS = ("linear", "mlp")


def classification_heads() -> tuple[str, ...]:
    """Heads trained by the pipeline, read from ``config/classification_heads.json``."""
    import json

    path = CodecoPath.discover().config / CLASSIFICATION_HEADS_FILE_NAME
    heads = tuple(json.loads(path.read_text(encoding="utf-8"))["classification"]["heads"])
    invalid = sorted(set(heads) - set(VALID_HEADS))
    if not heads or invalid or len(set(heads)) != len(heads):
        raise ValueError(f"Cabecas de classificacao invalidas em {path}: {list(heads)}")
    return heads


BACKENDS = {
    "birdnet": ClassificationBackend("birdnet", _run_birdnet, migrated=True),
    "perch": ClassificationBackend("perch", _run_perch, migrated=True),
}


def _ordered_models(models: Sequence[str] | None) -> tuple[str, ...]:
    return shared_ordered_models(models, MODEL_ORDER, BACKENDS)


def run(
    models: Sequence[str] | None = None,
    datasets: Sequence[str] | None = None,
    head: str = "mlp",
    seed: int = 42,
    embeddings_index: Path | None = None,
    checkpoint_path: Path | None = None,
    force: bool = False,
    early_stopping: bool = True,
    plot_training_curves: bool = False,
    embeddings_indices: dict[str, Path] | None = None,
) -> list[Path]:
    selected = _ordered_models(models)
    paths = CodecoPath.discover()
    standalone = embeddings_indices is None
    artifact_directory = paths.tests / "classify" if standalone else None
    if artifact_directory is not None:
        artifact_directory.mkdir(parents=True, exist_ok=True)
    if embeddings_indices is not None:
        selected_indices = {
            model: Path(embeddings_indices[model]) for model in selected
        }
    elif embeddings_index is not None:
        selected_indices = {model: embeddings_index for model in selected}
    else:
        selected_indices = {
            model: paths.tests / "embeddings" / f"{model}_embeddings.csv"
            for model in selected
        }
    selected_checkpoint = checkpoint_path or (
        artifact_directory / "checkpoints.sqlite3"
        if artifact_directory is not None
        else None
    )
    arguments = ClassificationRun(
        datasets=tuple(datasets) if datasets is not None else None,
        head=head,
        seed=seed,
        checkpoint_path=selected_checkpoint,
        force=force,
        early_stopping=early_stopping,
        plot_training_curves=plot_training_curves,
        embeddings_indices=selected_indices,
        artifact_directory=artifact_directory,
    )
    outputs = []
    for number, model in enumerate(selected, 1):
        backend = BACKENDS[model]
        print("\n" + "=" * 72)
        print(f"CLASSIFICACAO {number}/{len(selected)} | {model.upper()}")
        print("=" * 72)
        outputs.extend(backend.run(arguments))
    return outputs
