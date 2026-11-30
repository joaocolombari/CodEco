"""Helpers that are identical across pipeline stages."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable, Sequence

import numpy as np
import pandas as pd
import psutil
import soundfile as sf
from tqdm import tqdm

from codeco.alignment import normalized_cross_correlation_align
from codeco.protocol import PROTOCOL

if TYPE_CHECKING:
    from codeco.prepare_table import BaselineState


# Same derivation as codeco.prepare_table, which imports this module.
SAMPLE_RATE = PROTOCOL.sample_rate_hz
CLIP_SECONDS = PROTOCOL.window_seconds
BIT_DEPTH = PROTOCOL.bit_depth
CLIP_SAMPLES = round(SAMPLE_RATE * CLIP_SECONDS)
MAX_LAG = 4096
RESULT_COLUMNS = (
    "dataset", "clip_id", "codec", "setting", "nbytes", "bitrate_kbps",
    "compression_ratio", "lag", "lag_samples", "lag_seconds", "alignment_score",
    "snr_db", "mel_mae_db", "mel_rmse_db", "raw_snr_db", "raw_mel_rmse_db",
    "mel_ssim", "mel_cosine", "idx_ACI", "idx_ADI", "idx_AEI", "idx_Ht",
    "idx_Hf", "idx_H", "idx_BIO_2_24", "idx_BIO_2_8", "idx_NDSI_CLASSIC",
    "idx_NDSI_EXTENDED",
)


class TqdmLoggingHandler(logging.StreamHandler):
    """Write log records without corrupting active progress bars."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            tqdm.write(self.format(record), file=self.stream)
        except Exception:
            self.handleError(record)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_json(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _physical_cores() -> int:
    return max(1, psutil.cpu_count(logical=False) or 1)


def _select_clips(
    baseline: BaselineState,
    datasets: Sequence[str] | None,
    max_per_dataset: int | None,
    seed: int,
    split: str | None = None,
) -> pd.DataFrame:
    table = baseline.table.to_pandas()
    if datasets is not None:
        table = table[table["dataset"].isin(datasets)].copy()
    if split is not None:
        table = table[table["split"] == split].copy()
    selected = table[table["audio_available"].astype(bool)].copy()
    if selected.empty:
        raise ValueError("Nenhum clipe disponivel.")
    groups = []
    for _, group in selected.groupby("dataset", sort=False):
        if max_per_dataset is not None and len(group) > max_per_dataset:
            group = group.sample(max_per_dataset, random_state=seed)
        groups.append(group.sort_values("clip_id"))
    result = pd.concat(groups, ignore_index=True)
    if baseline.pcm_index is None:
        result["pcm_file"] = None
        result["pcm_row"] = None
        return result
    if baseline.pcm_cache_dir is None:
        raise RuntimeError("Baseline possui indice PCM, mas nao possui diretorio do cache.")

    pcm_index = baseline.pcm_index.to_pandas()[
        ["dataset", "clip_id", "pcm_file", "pcm_row"]
    ].copy()
    if pcm_index.duplicated(["dataset", "clip_id"]).any():
        raise RuntimeError("Indice PCM possui chaves dataset/clip_id duplicadas.")
    pcm_index["pcm_file"] = pcm_index["pcm_file"].map(
        lambda value: str(baseline.pcm_cache_dir / str(value))
    )
    result = result.merge(
        pcm_index,
        on=["dataset", "clip_id"],
        how="left",
        sort=False,
        validate="one_to_one",
    )
    missing = result["pcm_file"].isna() | result["pcm_row"].isna()
    if missing.any():
        preview = ", ".join(
            f"{row.dataset}/{row.clip_id}"
            for row in result.loc[missing, ["dataset", "clip_id"]]
            .head(10)
            .itertuples(index=False)
        )
        raise RuntimeError(
            f"{int(missing.sum())} clipes selecionados nao constam no cache PCM: {preview}"
        )
    result["pcm_row"] = result["pcm_row"].astype(int)
    return result


def _connect_checkpoint(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=60.0)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA busy_timeout=60000")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS runs (
            phase TEXT NOT NULL,
            fingerprint TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            status TEXT NOT NULL,
            total_tasks INTEGER NOT NULL,
            completed_tasks INTEGER NOT NULL DEFAULT 0,
            metadata_json TEXT NOT NULL,
            PRIMARY KEY (phase, fingerprint)
        );
        CREATE TABLE IF NOT EXISTS tasks (
            phase TEXT NOT NULL,
            fingerprint TEXT NOT NULL,
            ordinal INTEGER NOT NULL,
            dataset TEXT NOT NULL,
            clip_id TEXT NOT NULL,
            codec TEXT NOT NULL,
            setting TEXT NOT NULL,
            status TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            result_json TEXT,
            error TEXT,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (phase, fingerprint, dataset, clip_id, codec, setting),
            FOREIGN KEY (phase, fingerprint) REFERENCES runs (phase, fingerprint)
        );
        CREATE INDEX IF NOT EXISTS idx_tasks_run_status
            ON tasks (phase, fingerprint, status, ordinal);
        """
    )
    return connection


def _resource_snapshot() -> tuple[float, float]:
    process = psutil.Process()
    rss = process.memory_info().rss
    for child in process.children(recursive=True):
        try:
            rss += child.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return psutil.cpu_percent(interval=None), rss / 1024**3


def configure_logging(logger: logging.Logger, log_file: Path) -> Path:
    """Attach the terminal and file handlers once; later calls keep the first file."""
    if logger.handlers:
        return log_file
    logger.setLevel(logging.INFO)
    logger.propagate = False
    terminal = TqdmLoggingHandler(sys.stdout)
    terminal.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(terminal)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(file_handler)
    return log_file


def log_header(logger: logging.Logger, title: str) -> None:
    line = "=" * 72
    command = subprocess.list2cmdline(
        [sys.executable, str(Path(sys.argv[0]).resolve()), *sys.argv[1:]]
    )
    logger.info("\n%s\n%s\n[CMD]   %s\n%s", line, title, command, line)


def log_section(logger: logging.Logger, title: str) -> None:
    logger.info("\n%s\n%s", title, "-" * 72)


def _ordered_models(
    models: Sequence[str] | None,
    order: Sequence[str],
    available: Iterable[str],
) -> tuple[str, ...]:
    requested = set(models or order)
    unknown = requested.difference(available)
    if unknown:
        raise ValueError(f"Modelos desconhecidos: {', '.join(sorted(unknown))}")
    return tuple(model for model in order if model in requested)


def _load_clip(path: str, start: float) -> np.ndarray:
    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio nao encontrado: {audio_path}")
    info = sf.info(str(audio_path))
    start_frame = round(start * info.samplerate)
    frames = round(CLIP_SECONDS * info.samplerate)
    audio, _ = sf.read(
        audio_path,
        start=start_frame,
        frames=frames,
        dtype="float32",
        always_2d=False,
    )
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if info.samplerate != SAMPLE_RATE:
        import soxr

        audio = soxr.resample(audio, info.samplerate, SAMPLE_RATE, quality="HQ")
    if len(audio) != CLIP_SAMPLES:
        raise ValueError(
            f"Esperadas {CLIP_SAMPLES} amostras; recebidas {len(audio)} de {audio_path}."
        )
    audio = np.round(np.clip(audio, -1.0, 1.0) * 32767.0) / 32768.0
    return audio.astype(np.float32)


def _align_to_reference(reference: np.ndarray, decoded: np.ndarray) -> tuple[np.ndarray, int]:
    """Compatibility wrapper around the signed normalized implementation."""
    result = normalized_cross_correlation_align(reference, decoded, MAX_LAG)
    return result.audio, result.lag_samples


def _prepare_checkpoint(
    connection: sqlite3.Connection,
    phase: str,
    fingerprint: str,
    metadata: dict[str, object],
    tasks: Sequence,
) -> tuple[set[tuple[str, str, str, str]], dict[tuple[str, str, str, str], int]]:
    now = _utc_now()
    metadata_json = json.dumps(metadata, ensure_ascii=False, sort_keys=True)
    with connection:
        connection.execute(
            """INSERT OR IGNORE INTO runs
               (phase, fingerprint, created_at, updated_at, status, total_tasks, completed_tasks, metadata_json)
               VALUES (?, ?, ?, ?, 'pending', ?, 0, ?)""",
            (phase, fingerprint, now, now, len(tasks), metadata_json),
        )
        observed = connection.execute(
            "SELECT total_tasks FROM runs WHERE phase = ? AND fingerprint = ?",
            (phase, fingerprint),
        ).fetchone()
        if observed is None or observed[0] != len(tasks):
            raise RuntimeError("Checkpoint incompativel com a lista de tarefas atual.")
        connection.executemany(
            """INSERT OR IGNORE INTO tasks
               (phase, fingerprint, ordinal, dataset, clip_id, codec, setting, status, attempts, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', 0, ?)""",
            [
                (phase, fingerprint, task.ordinal, *task.key, now)
                for task in tasks
            ],
        )
        connection.execute(
            """UPDATE tasks SET status = 'pending', error = NULL, attempts = 0, updated_at = ?
               WHERE phase = ? AND fingerprint = ? AND status = 'failed'""",
            (now, phase, fingerprint),
        )
        connection.execute(
            """UPDATE tasks SET status = 'pending', updated_at = ?
               WHERE phase = ? AND fingerprint = ? AND status = 'running'""",
            (now, phase, fingerprint),
        )
        connection.execute(
            "UPDATE runs SET status = 'running', updated_at = ?, metadata_json = ? WHERE phase = ? AND fingerprint = ?",
            (now, metadata_json, phase, fingerprint),
        )
    rows = connection.execute(
        """SELECT dataset, clip_id, codec, setting, status, attempts
           FROM tasks WHERE phase = ? AND fingerprint = ?""",
        (phase, fingerprint),
    ).fetchall()
    completed = {tuple(row[:4]) for row in rows if row[4] == "completed"}
    attempts = {tuple(row[:4]): int(row[5]) for row in rows}
    return completed, attempts


def _clear_checkpoint_run(
    connection: sqlite3.Connection,
    phase: str,
    fingerprint: str,
) -> tuple[int, int]:
    """Delete only the current run of ``phase``, preserving every other fingerprint."""
    with connection:
        tasks_deleted = connection.execute(
            "DELETE FROM tasks WHERE phase = ? AND fingerprint = ?",
            (phase, fingerprint),
        ).rowcount
        runs_deleted = connection.execute(
            "DELETE FROM runs WHERE phase = ? AND fingerprint = ?",
            (phase, fingerprint),
        ).rowcount
    return tasks_deleted, runs_deleted


def _export_csv(
    connection: sqlite3.Connection,
    phase: str,
    fingerprint: str,
    output: Path,
) -> int:
    rows = connection.execute(
        """SELECT result_json FROM tasks
           WHERE phase = ? AND fingerprint = ? AND status = 'completed'
           ORDER BY ordinal""",
        (phase, fingerprint),
    ).fetchall()
    records = [json.loads(row[0]) for row in rows]
    table = pd.DataFrame.from_records(records, columns=RESULT_COLUMNS)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        table.to_csv(temporary_path, index=False)
        os.replace(temporary_path, output)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return len(table)


@dataclass(frozen=True, kw_only=True)
class EvaluationTask:
    """Fields shared by the FFmpeg and EnCodec evaluation tasks.

    Each phase subclasses it with its codec-specific fields; every task is
    built by keyword, so the keyword-only fields keep construction unchanged.
    """

    ordinal: int
    dataset: str
    clip_id: str
    path: str
    start: float
    codec: str
    setting: str
    pcm_file: str | None = None
    pcm_row: int | None = None

    @property
    def key(self) -> tuple[str, str, str, str]:
        return self.dataset, self.clip_id, self.codec, self.setting


def _build_tasks(
    clips: pd.DataFrame,
    conditions: Sequence,
    task_type: type[EvaluationTask],
    codec_fields: Callable[[object], dict[str, object]],
) -> list[EvaluationTask]:
    """One task per clip and condition, ordered by dataset, condition and clip."""
    tasks = []
    ordinal = 0
    for dataset, dataset_clips in clips.groupby("dataset", sort=False):
        for condition in conditions:
            for row in dataset_clips.itertuples(index=False):
                tasks.append(
                    task_type(
                        ordinal=ordinal,
                        dataset=str(dataset),
                        clip_id=str(row.clip_id),
                        path=str(row.path),
                        start=float(row.start),
                        codec=condition.codec,
                        setting=condition.setting,
                        pcm_file=(
                            None if pd.isna(row.pcm_file) else str(row.pcm_file)
                        ),
                        pcm_row=(
                            None if pd.isna(row.pcm_row) else int(row.pcm_row)
                        ),
                        **codec_fields(condition),
                    )
                )
                ordinal += 1
    return tasks


def _load_task_clip(task: EvaluationTask) -> np.ndarray:
    # Imported here: codeco.prepare_table imports this module.
    from codeco.prepare_table import load_pcm_clip

    if task.pcm_file is None and task.pcm_row is None:
        return _load_clip(task.path, task.start)
    if task.pcm_file is None or task.pcm_row is None:
        raise RuntimeError(
            f"Referencia PCM incompleta para {task.dataset}/{task.clip_id}."
        )
    return load_pcm_clip(task.pcm_file, task.pcm_row)


def _baseline_result(task: EvaluationTask, audio: np.ndarray) -> dict[str, object]:
    # Imported here: codeco.metrics loads librosa and scikit-image.
    from codeco.metrics import acoustic_indices_v1

    return {
        "dataset": task.dataset,
        "clip_id": task.clip_id,
        "codec": task.codec,
        "setting": task.setting,
        "nbytes": audio.size * BIT_DEPTH // 8,
        "bitrate_kbps": audio.size * BIT_DEPTH / CLIP_SECONDS / 1000,
        "compression_ratio": 1.0,
        "lag": 0,
        "lag_samples": 0,
        "lag_seconds": 0.0,
        "alignment_score": 1.0,
        "snr_db": float("inf"),
        "mel_mae_db": 0.0,
        "mel_rmse_db": 0.0,
        "mel_ssim": 1.0,
        "mel_cosine": 1.0,
        "raw_snr_db": float("inf"),
        "raw_mel_rmse_db": 0.0,
        **acoustic_indices_v1(audio),
    }
