"""Parallel, resumable FFmpeg reconstruction and metric evaluation."""

from __future__ import annotations

import argparse
import json
import logging
import platform
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import traceback
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import partial
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import psutil
import soundfile as sf
from tqdm import tqdm

from codeco.metrics import ACOUSTIC_INDICES_VERSION
from codeco.alignment import normalized_cross_correlation_align
from codeco.codeco_path import CodecoPath
from codeco.environment import EnvironmentState, _ffmpeg_installation as _environment_ffmpeg
from codeco.codec_config import codec_config
from codeco.prepare_table import (
    BIT_DEPTH,
    CLIP_SECONDS,
    SAMPLE_RATE,
    BaselineState,
    load_standalone_examples,
)
from codeco.shared import (
    EvaluationTask,
    _baseline_result,
    _build_tasks as build_evaluation_tasks,
    _load_task_clip,
    MAX_LAG,
    _clear_checkpoint_run,
    _export_csv,
    _prepare_checkpoint,
    configure_logging,
    log_header,
    log_section,
    _connect_checkpoint,
    _physical_cores,
    _resource_snapshot,
    _select_clips,
    _sha256_json,
    _utc_now,
)


PHASE = "ffmpeg_metrics"
IMPLEMENTATION_VERSION = "1"
CHECKPOINT_SIZE = 64
MAX_ATTEMPTS = 3
DEFAULT_MAX_CLIPS_PER_DATASET = 300
DEFAULT_SEED = 42
LOGGER = logging.getLogger("codeco.ffmpeg")


@dataclass(frozen=True)
class CodecCondition:
    codec: str
    setting: str
    extension: str
    encoder_arguments: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class FFmpegTask(EvaluationTask):
    extension: str
    encoder_arguments: tuple[str, ...]
    ffmpeg: str


def _conditions() -> tuple[CodecCondition, ...]:
    config = codec_config()
    rows = [CodecCondition("baseline", "orig", "", ())]
    for level in config["flac"]["compression_levels"]:
        rows.append(CodecCondition("flac", f"compression_level={level}", "flac", ("-c:a", "flac", "-compression_level", str(level))))
    for codec, encoder, extension in (("mp3", "libmp3lame", "mp3"), ("aac", "aac", "m4a"), ("opus", "libopus", "opus"), ("lc3", "liblc3", "lc3")):
        for bitrate in config[codec]["bitrates_kbps"]:
            arguments = ["-c:a", encoder]
            if codec == "aac":
                arguments += ["-profile:a", config[codec]["profile"]]
            arguments += ["-b:a", f"{bitrate}k"]
            if codec == "opus":
                arguments += ["-vbr", "on" if config[codec]["vbr"] else "off", "-application", config[codec]["application"]]
            if codec == "lc3":
                arguments += ["-frame_duration", str(config[codec]["frame_duration_ms"]), "-high_resolution", "1" if config[codec]["high_resolution"] else "0"]
            rows.append(CodecCondition(codec, f"bitrate_kbps={bitrate}", extension, tuple(arguments)))
    return tuple(rows)


CONDITIONS = _conditions()


def _configure_logging(paths: CodecoPath, log_path: Path | None = None) -> Path:
    return configure_logging(LOGGER, log_path or paths.logs / "ffmpeg.log")


_header = partial(log_header, LOGGER, "COMPRESSAO FFmpeg + RECONSTRUCAO + METRICAS")


_section = partial(log_section, LOGGER)


def _ffmpeg_installation() -> tuple[Path, Path, str]:
    installation = _environment_ffmpeg(platform.system())
    versions = (
        f"system={installation.version}; lc3={installation.lc3_version}"
    )
    return installation.executable, installation.lc3_executable, versions


def _run_ffmpeg(command: list[str]) -> None:
    process = subprocess.run(command, capture_output=True, text=True)
    if process.returncode:
        detail = process.stderr.strip() or process.stdout.strip() or f"codigo {process.returncode}"
        raise RuntimeError(f"FFmpeg falhou: {detail}")


def _evaluate_task(task: FFmpegTask) -> dict[str, object]:
    from codeco.metrics import reconstruction_metrics

    reference = _load_task_clip(task)
    if task.codec == "baseline":
        return _baseline_result(task, reference)

    with tempfile.TemporaryDirectory(prefix="codeco-ffmpeg-task-") as directory:
        temporary = Path(directory)
        source = temporary / "source.wav"
        encoded = temporary / f"encoded.{task.extension}"
        decoded_path = temporary / "decoded.wav"
        sf.write(source, reference, SAMPLE_RATE, subtype="PCM_16")
        _run_ffmpeg(
            [
                task.ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(source),
                "-ac", "1", "-ar", str(SAMPLE_RATE), *task.encoder_arguments,
                str(encoded),
            ]
        )
        encoded_bytes = encoded.stat().st_size
        _run_ffmpeg(
            [
                task.ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(encoded),
                "-ar", str(SAMPLE_RATE), "-ac", "1", "-f", "wav", str(decoded_path),
            ]
        )
        decoded, _ = sf.read(decoded_path, dtype="float32", always_2d=False)
    if decoded.ndim > 1:
        decoded = decoded.mean(axis=1)
    from codeco.metrics import reconstruction_metrics

    raw = decoded[: len(reference)]
    if len(raw) < len(reference):
        raw = np.pad(raw, (0, len(reference) - len(raw)))
    raw_metrics = reconstruction_metrics(reference, raw)
    alignment = normalized_cross_correlation_align(reference, decoded, MAX_LAG)
    aligned, lag = alignment.audio, alignment.lag_samples
    return {
        "dataset": task.dataset,
        "clip_id": task.clip_id,
        "codec": task.codec,
        "setting": task.setting,
        "nbytes": encoded_bytes,
        "bitrate_kbps": encoded_bytes * 8 / CLIP_SECONDS / 1000,
        "compression_ratio": (reference.size * BIT_DEPTH // 8) / encoded_bytes,
        "lag": lag,
        "lag_samples": lag,
        "lag_seconds": lag / SAMPLE_RATE,
        "alignment_score": alignment.score,
        "raw_snr_db": raw_metrics["snr_db"],
        "raw_mel_rmse_db": raw_metrics["mel_rmse_db"],
        **reconstruction_metrics(reference, aligned),
    }


def _build_tasks(
    clips: pd.DataFrame,
    ffmpeg: Path,
    lc3_ffmpeg: Path,
) -> list[FFmpegTask]:
    return build_evaluation_tasks(
        clips,
        CONDITIONS,
        FFmpegTask,
        lambda condition: {
            "extension": condition.extension,
            "encoder_arguments": condition.encoder_arguments,
            "ffmpeg": str(lc3_ffmpeg if condition.codec == "lc3" else ffmpeg),
        },
    )


def _mark_running(
    connection: sqlite3.Connection,
    fingerprint: str,
    in_flight: Iterable[tuple[FFmpegTask, int]],
) -> None:
    now = _utc_now()
    with connection:
        connection.executemany(
            """UPDATE tasks SET status = 'running', attempts = ?, updated_at = ?
               WHERE phase = ? AND fingerprint = ? AND dataset = ? AND clip_id = ? AND codec = ? AND setting = ?""",
            [(attempt, now, PHASE, fingerprint, *task.key) for task, attempt in in_flight],
        )


def _checkpoint_results(
    connection: sqlite3.Connection,
    fingerprint: str,
    completed: Sequence[tuple[FFmpegTask, int, dict[str, object]]],
    in_flight: Iterable[tuple[FFmpegTask, int]],
) -> int:
    now = _utc_now()
    with connection:
        connection.executemany(
            """UPDATE tasks SET status = 'completed', attempts = ?, result_json = ?, error = NULL, updated_at = ?
               WHERE phase = ? AND fingerprint = ? AND dataset = ? AND clip_id = ? AND codec = ? AND setting = ?""",
            [
                (
                    attempt,
                    json.dumps(result, ensure_ascii=False, sort_keys=True),
                    now,
                    PHASE,
                    fingerprint,
                    *task.key,
                )
                for task, attempt, result in completed
            ],
        )
        connection.executemany(
            """UPDATE tasks SET status = 'running', attempts = ?, updated_at = ?
               WHERE phase = ? AND fingerprint = ? AND dataset = ? AND clip_id = ? AND codec = ? AND setting = ?
                 AND status != 'completed'""",
            [(attempt, now, PHASE, fingerprint, *task.key) for task, attempt in in_flight],
        )
        count = connection.execute(
            """SELECT COUNT(*) FROM tasks
               WHERE phase = ? AND fingerprint = ? AND status = 'completed'""",
            (PHASE, fingerprint),
        ).fetchone()[0]
        connection.execute(
            """UPDATE runs SET completed_tasks = ?, updated_at = ?
               WHERE phase = ? AND fingerprint = ?""",
            (count, now, PHASE, fingerprint),
        )
    return int(count)


def _checkpoint_failure(
    connection: sqlite3.Connection,
    fingerprint: str,
    task: FFmpegTask,
    attempts: int,
    error: str,
) -> None:
    now = _utc_now()
    with connection:
        connection.execute(
            """UPDATE tasks SET status = 'failed', attempts = ?, error = ?, updated_at = ?
               WHERE phase = ? AND fingerprint = ? AND dataset = ? AND clip_id = ? AND codec = ? AND setting = ?""",
            (attempts, error, now, PHASE, fingerprint, *task.key),
        )
        connection.execute(
            """UPDATE runs SET status = 'failed', updated_at = ?
               WHERE phase = ? AND fingerprint = ?""",
            (now, PHASE, fingerprint),
        )


def _run_pool(
    connection: sqlite3.Connection,
    fingerprint: str,
    tasks: Sequence[FFmpegTask],
    completed_keys: set[tuple[str, str, str, str]],
    attempts_by_key: dict[tuple[str, str, str, str], int],
    workers: int,
) -> int:
    pending = deque(task for task in tasks if task.key not in completed_keys)
    total = len(tasks)
    checkpoint_buffer: list[tuple[FFmpegTask, int, dict[str, object]]] = []
    psutil.cpu_percent(interval=None)
    executor = ProcessPoolExecutor(max_workers=workers)
    in_flight: dict[object, tuple[FFmpegTask, int]] = {}

    def submit(task: FFmpegTask) -> None:
        attempt = attempts_by_key.get(task.key, 0) + 1
        attempts_by_key[task.key] = attempt
        in_flight[executor.submit(_evaluate_task, task)] = (task, attempt)

    try:
        while pending and len(in_flight) < CHECKPOINT_SIZE:
            submit(pending.popleft())
        _mark_running(connection, fingerprint, in_flight.values())

        with tqdm(
            total=total,
            initial=len(completed_keys),
            desc="FFmpeg + metricas",
            unit="tarefa",
            dynamic_ncols=True,
            file=sys.stdout,
        ) as progress:
            while in_flight:
                done, _ = wait(tuple(in_flight), return_when=FIRST_COMPLETED)
                for future in done:
                    task, attempt = in_flight.pop(future)
                    try:
                        result = future.result()
                    except Exception as exc:
                        error = "".join(traceback.format_exception_only(type(exc), exc)).strip()
                        if attempt < MAX_ATTEMPTS:
                            LOGGER.warning(
                                "Falha em %s/%s/%s/%s; tentativa %d/%d: %s",
                                task.dataset,
                                task.clip_id,
                                task.codec.upper(),
                                task.setting,
                                attempt,
                                MAX_ATTEMPTS,
                                error,
                            )
                            submit(task)
                            continue
                        if checkpoint_buffer:
                            _checkpoint_results(
                                connection,
                                fingerprint,
                                checkpoint_buffer,
                                in_flight.values(),
                            )
                            checkpoint_buffer.clear()
                        _checkpoint_failure(connection, fingerprint, task, attempt, error)
                        raise RuntimeError(
                            f"Tarefa {task.key} falhou apos {MAX_ATTEMPTS} tentativas: {error}"
                        ) from exc

                    checkpoint_buffer.append((task, attempt, result))
                    progress.update(1)
                    if pending:
                        submit(pending.popleft())

                while len(checkpoint_buffer) >= CHECKPOINT_SIZE:
                    block = checkpoint_buffer[:CHECKPOINT_SIZE]
                    del checkpoint_buffer[:CHECKPOINT_SIZE]
                    completed_count = _checkpoint_results(
                        connection,
                        fingerprint,
                        block,
                        in_flight.values(),
                    )
                    cpu_percent, rss_gib = _resource_snapshot()
                    elapsed = max(progress.format_dict.get("elapsed", 0.0), 1e-9)
                    rate = max((completed_count - len(completed_keys)) / elapsed, 1e-9)
                    eta = (total - completed_count) / rate
                    LOGGER.info(
                        "Checkpoint: %d/%d (%.1f%%); fila ativa: %d; CPU: %.1f%%; RSS agregado: %.2f GiB; ETA: %.1f min.",
                        completed_count,
                        total,
                        completed_count * 100 / total,
                        len(in_flight),
                        cpu_percent,
                        rss_gib,
                        eta / 60,
                    )

            if checkpoint_buffer:
                completed_count = _checkpoint_results(
                    connection,
                    fingerprint,
                    checkpoint_buffer,
                    (),
                )
                LOGGER.info("Checkpoint final: %d/%d tarefas.", completed_count, total)
    finally:
        for future in in_flight:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)

    return total


def run(
    baseline: BaselineState,
    datasets: Sequence[str] | None = None,
    max_clips_per_dataset: int | None = DEFAULT_MAX_CLIPS_PER_DATASET,
    seed: int = DEFAULT_SEED,
    split: str | None = None,
    checkpoint_path: Path | None = None,
    output_path: Path | None = None,
    log_path: Path | None = None,
    force: bool = False,
    environment: EnvironmentState | None = None,
) -> Path:
    paths = CodecoPath.discover()
    checkpoint = checkpoint_path or paths.cache / "checkpoints.sqlite3"
    output = output_path or paths.tables / "ffmpeg_metrics.csv"
    log_file = _configure_logging(paths, log_path)
    _header()

    _section("Preparacao da execucao")
    if environment is None:
        ffmpeg, lc3_ffmpeg, ffmpeg_version = _ffmpeg_installation()
    else:
        ffmpeg = environment.system.ffmpeg.executable
        lc3_ffmpeg = environment.system.ffmpeg.lc3_executable
        ffmpeg_version = (
            f"system={environment.system.ffmpeg.version}; "
            f"lc3={environment.system.ffmpeg.lc3_version}"
        )
    workers = _physical_cores()
    clips = _select_clips(
        baseline,
        datasets,
        max_clips_per_dataset,
        seed,
        split,
    )
    tasks = _build_tasks(clips, ffmpeg, lc3_ffmpeg)
    persisted_selection = clips[
        ["dataset", "clip_id", "path", "start", "pcm_file", "pcm_row"]
    ].copy()
    persisted_selection["path"] = persisted_selection["path"].map(
        paths.project_relative
    )
    persisted_selection["pcm_file"] = persisted_selection["pcm_file"].map(
        lambda value: (
            None
            if value is None or pd.isna(value)
            else paths.project_relative(value)
        )
    )
    selection_records = persisted_selection.to_dict("records")
    selection_sha256 = _sha256_json(selection_records)
    metadata = {
        "implementation_version": IMPLEMENTATION_VERSION,
        "manifest_sha256": baseline.manifest_sha256,
        "selection_sha256": selection_sha256,
        "datasets": list(dict.fromkeys(clips["dataset"].astype(str))),
        "split": split,
        "max_clips_per_dataset": max_clips_per_dataset,
        "seed": seed,
        "conditions": [asdict(condition) for condition in CONDITIONS],
        "protocol": {
            "sample_rate": SAMPLE_RATE,
            "clip_seconds": CLIP_SECONDS,
            "bit_depth": BIT_DEPTH,
            "max_lag": MAX_LAG,
        },
        "pcm_cache": {
            "enabled": baseline.pcm_index is not None,
            "index_sha256": _sha256_json(
                [
                    {
                        "dataset": str(row.dataset),
                        "clip_id": str(row.clip_id),
                        "pcm_file": Path(str(row.pcm_file)).name,
                        "pcm_row": int(row.pcm_row),
                    }
                    for row in clips.itertuples(index=False)
                    if row.pcm_file is not None and not pd.isna(row.pcm_file)
                ]
            ),
        },
        "acoustic_indices_version": ACOUSTIC_INDICES_VERSION,
        "ffmpeg": str(ffmpeg),
        "ffmpeg_version": ffmpeg_version,
    }
    fingerprint = _sha256_json(metadata)
    dataset_counts = clips.groupby("dataset", sort=False).size().to_dict()
    LOGGER.info("Log: %s", log_file)
    LOGGER.info("Checkpoint: %s", checkpoint)
    LOGGER.info("Resultado CSV: %s", output)
    LOGGER.info("FFmpeg: %s", ffmpeg_version)
    LOGGER.info(
        "Entrada PCM: %s",
        baseline.pcm_cache_dir if baseline.pcm_index is not None else "carregamento autonomo",
    )
    LOGGER.info("Fingerprint: %s", fingerprint)
    LOGGER.info(
        "Clipes: %s",
        ", ".join(f"{name}={count}" for name, count in dataset_counts.items()),
    )
    LOGGER.info("Condicoes: 1 baseline + 14 FFmpeg; tarefas: %d", len(tasks))
    LOGGER.info("Nucleos fisicos: %d; processos persistentes: %d", workers, workers)
    LOGGER.info("Janela da fila: %d; checkpoint: %d resultados; tentativas: %d", CHECKPOINT_SIZE, CHECKPOINT_SIZE, MAX_ATTEMPTS)

    connection = _connect_checkpoint(checkpoint)
    started = time.perf_counter()
    try:
        if force:
            tasks_deleted, runs_deleted = _clear_checkpoint_run(
                connection,
                PHASE,
                fingerprint,
            )
            LOGGER.warning(
                "--force: checkpoint atual removido (%d execucao; %d tarefas). "
                "Outros fingerprints foram preservados.",
                runs_deleted,
                tasks_deleted,
            )
        completed, attempts = _prepare_checkpoint(connection, PHASE, fingerprint, metadata, tasks)
        _section("Processamento")
        LOGGER.info("Retomada: %d concluidas; %d pendentes.", len(completed), len(tasks) - len(completed))
        if len(completed) < len(tasks):
            _run_pool(connection, fingerprint, tasks, completed, attempts, workers)
        rows = _export_csv(connection, PHASE, fingerprint, output)
        if rows != len(tasks):
            raise RuntimeError(
                f"Exportacao incompleta: {rows} de {len(tasks)} resultados concluidos."
            )
        now = _utc_now()
        with connection:
            connection.execute(
                """UPDATE runs SET status = 'completed', completed_tasks = ?, updated_at = ?
                   WHERE phase = ? AND fingerprint = ?""",
                (rows, now, PHASE, fingerprint),
            )
    finally:
        connection.close()

    _section("Execucao concluida")
    LOGGER.info("Resultados: %d linhas em %s", rows, output)
    LOGGER.info("Tempo total: %.1f s", time.perf_counter() - started)
    return output


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Executa baseline e codecs FFmpeg com pool persistente e checkpoint SQLite."
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Executa o fluxo de teste em data/tests/ffmpeg; as demais opcoes valem apenas com --test.",
    )
    parser.add_argument("--datasets", nargs="+", help="Datasets selecionados; padrao: todos.")
    parser.add_argument(
        "--max-clips-per-dataset",
        type=int,
        default=0,
        help="Limite por dataset (exemplo autonomo: todos; use 0 para todos).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recalcula a execucao atual, preservando outros fingerprints no checkpoint.",
    )
    parser.add_argument("--checkpoint-path", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output-path", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--log-path", type=Path, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.max_clips_per_dataset < 0:
        parser.error("--max-clips-per-dataset deve ser maior ou igual a zero.")
    if arguments.max_clips_per_dataset == 0:
        arguments.max_clips_per_dataset = None
    return arguments


def main() -> None:
    arguments = _parse_arguments()
    if not arguments.test:
        from codeco.codec_config import codec_evaluation_config
        from codeco.prepare_table import load_baseline

        evaluation = codec_evaluation_config()
        run(
            baseline=load_baseline(),
            max_clips_per_dataset=evaluation["max_clips_per_dataset"],
            seed=int(evaluation["seed"]),
            split=evaluation["split"],
        )
        return
    paths = CodecoPath.discover()
    test_directory = paths.tests / "ffmpeg"
    baseline = load_standalone_examples()
    run(
        baseline=baseline,
        datasets=arguments.datasets,
        max_clips_per_dataset=arguments.max_clips_per_dataset,
        seed=arguments.seed,
        checkpoint_path=(
            arguments.checkpoint_path
            or test_directory / "checkpoints.sqlite3"
        ),
        output_path=(
            arguments.output_path or test_directory / "results.csv"
        ),
        log_path=(
            arguments.log_path or test_directory / "execution.log"
        ),
        force=arguments.force,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        LOGGER.error("Execucao interrompida pelo usuario.")
        raise SystemExit(130) from None
    except Exception:
        LOGGER.exception("Falha na fase FFmpeg.")
        raise SystemExit(1) from None
