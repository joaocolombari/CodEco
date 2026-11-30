"""Streaming, resumable BirdNET 2.4 embedding pipeline.

Reconstructed clips are never retained after their embedding has been written.
Baseline and FFmpeg conditions are produced by a physical-core process pool and
fed through a bounded queue to persistent TensorFlow workers.  ENCODEC uses one
persistent producer per CUDA device and feeds the same embedding queue.
"""

from __future__ import annotations

import json
import logging
import math
import multiprocessing as mp
import os
import queue
import subprocess
import time
import traceback
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import psutil

from codeco.codeco_path import CodecoPath
from codeco.protocol import PROTOCOL
from codeco.environment import EnvironmentState, configure_model_environment
from codeco.prepare_table import BaselineState, load_pcm_clip, load_standalone_examples
from codeco.shared import _utc_now, log_header, log_section
from codeco.embeddings.common import (
    CHECKPOINT_SIZE,
    CONDITIONS,
    EMBEDDING_DIMENSION,
    LOGGER,
    MAX_ATTEMPTS,
    EncodecPool,
    _center_birdnet,
    _completed_indices,
    _configure_cuda_environment,
    _configure_logging,
    _connect_checkpoint,
    _encodec_pool_parameters,
    _process_condition,
    _select_clips,
    _sha256_json,
    _start_encodec_pool,
    _stop_encodec_pool,
    _tensorflow_gpu_count,
    _validate_embedding_values,
    _write_index_csv,
    _write_index_parquet,
    seed_compatible_embeddings,
)


PHASE = "birdnet_embeddings"
IMPLEMENTATION_VERSION = "3"
MODEL_VERSION = "2.4"
CLIP_SECONDS = PROTOCOL.window_seconds
CLIP_SAMPLES = PROTOCOL.window_samples
DEFAULT_BATCH_SIZE = 32
DEFAULT_MAX_BATCH_SIZE = 512
DEFAULT_GPU_MEMORY_FRACTION = 0.85
DEFAULT_ENCODEC_MEMORY_FRACTION = 0.80
DEFAULT_SEED = 42


_header = partial(log_header, LOGGER, "BIRDNET 2.4: EMBEDDINGS EM BATCH")


_section = partial(log_section, LOGGER)


def _gpu_memory_totals() -> dict[int, float]:
    try:
        process = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.total", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return {}
    totals = {}
    for line in process.stdout.splitlines():
        try:
            index, memory = (value.strip() for value in line.split(",", 1))
            totals[int(index)] = float(memory)
        except ValueError:
            continue
    return totals


def _embedding_worker(
    worker_id: int,
    gpu_index: int | None,
    model_path: str,
    sample: np.ndarray,
    initial_batch_size: int,
    max_batch_size: int,
    memory_fraction: float,
    total_memory_mib: float | None,
    input_queue: object,
    output_queue: object,
) -> None:
    if gpu_index is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    try:
        import absl.logging
        import tensorflow as tf

        absl.logging.set_verbosity(absl.logging.ERROR)
        tf.get_logger().setLevel(logging.ERROR)
        physical = tf.config.list_physical_devices("GPU")
        if gpu_index is not None:
            if len(physical) != 1:
                raise RuntimeError(f"Worker {worker_id}: esperada uma GPU; encontradas {len(physical)}.")
            tf.config.experimental.set_memory_growth(physical[0], True)
            device = "/GPU:0"
        else:
            device = "/CPU:0"
        with tf.device(device):
            model = tf.saved_model.load(model_path)
        encode = model.signatures["embeddings"]

        def infer(batch: np.ndarray) -> np.ndarray:
            values = np.stack(
                [_center_birdnet(audio) for audio in np.asarray(batch)], axis=0
            ).astype(np.float32, copy=False)
            with tf.device(device):
                result = encode(inputs=tf.convert_to_tensor(values, dtype=tf.float32))["embeddings"]
            result = result.numpy().astype(np.float32, copy=False)
            if result.shape != (len(values), EMBEDDING_DIMENSION):
                raise RuntimeError(f"Forma inesperada: {result.shape}")
            _validate_embedding_values(
                result,
                context=(
                    f"worker {worker_id} "
                    f"({'CPU' if gpu_index is None else f'GPU {gpu_index}'})"
                ),
            )
            return result

        selected = initial_batch_size
        tuning = []
        if gpu_index is not None:
            candidate = initial_batch_size
            last_success = 0
            while True:
                probe = np.repeat(sample[None, :], candidate, axis=0)
                try:
                    tf.config.experimental.reset_memory_stats(device)
                    started = time.perf_counter()
                    infer(probe)
                    elapsed = time.perf_counter() - started
                    peak = tf.config.experimental.get_memory_info(device)["peak"] / 1024**2
                    last_success = candidate
                    tuning.append((candidate, "ok", peak, elapsed))
                    pressure = peak / total_memory_mib if total_memory_mib else 0.0
                    if candidate >= max_batch_size or pressure >= memory_fraction:
                        break
                    candidate = min(candidate * 2, max_batch_size)
                except tf.errors.ResourceExhaustedError:
                    tuning.append((candidate, "oom", math.nan, math.nan))
                    if last_success:
                        break
                    candidate //= 2
                    if candidate < 1:
                        raise
            selected = last_success
        else:
            infer(sample[None, :])
            tuning.append((selected, "fixed", math.nan, math.nan))
        output_queue.put(
            {
                "kind": "ready",
                "worker_id": worker_id,
                "gpu_index": gpu_index,
                "batch_size": selected,
                "tuning": tuning,
            }
        )

        active_seconds = 0.0
        tasks = 0
        batches = 0
        retries = 0
        current_batch = selected
        while True:
            message = input_queue.get()
            if message is None:
                break
            indices = list(message["indices"])
            audio = np.asarray(message["audio"], dtype=np.float32)
            position = 0
            failures = 0
            while position < len(indices):
                size = min(current_batch, len(indices) - position)
                try:
                    started = time.perf_counter()
                    embeddings = infer(audio[position : position + size])
                    elapsed = time.perf_counter() - started
                except tf.errors.ResourceExhaustedError as error:
                    failures += 1
                    retries += 1
                    if failures >= MAX_ATTEMPTS or current_batch == 1:
                        raise RuntimeError("OOM persistente no BirdNET.") from error
                    current_batch = max(1, current_batch // 2)
                    continue
                output_queue.put(
                    {
                        "kind": "result",
                        "condition_id": message["condition_id"],
                        "indices": indices[position : position + size],
                        "embeddings": embeddings,
                        "worker_id": worker_id,
                    }
                )
                active_seconds += elapsed
                tasks += size
                batches += 1
                position += size
                failures = 0
        peak = None
        if gpu_index is not None:
            peak = tf.config.experimental.get_memory_info(device)["peak"] / 1024**2
        output_queue.put(
            {
                "kind": "stopped",
                "worker_id": worker_id,
                "gpu_index": gpu_index,
                "selected_batch": selected,
                "final_batch": current_batch,
                "tasks": tasks,
                "batches": batches,
                "active_seconds": active_seconds,
                "peak_vram_mib": peak,
                "retries": retries,
            }
        )
    except BaseException as error:
        output_queue.put(
            {
                "kind": "fatal",
                "worker_id": worker_id,
                "gpu_index": gpu_index,
                "error": "".join(traceback.format_exception(type(error), error, error.__traceback__)),
            }
        )


def run(
    datasets: Sequence[str] | None = None,
    codecs: Sequence[str] | None = None,
    max_clips_per_dataset: int | None = None,
    seed: int = DEFAULT_SEED,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    gpu_memory_fraction: float = DEFAULT_GPU_MEMORY_FRACTION,
    encodec_memory_fraction: float = DEFAULT_ENCODEC_MEMORY_FRACTION,
    checkpoint_path: Path | None = None,
    force: bool = False,
    baseline: BaselineState | None = None,
    environment: EnvironmentState | None = None,
    artifact_directory: Path | None = None,
) -> Path:
    from codeco.ffmpeg import _ffmpeg_installation

    paths = CodecoPath.discover()
    configure_model_environment(paths)
    _configure_cuda_environment()
    os.environ.setdefault("MPLCONFIGDIR", str(paths.cache / "matplotlib"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    os.environ["BIRDNET_APP_DATA"] = str(paths.models / "birdnet")
    os.environ["BIRDNET_START_METHOD"] = "spawn"
    selected_artifact_directory = (
        paths.tests / "embeddings"
        if baseline is None and artifact_directory is None
        else artifact_directory
    )
    if selected_artifact_directory is not None:
        selected_artifact_directory.mkdir(parents=True, exist_ok=True)
    log_file = _configure_logging(
        paths,
        (
            selected_artifact_directory / "embeddings.log"
            if selected_artifact_directory is not None
            else None
        ),
    )
    _header()
    checkpoint = checkpoint_path or (
        selected_artifact_directory / "checkpoints.sqlite3"
        if selected_artifact_directory is not None
        else paths.cache / "checkpoints.sqlite3"
    )
    output = (
        selected_artifact_directory / "birdnet_embeddings.csv"
        if selected_artifact_directory is not None
        else paths.tables / "birdnet_embeddings.csv"
    )
    cache_root = (
        selected_artifact_directory / "birdnet_cache"
        if selected_artifact_directory is not None
        else paths.cache / "birdnet_embeddings"
    )
    selected_baseline = baseline or load_standalone_examples()
    clips = _select_clips(
        selected_baseline,
        datasets,
        max_clips_per_dataset,
        seed,
    )
    if environment is None:
        ffmpeg_system, ffmpeg_lc3, ffmpeg_version = _ffmpeg_installation()
    else:
        ffmpeg_system = environment.system.ffmpeg.executable
        ffmpeg_lc3 = environment.system.ffmpeg.lc3_executable
        ffmpeg_version = (
            f"system={environment.system.ffmpeg.version}; "
            f"lc3={environment.system.ffmpeg.lc3_version}"
        )
    ffmpeg = (ffmpeg_system, ffmpeg_lc3)
    cpu_workers = max(1, psutil.cpu_count(logical=False) or 1)
    gpu_count = (
        _tensorflow_gpu_count()
        if environment is None
        else environment.system.tensorflow_gpu_count
    )
    gpu_indices = list(range(gpu_count))
    selected_conditions = tuple(
        condition for condition in CONDITIONS
        if codecs is None or condition.codec in set(codecs)
    )
    if not selected_conditions:
        raise ValueError("Nenhuma condicao selecionada.")

    import birdnet

    model = birdnet.load("acoustic", MODEL_VERSION, "pb")
    sample_row = clips.iloc[0]
    from codeco.shared import _load_clip

    sample = (
        _load_clip(str(sample_row["path"]), float(sample_row["start"]))
        if sample_row["pcm_file"] is None
        else load_pcm_clip(str(sample_row["pcm_file"]), int(sample_row["pcm_row"]))
    )
    selection = clips[
        [
            "dataset",
            "clip_id",
            "path",
            "start",
            "split",
            "pcm_file",
            "pcm_row",
        ]
    ].copy()
    selection["path"] = selection["path"].map(paths.project_relative)
    selection["pcm_file"] = selection["pcm_file"].map(
        lambda value: (
            None
            if value is None or pd.isna(value)
            else paths.project_relative(value)
        )
    )
    metadata = {
        "implementation_version": IMPLEMENTATION_VERSION,
        "manifest_sha256": selected_baseline.manifest_sha256,
        "selection": selection.to_dict("records"),
        "conditions": [asdict(condition) for condition in selected_conditions],
        "model_version": MODEL_VERSION,
        "seed": seed,
        "batch_size": batch_size,
        "max_batch_size": max_batch_size,
    }
    fingerprint = _sha256_json(metadata)

    _section("Configuracao")
    LOGGER.info("Log: %s", log_file)
    LOGGER.info("Checkpoint: %s", checkpoint)
    LOGGER.info("Indice CSV: %s", output)
    LOGGER.info("Modelo: BirdNET %s ProtoBuf FP32", MODEL_VERSION)
    LOGGER.info("FFmpeg: %s", ffmpeg_version)
    LOGGER.info("Nucleos fisicos: %d", cpu_workers)
    if max_clips_per_dataset is None:
        LOGGER.info("Selecao: corpus completo congelado; nenhuma amostragem aplicada.")
    else:
        LOGGER.info(
            "Selecao: benchmark estratificado; ate %d clipes/dataset; seed=%d.",
            max_clips_per_dataset,
            seed,
        )
        for dataset, selected in clips.groupby("dataset", sort=False):
            counts = selected["split"].value_counts().to_dict()
            LOGGER.info(
                "%s: %d clipes | train=%d | val=%d | test=%d",
                dataset,
                len(selected),
                counts.get("train", 0),
                counts.get("val", 0),
                counts.get("test", 0),
            )
    if gpu_indices:
        LOGGER.info(
            "GPUs TensorFlow: %d; microbatch=%d; maximo=%d; alvo VRAM=%.0f%%",
            len(gpu_indices),
            batch_size,
            max_batch_size,
            gpu_memory_fraction * 100,
        )
    else:
        LOGGER.warning(
            "Nenhuma GPU TensorFlow: fallback ProtoBuf/CPU em batch %d.", batch_size
        )

    context = mp.get_context("spawn")
    embedding_queue = context.Queue(maxsize=max(2, len(gpu_indices) * 2 or 2))
    embedding_output = context.Queue()
    memory_totals = _gpu_memory_totals()
    worker_specs = (
        [(index, index) for index in gpu_indices]
        if gpu_indices
        else [(0, None)]
    )
    workers = [
        context.Process(
            target=_embedding_worker,
            args=(
                worker_id,
                gpu_index,
                str(model.model_path),
                sample,
                batch_size,
                max_batch_size,
                gpu_memory_fraction,
                memory_totals.get(gpu_index) if gpu_index is not None else None,
                embedding_queue,
                embedding_output,
            ),
            name=f"BirdNET-{'GPU-' + str(gpu_index) if gpu_index is not None else 'CPU'}",
        )
        for worker_id, gpu_index in worker_specs
    ]
    for worker in workers:
        worker.start()
    ready = 0
    while ready < len(workers):
        message = embedding_output.get(timeout=1800)
        if message["kind"] == "fatal":
            raise RuntimeError(message["error"])
        ready += 1
        LOGGER.info(
            "Worker %d pronto: %s; batch=%d; ajuste=%s",
            message["worker_id"],
            "CPU" if message["gpu_index"] is None else f"GPU {message['gpu_index']}",
            message["batch_size"],
            " -> ".join(f"{row[0]} ({row[1]})" for row in message["tuning"]),
        )

    connection = _connect_checkpoint(checkpoint)
    records = []
    started = time.perf_counter()
    producer_batch_size = max_batch_size if gpu_indices else batch_size
    encodec_workers, encodec_initial_batch, encodec_max_batch = (
        _encodec_pool_parameters(gpu_indices, batch_size, max_batch_size)
    )
    encodec_job_size = producer_batch_size if gpu_indices else 1
    encodec_checkpoint_size = CHECKPOINT_SIZE if gpu_indices else 1
    encodec_pool: EncodecPool | None = None
    try:
        now = _utc_now()
        with connection:
            if force:
                connection.execute(
                    "DELETE FROM birdnet_embeddings WHERE fingerprint = ?", (fingerprint,)
                )
                connection.execute("DELETE FROM birdnet_runs WHERE fingerprint = ?", (fingerprint,))
            connection.execute(
                """INSERT INTO birdnet_runs
                   (fingerprint, metadata_json, status, created_at, updated_at)
                   VALUES (?, ?, 'running', ?, ?)
                   ON CONFLICT(fingerprint) DO UPDATE SET status='running', updated_at=excluded.updated_at""",
                (fingerprint, json.dumps(metadata, ensure_ascii=False), now, now),
            )
        dataset_tables: dict[str, pd.DataFrame] = {}
        clips_files: dict[str, Path] = {}
        for dataset, dataset_clips in clips.groupby("dataset", sort=False):
            dataset_clips = dataset_clips.reset_index(drop=True)
            clips_file = cache_root / fingerprint / str(dataset) / "clips.parquet"
            clip_columns = [
                "dataset",
                "clip_id",
                "path",
                "start",
                "end",
                "labels",
                "split",
                "source_group_id",
            ]
            clip_index = dataset_clips[clip_columns].copy()
            clip_index["path"] = clip_index["path"].map(paths.project_relative)
            clip_index.insert(0, "row_index", np.arange(len(clip_index), dtype=np.int64))
            _write_index_parquet(clip_index, clips_file)
            dataset_tables[str(dataset)] = dataset_clips
            clips_files[str(dataset)] = clips_file

        imported = 0
        if not force:
            imported = seed_compatible_embeddings(
                paths=paths,
                model="birdnet",
                model_version=MODEL_VERSION,
                fingerprint=fingerprint,
                datasets=dataset_tables,
                conditions=selected_conditions,
                cache_root=cache_root,
                connection=connection,
                logger=LOGGER,
            )
        if imported:
            LOGGER.info(
                "%d caches compatíveis importados de índices anteriores/handoffs.",
                imported,
            )

        processing_conditions = tuple(
            condition for condition in selected_conditions if condition.kind != "encodec"
        ) + tuple(
            condition for condition in selected_conditions if condition.kind == "encodec"
        )
        for number, condition in enumerate(processing_conditions, 1):
            _section(
                f"Condicao {number}/{len(processing_conditions)}: "
                f"{condition.codec.upper()} | {condition.setting}"
            )
            if condition.kind == "encodec" and encodec_pool is None:
                needs_encodec = any(
                    len(
                        _completed_indices(
                            connection,
                            fingerprint,
                            dataset,
                            condition.identifier,
                        )
                    )
                    < len(dataset_clips)
                    for dataset, dataset_clips in dataset_tables.items()
                )
                if needs_encodec:
                    LOGGER.info(
                        "Iniciando EnCodec persistente em %s | workers=%d | "
                        "batch=%d | checkpoint=%d.",
                        "GPU" if gpu_indices else "CPU (um clipe por lote)",
                        len(encodec_workers),
                        encodec_initial_batch,
                        encodec_checkpoint_size,
                    )
                    encodec_pool = _start_encodec_pool(
                        encodec_workers,
                        encodec_initial_batch,
                        encodec_max_batch,
                        encodec_memory_fraction,
                    )

            for dataset, dataset_clips in dataset_tables.items():
                LOGGER.info(
                    "Dataset %s | %s | %s",
                    dataset,
                    condition.codec.upper(),
                    condition.setting,
                )
                embedding_file = cache_root / fingerprint / dataset / f"{condition.identifier}.npy"
                completed, resumed, processed, condition_seconds = _process_condition(
                    connection=connection,
                    fingerprint=fingerprint,
                    dataset=dataset,
                    clips=dataset_clips,
                    condition=condition,
                    embedding_file=embedding_file,
                    ffmpeg=ffmpeg,
                    cpu_workers=cpu_workers,
                    encodec_pool=encodec_pool,
                    embedding_queue=embedding_queue,
                    embedding_output=embedding_output,
                    producer_batch_size=(
                        encodec_job_size
                        if condition.kind == "encodec"
                        else producer_batch_size
                    ),
                    checkpoint_size=(
                        encodec_checkpoint_size
                        if condition.kind == "encodec"
                        else CHECKPOINT_SIZE
                    ),
                )
                records.append(
                    {
                        "dataset": dataset,
                        "foundation_model": "birdnet",
                        "model_version": MODEL_VERSION,
                        "codec": condition.codec,
                        "setting": condition.setting,
                        "clips": len(dataset_clips),
                        "completed": completed,
                        "resumed": resumed,
                        "processed": processed,
                        "seconds": condition_seconds,
                        "embeddings_per_second": processed / max(condition_seconds, 1e-12),
                        "embedding_dimension": EMBEDDING_DIMENSION,
                        "clips_file": paths.project_relative(clips_files[dataset]),
                        "embeddings_file": paths.project_relative(embedding_file),
                    }
                )
                _write_index_csv(records, output)
        with connection:
            connection.execute(
                "UPDATE birdnet_runs SET status='completed', updated_at=? WHERE fingerprint=?",
                (_utc_now(), fingerprint),
            )
    finally:
        if encodec_pool is not None:
            LOGGER.info("Encerrando pool ENCODEC persistente.")
            _stop_encodec_pool(encodec_pool)
        connection.close()
        for _ in workers:
            embedding_queue.put(None)
        stopped = 0
        worker_statistics = []
        deadline = time.monotonic() + 120
        while stopped < len(workers) and time.monotonic() < deadline:
            try:
                message = embedding_output.get(timeout=1)
            except queue.Empty:
                continue
            if message["kind"] == "stopped":
                stopped += 1
                worker_statistics.append(message)
        for worker in workers:
            worker.join(timeout=10)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=10)
        embedding_queue.close()
        embedding_queue.join_thread()
        embedding_output.close()
        embedding_output.join_thread()

    _section("Execucao concluida")
    LOGGER.info("Condicoes: %d; indice: %s", len(records), output)
    for statistics in sorted(worker_statistics, key=lambda row: int(row["worker_id"])):
        LOGGER.info(
            "Worker %d | %s | batch %s->%s | tarefas=%d | lotes=%d | "
            "ativa=%.2f s | retries=%d | pico VRAM=%s",
            statistics["worker_id"],
            "CPU" if statistics["gpu_index"] is None else f"GPU {statistics['gpu_index']}",
            statistics["selected_batch"],
            statistics["final_batch"],
            statistics["tasks"],
            statistics["batches"],
            statistics["active_seconds"],
            statistics["retries"],
            "-" if statistics["peak_vram_mib"] is None else f"{statistics['peak_vram_mib']:.0f} MiB",
        )
    LOGGER.info("Tempo total: %.2f s", time.perf_counter() - started)
    return output
