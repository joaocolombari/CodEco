"""Code shared by the BirdNET and Perch embedding backends.

It holds the codec conditions, the reconstruction producers, the EnCodec pool,
the checkpoint and the reuse of compatible embeddings across partial runs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import multiprocessing as mp
import os
import queue
import shutil
import sqlite3
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from sklearn.preprocessing import MultiLabelBinarizer
from tqdm import tqdm

from codeco.codeco_path import CodecoPath
from codeco.protocol import PROTOCOL
from codeco.prepare_table import BaselineState, load_pcm_clip
from codeco.shared import _utc_now, configure_logging


SAMPLE_RATE = PROTOCOL.sample_rate_hz
MODEL_SAMPLES = round(PROTOCOL.birdnet_seconds * PROTOCOL.birdnet_sample_rate_hz)
if PROTOCOL.birdnet_sample_rate_hz != SAMPLE_RATE:
    raise ValueError(
        "BirdNET recebe o recorte central sem reamostragem; o protocolo exige "
        "birdnet_sample_rate_hz igual a sample_rate_hz."
    )
EMBEDDING_DIMENSION = 1024
CHECKPOINT_SIZE = 64
MAX_ATTEMPTS = 3
LOGGER = logging.getLogger("codeco.embeddings")


def _configure_logging(paths: CodecoPath, log_path: Path | None = None) -> Path:
    return configure_logging(LOGGER, log_path or paths.logs / "embeddings.log")


@dataclass(frozen=True)
class EmbeddingCondition:
    codec: str
    setting: str
    kind: str
    extension: str = ""
    encoder_arguments: tuple[str, ...] = ()
    bandwidth_kbps: float | None = None

    @property
    def identifier(self) -> str:
        digest = hashlib.sha256(f"{self.codec}\0{self.setting}".encode()).hexdigest()[:12]
        return f"{self.codec}-{digest}"


@dataclass
class EncodecPool:
    input_queue: object
    output_queue: object
    workers: list[mp.Process]


def _conditions() -> tuple[EmbeddingCondition, ...]:
    from codeco.encodec import CONDITIONS as encodec_conditions
    from codeco.ffmpeg import CONDITIONS as ffmpeg_conditions

    classical = tuple(
        EmbeddingCondition(
            condition.codec,
            condition.setting,
            "ffmpeg",
            condition.extension,
            condition.encoder_arguments,
        )
        for condition in ffmpeg_conditions
    )
    neural = tuple(
        EmbeddingCondition(
            condition.codec,
            condition.setting,
            "encodec",
            bandwidth_kbps=condition.bandwidth_kbps,
        )
        for condition in encodec_conditions
    )
    return classical + neural


CONDITIONS = _conditions()


def _sha256_json(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _configure_cuda_environment() -> None:
    purelib = Path(sysconfig.get_paths()["purelib"])
    nvidia = purelib / "nvidia"
    libraries = sorted(path for path in nvidia.glob("*/lib") if path.is_dir())
    existing = [value for value in os.environ.get("LD_LIBRARY_PATH", "").split(":") if value]
    additions = [str(path) for path in libraries if str(path) not in existing]
    if additions:
        os.environ["LD_LIBRARY_PATH"] = ":".join([*additions, *existing])
    nvcc = nvidia / "cuda_nvcc" / "bin"
    if nvcc.is_dir() and str(nvcc) not in os.environ.get("PATH", "").split(":"):
        os.environ["PATH"] = f"{nvcc}:{os.environ.get('PATH', '')}"


def _tensorflow_gpu_count() -> int:
    probe = (
        "import tensorflow as tf; "
        "print('CODECO_GPU_COUNT=' + str(len(tf.config.list_physical_devices('GPU'))))"
    )
    environment = os.environ.copy()
    environment.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    process = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, env=environment
    )
    if process.returncode:
        return 0
    for line in reversed(process.stdout.splitlines()):
        if line.startswith("CODECO_GPU_COUNT="):
            return int(line.split("=", 1)[1])
    return 0


def _center_birdnet(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(audio) < MODEL_SAMPLES:
        missing = MODEL_SAMPLES - len(audio)
        audio = np.pad(audio, (missing // 2, missing - missing // 2))
    start = (len(audio) - MODEL_SAMPLES) // 2
    return audio[start : start + MODEL_SAMPLES].astype(np.float32, copy=False)


def _validate_embedding_values(
    values: np.ndarray,
    *,
    context: str,
) -> np.ndarray:
    """Reject a degenerate BirdNET representation before it is cached."""

    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] != EMBEDDING_DIMENSION:
        raise RuntimeError(
            f"Embeddings BirdNET com forma invalida em {context}: {array.shape}."
        )
    if not np.isfinite(array).all():
        raise RuntimeError(f"Embeddings BirdNET nao finitos em {context}.")
    feature_spread = np.ptp(array.astype(np.float64, copy=False), axis=1)
    if not np.any(feature_spread > 1e-8):
        raise RuntimeError(
            "Embeddings BirdNET degenerados em "
            f"{context}: todos os vetores possuem 1.024 componentes constantes. "
            "O artefato nao pode ser reutilizado; execute novamente a fase 1."
        )
    return array


def _reconstruct_ffmpeg(arguments: tuple[object, ...]) -> tuple[int, np.ndarray, int]:
    from codeco.ffmpeg import SAMPLE_RATE as ffmpeg_sample_rate, _run_ffmpeg
    from codeco.shared import _align_to_reference, _load_clip

    (
        row_index,
        path,
        start,
        codec,
        extension,
        encoder_arguments,
        executable,
        pcm_file,
        pcm_row,
        attempt,
    ) = arguments
    try:
        reference = (
            _load_clip(str(path), float(start))
            if pcm_file is None
            else load_pcm_clip(str(pcm_file), int(pcm_row))
        )
        if codec == "baseline":
            return int(row_index), np.asarray(reference, dtype=np.float32), int(attempt)
        with tempfile.TemporaryDirectory(prefix="codeco-birdnet-ffmpeg-") as directory:
            import soundfile as sf

            temporary = Path(directory)
            source = temporary / "source.wav"
            encoded = temporary / f"encoded.{extension}"
            decoded_path = temporary / "decoded.wav"
            sf.write(source, reference, ffmpeg_sample_rate, subtype="PCM_16")
            _run_ffmpeg(
                [
                    str(executable), "-nostdin", "-v", "error", "-y", "-i", str(source),
                    "-ac", "1", "-ar", str(ffmpeg_sample_rate), *encoder_arguments, str(encoded),
                ]
            )
            _run_ffmpeg(
                [
                    str(executable), "-nostdin", "-v", "error", "-y", "-i", str(encoded),
                    "-ar", str(ffmpeg_sample_rate), "-ac", "1", "-f", "wav", str(decoded_path),
                ]
            )
            decoded, _ = sf.read(decoded_path, dtype="float32", always_2d=False)
        if decoded.ndim > 1:
            decoded = decoded.mean(axis=1)
        aligned, _ = _align_to_reference(reference, decoded)
        return int(row_index), np.asarray(aligned, dtype=np.float32), int(attempt)
    except BaseException:
        if int(attempt) >= MAX_ATTEMPTS:
            raise
        retry = list(arguments)
        retry[9] = int(attempt) + 1
        return _reconstruct_ffmpeg(tuple(retry))


def _produce_ffmpeg(
    condition_id: str,
    condition: EmbeddingCondition,
    clips: pd.DataFrame,
    pending: Sequence[int],
    executable: Path,
    workers: int,
    producer_batch_size: int,
    embedding_queue: object,
    status_queue: queue.Queue,
) -> None:
    try:
        arguments = [
            (
                index,
                str(clips.iloc[index]["path"]),
                float(clips.iloc[index]["start"]),
                condition.codec,
                condition.extension,
                condition.encoder_arguments,
                str(executable),
                clips.iloc[index]["pcm_file"],
                clips.iloc[index]["pcm_row"],
                1,
            )
            for index in pending
        ]
        batch_indices: list[int] = []
        batch_audio: list[np.ndarray] = []
        with ProcessPoolExecutor(max_workers=workers) as executor:
            iterator = iter(arguments)
            in_flight = set()
            for _ in range(max(1, workers * 2)):
                try:
                    in_flight.add(executor.submit(_reconstruct_ffmpeg, next(iterator)))
                except StopIteration:
                    break
            while in_flight:
                finished, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for future in finished:
                    index, audio, _ = future.result()
                    batch_indices.append(index)
                    batch_audio.append(audio)
                    if len(batch_indices) >= producer_batch_size:
                        embedding_queue.put(
                            {
                                "condition_id": condition_id,
                                "indices": batch_indices,
                                "audio": np.stack(batch_audio),
                            }
                        )
                        batch_indices, batch_audio = [], []
                    try:
                        in_flight.add(executor.submit(_reconstruct_ffmpeg, next(iterator)))
                    except StopIteration:
                        pass
        if batch_indices:
            embedding_queue.put(
                {
                    "condition_id": condition_id,
                    "indices": batch_indices,
                    "audio": np.stack(batch_audio),
                }
            )
        status_queue.put(("done", None))
    except BaseException as error:
        status_queue.put(
            ("error", "".join(traceback.format_exception(type(error), error, error.__traceback__)))
        )


def _encodec_worker(
    gpu_index: int | None,
    model_name: str,
    initial_batch_size: int,
    max_batch_size: int,
    memory_fraction: float,
    center_for_birdnet: bool,
    input_queue: object,
    output_queue: object,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if gpu_index is None else str(gpu_index)
    try:
        import torch
        from transformers import EncodecModel
        from codeco.encodec import EncodecTask, _encodec_chunk, _is_cuda_oom
        from codeco.shared import _align_to_reference

        device = torch.device("cpu" if gpu_index is None else "cuda:0")
        if gpu_index is not None:
            torch.cuda.set_device(device)
        model = EncodecModel.from_pretrained(model_name).to(device).eval()
        codebook_bits = int(math.ceil(math.log2(model.config.codebook_size)))
        channels = int(model.config.audio_channels)
        output_queue.put({"kind": "ready", "gpu_index": gpu_index})
        batch_size = initial_batch_size
        while True:
            message = input_queue.get()
            if message is None:
                break
            records = message["records"]
            condition = message["condition"]
            position = 0
            outputs = []
            while position < len(records):
                size = min(batch_size, len(records) - position)
                failures = 0
                while True:
                    selected = records[position : position + size]
                    tasks = [
                        EncodecTask(
                            ordinal=int(record["row_index"]),
                            dataset=str(record["dataset"]),
                            clip_id=str(record["clip_id"]),
                            path=str(record["path"]),
                            start=float(record["start"]),
                            codec="encodec",
                            setting=str(condition["setting"]),
                            bandwidth_kbps=float(condition["bandwidth_kbps"]),
                            pcm_file=(
                                None
                                if record.get("pcm_file") is None
                                else str(record["pcm_file"])
                            ),
                            pcm_row=(
                                None
                                if record.get("pcm_row") is None
                                else int(record["pcm_row"])
                            ),
                        )
                        for record in selected
                    ]
                    try:
                        items, statistics = _encodec_chunk(
                            model, torch, device, tasks, codebook_bits, channels
                        )
                        for task, reference, decoded, _ in items:
                            aligned, _ = _align_to_reference(reference, decoded)
                            audio = _center_birdnet(aligned) if center_for_birdnet else aligned
                            outputs.append(
                                (task.ordinal, np.asarray(audio, dtype=np.float32))
                            )
                        peak = float(statistics["peak_bytes"])
                        free = float(statistics["free_before_bytes"])
                        if gpu_index is not None and peak < free * memory_fraction:
                            batch_size = min(max_batch_size, max(batch_size, size * 2))
                        position += size
                        break
                    except BaseException as error:
                        failures += 1
                        if gpu_index is not None and _is_cuda_oom(torch, error):
                            torch.cuda.empty_cache()
                            size = max(1, size // 2)
                            batch_size = size
                        if failures >= MAX_ATTEMPTS:
                            raise
            output_queue.put(
                {
                    "kind": "result",
                    "gpu_index": gpu_index,
                    "condition_id": message["condition_id"],
                    "items": outputs,
                    "batch_size": batch_size,
                }
            )
        output_queue.put({"kind": "stopped", "gpu_index": gpu_index})
    except BaseException as error:
        output_queue.put(
            {
                "kind": "fatal",
                "gpu_index": gpu_index,
                "error": "".join(traceback.format_exception(type(error), error, error.__traceback__)),
            }
        )


def _produce_encodec(
    condition_id: str,
    condition: EmbeddingCondition,
    clips: pd.DataFrame,
    pending: Sequence[int],
    pool: EncodecPool,
    producer_batch_size: int,
    embedding_queue: object,
    status_queue: queue.Queue,
) -> None:
    try:
        records = []
        for index in pending:
            row = clips.iloc[index]
            records.append(
                {
                    "row_index": index,
                    "dataset": row["dataset"],
                    "clip_id": row["clip_id"],
                    "path": row["path"],
                    "start": row["start"],
                    "pcm_file": row["pcm_file"],
                    "pcm_row": row["pcm_row"],
                }
            )
        jobs = [
            records[position : position + producer_batch_size]
            for position in range(0, len(records), producer_batch_size)
        ]
        for job in jobs:
            pool.input_queue.put(
                {
                    "condition_id": condition_id,
                    "condition": asdict(condition),
                    "records": job,
                }
            )
        completed_jobs = 0
        while completed_jobs < len(jobs):
            message = pool.output_queue.get(timeout=1800)
            if message["kind"] == "fatal":
                raise RuntimeError(message["error"])
            if message["kind"] != "result":
                raise RuntimeError(f"Mensagem ENCODEC inesperada: {message['kind']}")
            if message["condition_id"] != condition_id:
                raise RuntimeError("Resultado ENCODEC pertence a outra condicao.")
            indices = [item[0] for item in message["items"]]
            audio = np.stack([item[1] for item in message["items"]])
            embedding_queue.put(
                {"condition_id": condition_id, "indices": indices, "audio": audio}
            )
            completed_jobs += 1
        status_queue.put(("done", None))
    except BaseException as error:
        status_queue.put(
            ("error", "".join(traceback.format_exception(type(error), error, error.__traceback__)))
        )


def _start_encodec_pool(
    gpu_indices: Sequence[int | None],
    initial_batch_size: int,
    max_batch_size: int,
    memory_fraction: float,
    center_for_birdnet: bool = True,
) -> EncodecPool:
    from codeco.encodec import MODEL_NAME as encodec_model_name

    context = mp.get_context("spawn")
    input_queue = context.Queue(maxsize=max(2, len(gpu_indices) * 2))
    output_queue = context.Queue()
    workers = [
        context.Process(
            target=_encodec_worker,
            args=(
                index,
                encodec_model_name,
                initial_batch_size,
                max_batch_size,
                memory_fraction,
                center_for_birdnet,
                input_queue,
                output_queue,
            ),
            name=f"BirdNET-ENCODEC-{'CPU' if index is None else index}",
        )
        for index in gpu_indices
    ]
    try:
        for worker in workers:
            worker.start()
        ready = 0
        while ready < len(workers):
            message = output_queue.get(timeout=600)
            if message["kind"] == "fatal":
                raise RuntimeError(message["error"])
            if message["kind"] != "ready":
                raise RuntimeError(f"Mensagem ENCODEC inesperada: {message['kind']}")
            ready += 1
            label = "CPU" if message["gpu_index"] is None else f"GPU {message['gpu_index']}"
            LOGGER.info("Worker ENCODEC %s pronto; modelo persistente carregado.", label)
        return EncodecPool(input_queue, output_queue, workers)
    except BaseException:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
            worker.join(timeout=10)
        input_queue.close()
        input_queue.join_thread()
        output_queue.close()
        output_queue.join_thread()
        raise


def _encodec_pool_parameters(
    gpu_indices: Sequence[int],
    initial_batch_size: int,
    max_batch_size: int,
) -> tuple[list[int | None], int, int]:
    """Use throughput batches on GPU and bounded one-clip jobs on CPU."""
    if gpu_indices:
        return list(gpu_indices), initial_batch_size, max_batch_size
    return [None], 1, 1


def _stop_encodec_pool(pool: EncodecPool) -> None:
    for _ in pool.workers:
        pool.input_queue.put(None)
    stopped = 0
    deadline = time.monotonic() + 120
    while stopped < len(pool.workers) and time.monotonic() < deadline:
        try:
            message = pool.output_queue.get(timeout=1)
        except queue.Empty:
            continue
        if message["kind"] == "fatal":
            LOGGER.error("Falha ao encerrar worker ENCODEC: %s", message["error"])
        elif message["kind"] == "stopped":
            stopped += 1
    for worker in pool.workers:
        worker.join(timeout=30)
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=10)
    pool.input_queue.close()
    pool.input_queue.join_thread()
    pool.output_queue.close()
    pool.output_queue.join_thread()


def _connect_checkpoint(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=60)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA busy_timeout=60000")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS birdnet_runs (
            fingerprint TEXT PRIMARY KEY,
            metadata_json TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS birdnet_embeddings (
            fingerprint TEXT NOT NULL,
            dataset TEXT NOT NULL,
            condition_id TEXT NOT NULL,
            clip_id TEXT NOT NULL,
            row_index INTEGER NOT NULL,
            status TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (fingerprint, dataset, condition_id, clip_id)
        );
        """
    )
    return connection


def _select_clips(
    baseline: BaselineState,
    datasets: Sequence[str] | None,
    max_per_dataset: int | None,
    seed: int,
) -> pd.DataFrame:
    table = baseline.table.to_pandas()
    if datasets is not None:
        table = table[table["dataset"].isin(datasets)].copy()
    available = table[table["audio_available"].astype(bool)].copy()
    groups = []
    for dataset, group in available.groupby("dataset", sort=False):
        if max_per_dataset is not None and len(group) > max_per_dataset:
            group = _stratified_benchmark_sample(
                group.reset_index(drop=True), max_per_dataset, seed, str(dataset)
            )
        groups.append(group.sort_values(["split", "clip_id"]))
    if not groups:
        raise ValueError("Nenhum clipe de audio disponivel.")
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


def _split_quotas(group: pd.DataFrame, total: int) -> dict[str, int]:
    counts = group["split"].value_counts(sort=False)
    exact = counts.astype(float) * total / len(group)
    quotas = np.floor(exact).astype(int)
    remaining = total - int(quotas.sum())
    order = sorted(counts.index, key=lambda split: (-(exact[split] - quotas[split]), str(split)))
    for split in order[:remaining]:
        quotas[split] += 1
    return {str(split): int(quotas[split]) for split in counts.index}


def _stratified_split_sample(
    group: pd.DataFrame,
    target: int,
    classes: Sequence[str],
    seed: int,
    dataset: str,
    split: str,
) -> pd.DataFrame:
    label_lists = [
        value.split("|") if isinstance(value, str) and value else []
        for value in group["labels"]
    ]
    binarizer = MultiLabelBinarizer(classes=list(classes))
    labels = binarizer.fit_transform(label_lists).astype(np.int8, copy=False)
    positives = labels.sum(axis=0)
    invalid_source = [classes[index] for index, count in enumerate(positives) if count < 2]
    if invalid_source:
        raise ValueError(
            f"{dataset}/{split}: o split oficial possui menos de 2 positivos para: "
            + ", ".join(invalid_source)
        )

    rng = np.random.RandomState(seed)
    rank = np.empty(len(group), dtype=np.int64)
    rank[rng.permutation(len(group))] = np.arange(len(group))
    selected: set[int] = set()
    selected_counts = np.zeros(labels.shape[1], dtype=np.int64)
    while np.any(selected_counts < 2):
        deficits = selected_counts < 2
        candidates = np.flatnonzero(
            (~np.isin(np.arange(len(group)), list(selected)))
            & np.any(labels[:, deficits] > 0, axis=1)
        )
        if not len(candidates) or len(selected) >= target:
            missing = [classes[index] for index in np.flatnonzero(deficits)]
            raise ValueError(
                f"Amostra {dataset}/{split} com {target} clipes nao comporta "
                f"2 positivos de cada classe: {', '.join(missing)}"
            )
        weights = 1.0 / np.maximum(positives, 1)
        scores = (labels[candidates][:, deficits] * weights[deficits]).sum(axis=1)
        best_score = scores.max()
        tied = candidates[np.isclose(scores, best_score)]
        chosen = int(tied[np.argmin(rank[tied])])
        selected.add(chosen)
        selected_counts += labels[chosen]

    remaining = target - len(selected)
    if remaining:
        candidates = np.array(
            [index for index in range(len(group)) if index not in selected], dtype=int
        )
        if remaining >= len(candidates):
            selected.update(int(index) for index in candidates)
        else:
            splitter = MultilabelStratifiedShuffleSplit(
                n_splits=1,
                test_size=remaining,
                random_state=seed,
            )
            _, chosen = next(splitter.split(np.zeros(len(candidates)), labels[candidates]))
            chosen_candidates = candidates[np.asarray(chosen, dtype=int)]
            # Some iterative-stratification releases may return more rows than
            # an integer ``test_size`` when multilabel constraints are tight.
            # The benchmark contract requires an exact per-split quota; the
            # mandatory two positives per class were already selected above.
            if len(chosen_candidates) > remaining:
                order = np.argsort(rank[chosen_candidates], kind="stable")
                chosen_candidates = chosen_candidates[order[:remaining]]
            selected.update(int(index) for index in chosen_candidates)

    if len(selected) < target:
        candidates = np.array(
            [index for index in range(len(group)) if index not in selected], dtype=int
        )
        ordered = candidates[np.argsort(rank[candidates], kind="stable")]
        selected.update(int(index) for index in ordered[: target - len(selected)])
    if len(selected) != target:
        raise RuntimeError(
            f"Amostragem {dataset}/{split} retornou {len(selected)} de {target} clipes."
        )

    result = group.iloc[sorted(selected)].copy()
    sampled_labels = labels[sorted(selected)]
    sampled_positives = sampled_labels.sum(axis=0)
    sampled_negatives = len(result) - sampled_positives
    invalid = [
        classes[index]
        for index in range(len(classes))
        if sampled_positives[index] < 2 or sampled_negatives[index] < 2
    ]
    if invalid:
        raise RuntimeError(
            f"Amostra estratificada invalida em {dataset}/{split}: " + ", ".join(invalid)
        )
    return result


def _stratified_benchmark_sample(
    group: pd.DataFrame,
    total: int,
    seed: int,
    dataset: str,
) -> pd.DataFrame:
    classes = sorted(
        {
            label
            for value in group["labels"]
            for label in (value.split("|") if isinstance(value, str) and value else [])
        }
    )
    quotas = _split_quotas(group, total)
    samples = []
    for number, (split, quota) in enumerate(quotas.items()):
        split_group = group.loc[group["split"] == split].reset_index(drop=True)
        samples.append(
            _stratified_split_sample(
                split_group, quota, classes, seed + number, dataset, split
            )
        )
    return pd.concat(samples, ignore_index=True)


def _prepare_embedding_file(
    path: Path, rows: int, embedding_dimension: int = EMBEDDING_DIMENSION
) -> np.memmap:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        array = np.load(path, mmap_mode="r+")
        if array.shape != (rows, embedding_dimension) or array.dtype != np.float32:
            raise RuntimeError(f"Cache de embeddings incompativel: {path}")
        return array
    return open_memmap(
        path,
        mode="w+",
        dtype=np.float32,
        shape=(rows, embedding_dimension),
    )


def _completed_indices(
    connection: sqlite3.Connection,
    fingerprint: str,
    dataset: str,
    condition_id: str,
) -> set[int]:
    rows = connection.execute(
        """SELECT row_index FROM birdnet_embeddings
           WHERE fingerprint = ? AND dataset = ? AND condition_id = ? AND status = 'completed'""",
        (fingerprint, dataset, condition_id),
    )
    return {int(row[0]) for row in rows}


def _checkpoint_batch(
    connection: sqlite3.Connection,
    fingerprint: str,
    dataset: str,
    condition_id: str,
    clips: pd.DataFrame,
    indices: Sequence[int],
) -> None:
    now = _utc_now()
    with connection:
        connection.executemany(
            """INSERT INTO birdnet_embeddings
               (fingerprint, dataset, condition_id, clip_id, row_index, status, updated_at)
               VALUES (?, ?, ?, ?, ?, 'completed', ?)
               ON CONFLICT(fingerprint, dataset, condition_id, clip_id) DO UPDATE SET
                 row_index = excluded.row_index, status = 'completed', updated_at = excluded.updated_at""",
            [
                (
                    fingerprint,
                    dataset,
                    condition_id,
                    str(clips.iloc[index]["clip_id"]),
                    index,
                    now,
                )
                for index in indices
            ],
        )
        connection.execute(
            "UPDATE birdnet_runs SET updated_at = ? WHERE fingerprint = ?",
            (now, fingerprint),
        )


def _process_condition(
    connection: sqlite3.Connection,
    fingerprint: str,
    dataset: str,
    clips: pd.DataFrame,
    condition: EmbeddingCondition,
    embedding_file: Path,
    ffmpeg: tuple[Path, Path],
    cpu_workers: int,
    encodec_pool: EncodecPool | None,
    embedding_queue: object,
    embedding_output: object,
    producer_batch_size: int,
    checkpoint_size: int = CHECKPOINT_SIZE,
    embedding_dimension: int = EMBEDDING_DIMENSION,
) -> tuple[int, int, int, float]:
    condition_started = time.perf_counter()
    condition_id = f"{dataset}:{condition.identifier}"
    completed = _completed_indices(connection, fingerprint, dataset, condition.identifier)
    embeddings = _prepare_embedding_file(
        embedding_file, len(clips), embedding_dimension
    )
    # This processor is shared with Perch (1,536 dimensions); the degenerate
    # cache check below is specific to BirdNET's 1,024-dimensional output.
    if completed and embedding_dimension == EMBEDDING_DIMENSION:
        completed_array = np.asarray(sorted(completed), dtype=np.int64)
        sample_positions = np.linspace(
            0,
            len(completed_array) - 1,
            min(len(completed_array), 32),
            dtype=np.int64,
        )
        sample_indices = completed_array[sample_positions]
        try:
            _validate_embedding_values(
                np.asarray(embeddings[sample_indices]),
                context=str(embedding_file),
            )
        except RuntimeError as error:
            LOGGER.warning(
                "[CACHE INVALIDO] %s | %s: %s Regenerando a condicao.",
                dataset,
                condition.setting,
                error,
            )
            del embeddings
            embedding_file.unlink(missing_ok=True)
            embeddings = _prepare_embedding_file(
                embedding_file, len(clips), embedding_dimension
            )
            with connection:
                connection.execute(
                    """DELETE FROM birdnet_embeddings
                       WHERE fingerprint=? AND dataset=? AND condition_id=?""",
                    (fingerprint, dataset, condition.identifier),
                )
            completed = set()
    pending = [index for index in range(len(clips)) if index not in completed]
    if not pending:
        LOGGER.info("[CACHE HIT] %s | %s: %d embeddings.", dataset, condition.setting, len(clips))
        return len(clips), len(completed), 0, time.perf_counter() - condition_started

    LOGGER.info(
        "%s | %s: %d retomados; %d pendentes.",
        dataset,
        condition.setting,
        len(completed),
        len(pending),
    )
    status: queue.Queue = queue.Queue()
    if condition.kind == "ffmpeg":
        target = _produce_ffmpeg
        arguments = (
            condition_id,
            condition,
            clips,
            pending,
            ffmpeg[1] if condition.codec == "lc3" else ffmpeg[0],
            cpu_workers,
            producer_batch_size,
            embedding_queue,
            status,
        )
    else:
        if encodec_pool is None:
            raise RuntimeError("Pool ENCODEC persistente nao foi inicializado.")
        target = _produce_encodec
        arguments = (
            condition_id,
            condition,
            clips,
            pending,
            encodec_pool,
            producer_batch_size,
            embedding_queue,
            status,
        )
    producer = threading.Thread(target=target, args=arguments, daemon=True)
    producer.start()
    buffer: list[int] = []
    received = 0
    progress = tqdm(
        total=len(pending),
        desc=f"{dataset} | {condition.codec}",
        unit="embedding",
        dynamic_ncols=True,
        file=sys.stdout,
    )
    try:
        while received < len(pending):
            try:
                message = embedding_output.get(timeout=1)
            except queue.Empty:
                if not producer.is_alive() and not status.empty():
                    kind, detail = status.get_nowait()
                    if kind == "error":
                        raise RuntimeError(detail)
                continue
            if message["kind"] == "fatal":
                raise RuntimeError(message["error"])
            if message["kind"] != "result":
                continue
            if message["condition_id"] != condition_id:
                raise RuntimeError("Resultado de embedding pertence a outra condicao.")
            indices = [int(index) for index in message["indices"]]
            embeddings[indices] = np.asarray(message["embeddings"], dtype=np.float32)
            buffer.extend(indices)
            received += len(indices)
            progress.update(len(indices))
            while len(buffer) >= checkpoint_size:
                embeddings.flush()
                _checkpoint_batch(
                    connection,
                    fingerprint,
                    dataset,
                    condition.identifier,
                    clips,
                    buffer[:checkpoint_size],
                )
                buffer = buffer[checkpoint_size:]
        producer.join(timeout=30)
        if not status.empty():
            kind, detail = status.get_nowait()
            if kind == "error":
                raise RuntimeError(detail)
        if buffer:
            embeddings.flush()
            _checkpoint_batch(
                connection, fingerprint, dataset, condition.identifier, clips, buffer
            )
    finally:
        progress.close()
    return (
        len(completed) + received,
        len(completed),
        received,
        time.perf_counter() - condition_started,
    )


def _write_index_csv(
    records: list[dict[str, object]] | pd.DataFrame,
    output: Path,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output.parent, prefix=f".{output.name}.", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
        table = records if isinstance(records, pd.DataFrame) else pd.DataFrame.from_records(records)
        table.to_csv(temporary, index=False)
        os.replace(temporary, output)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_index_parquet(table: pd.DataFrame, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output.parent, prefix=f".{output.name}.", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
        table.to_parquet(temporary, index=False, compression="zstd")
        os.replace(temporary, output)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


REQUIRED_COLUMNS = {
    "dataset",
    "foundation_model",
    "model_version",
    "codec",
    "setting",
    "clips",
    "embedding_dimension",
    "clips_file",
    "embeddings_file",
}


def _candidate_indices(paths: CodecoPath, model: str) -> tuple[Path, ...]:
    """Return official and handoff indices in a deterministic order."""

    candidates = [paths.tables / f"{model}_embeddings.csv"]
    handoff_pattern = f"{model}_embeddings*.csv"
    for depth in ("handoff", "*/handoff", "*/*/handoff"):
        candidates.extend(sorted(paths.data.glob(f"{depth}/{handoff_pattern}")))
    unique: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if candidate.is_file() and resolved not in seen:
            seen.add(resolved)
            unique.append(candidate)
    return tuple(unique)


def _load_candidates(paths: CodecoPath, model: str) -> pd.DataFrame:
    tables = []
    for index in _candidate_indices(paths, model):
        try:
            table = pd.read_csv(index)
        except (OSError, pd.errors.ParserError):
            continue
        if not REQUIRED_COLUMNS.issubset(table.columns):
            continue
        table = table.copy()
        table["source_index"] = str(index)
        tables.append(table)
    if not tables:
        return pd.DataFrame(columns=sorted(REQUIRED_COLUMNS | {"source_index"}))
    return pd.concat(tables, ignore_index=True)


def _same_clips(paths: CodecoPath, clips_file: object, expected: Sequence[str]) -> bool:
    try:
        candidate = pd.read_parquet(
            paths.project_path(str(clips_file)), columns=["clip_id"]
        )
    except (OSError, ValueError, KeyError):
        return False
    return candidate["clip_id"].astype(str).tolist() == list(expected)


def _valid_embedding(
    paths: CodecoPath,
    embeddings_file: object,
    rows: int,
    dimension: int,
    model: str,
) -> Path | None:
    try:
        candidate = paths.project_path(str(embeddings_file))
        values = np.load(candidate, mmap_mode="r")
    except (OSError, ValueError):
        return None
    if values.shape != (rows, dimension) or values.dtype != np.float32:
        return None
    for start in range(0, rows, 4096):
        if not np.isfinite(np.asarray(values[start : start + 4096])).all():
            return None
    if model == "birdnet" and rows:
        sample_indices = np.linspace(0, rows - 1, min(rows, 32), dtype=np.int64)
        try:
            _validate_embedding_values(
                np.asarray(values[sample_indices]),
                context=str(candidate),
            )
        except RuntimeError:
            return None
    return candidate


def _materialize(source: Path, target: Path) -> str:
    """Create a zero-copy hard link when possible, with a portable fallback."""

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and os.path.samefile(source, target):
        return "existing"
    temporary = target.with_name(f".{target.name}.importing")
    temporary.unlink(missing_ok=True)
    try:
        os.link(source, temporary)
        method = "hardlink"
    except OSError:
        shutil.copy2(source, temporary)
        method = "copy"
    os.replace(temporary, target)
    return method


def seed_compatible_embeddings(
    *,
    paths: CodecoPath,
    model: str,
    model_version: str,
    fingerprint: str,
    datasets: dict[str, pd.DataFrame],
    conditions: Sequence[object],
    cache_root: Path,
    connection: object,
    logger: logging.Logger,
) -> int:
    """Register compatible condition-level caches in the active run.

    Every candidate is checked against the foundation model/version, codec
    setting, exact ordered clip IDs, row count, embedding dimension and NumPy
    dtype before it can be reused.
    """

    candidates = _load_candidates(paths, model)
    if candidates.empty:
        return 0
    candidates = candidates.loc[
        candidates["foundation_model"].astype(str).str.lower().eq(model)
        & candidates["model_version"].astype(str).eq(model_version)
    ]
    imported = 0
    for dataset, clips in datasets.items():
        expected_ids = clips["clip_id"].astype(str).tolist()
        for condition in conditions:
            completed = _completed_indices(
                connection, fingerprint, dataset, condition.identifier
            )
            if len(completed) == len(clips):
                continue
            clip_counts = pd.to_numeric(candidates["clips"], errors="coerce")
            matches = candidates.loc[
                candidates["dataset"].astype(str).eq(dataset)
                & candidates["codec"].astype(str).eq(condition.codec)
                & candidates["setting"].astype(str).eq(condition.setting)
                & clip_counts.eq(len(clips))
            ]
            for row in matches.itertuples(index=False):
                dimension = int(row.embedding_dimension)
                if not _same_clips(paths, row.clips_file, expected_ids):
                    continue
                source = _valid_embedding(
                    paths, row.embeddings_file, len(clips), dimension, model
                )
                if source is None:
                    continue
                target = (
                    cache_root
                    / fingerprint
                    / dataset
                    / f"{condition.identifier}.npy"
                )
                method = _materialize(source, target)
                _checkpoint_batch(
                    connection,
                    fingerprint,
                    dataset,
                    condition.identifier,
                    clips,
                    range(len(clips)),
                )
                imported += 1
                logger.info(
                    "[CACHE IMPORT] %s | %s | %s: %d embeddings (%s; %s).",
                    dataset,
                    condition.codec.upper(),
                    condition.setting,
                    len(clips),
                    method,
                    row.source_index,
                )
                break
    return imported
