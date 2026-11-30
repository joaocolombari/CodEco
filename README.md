# CodEco Experiment

A reproducible pipeline for evaluating how audio codecs affect bioacoustics.
The project compares a PCM baseline with reconstructions produced by
traditional and neural codecs, measures acoustic fidelity, extracts embeddings
from foundation models and evaluates multi-label classification.

The pipeline is organized as chained stages with caching, checkpoints, resume,
logs and progress reporting. A failure stops the run immediately and prevents
later stages from starting on incomplete data.

## Experimental protocol

- Mono audio, 4 seconds per clip.
- 48 kHz sampling rate.
- 16-bit PCM baseline.
- ECOSoundSet and PteroSet PPA1 datasets.
- FFmpeg codecs: FLAC, MP3, AAC, Opus and LC3.
- Neural codec: 48 kHz EnCodec at 6, 12 and 24 kbps.
- Embedding models: BirdNET 2.4 and Google Perch v2.
- Multi-label classification with the heads listed in
  `config/classification_heads.json` (`mlp` and `linear`) under three
  protocols: `clean_to_clean`, `train_orig_test_comp` and
  `train_comp_test_comp`.
- Paired analysis by `dataset + clip_id` against a single baseline.

The corpus definition is in `config/manifests.parquet`. The fixed examples used
by the test runs are in `config/standalone-examples.json`. The remaining files
in `config/` hold the signal protocol, codec conditions, codec evaluation
sample, class selection, classification heads and figure settings.

## Pipeline

The entry point runs the stages in this order:

```text
environment
    → datasets
    → flops
    → prepare_baseline
    → ffmpeg
    → encodec
    → embeddings
    → classify
    → analyze
    → graphs
```

| Stage | Purpose |
| --- | --- |
| `environment` | Validates Python, `uv`, dependencies, FFmpeg, codecs, CPU and GPUs. |
| `datasets` | Downloads, extracts and validates the datasets defined by the manifest. |
| `flops` | Measures the computational cost of the experimental conditions. |
| `prepare_baseline` | Builds the canonical clip index and materializes the PCM baseline. |
| `ffmpeg` | Encodes, decodes and computes reconstruction metrics for the FFmpeg codecs. |
| `encodec` | Runs EnCodec on GPU and computes the same reconstruction metrics. |
| `embeddings` | Produces BirdNET and Perch embeddings for the baseline and every reconstruction. |
| `classify` | Trains and evaluates every classification head under the experimental protocols. |
| `analyze` | Computes index agreement, rate-distortion, Pareto front and classification non-inferiority tables. |
| `graphs` | Generates the figures from the analysis tables. |

Each stage's state is propagated through `Codeco.context`. The codec and
embedding stages receive the same baseline prepared at the start of the run.

## Requirements

- Python 3.12.
- [`uv`](https://docs.astral.sh/uv/) 0.13.8.
- FFmpeg with the encoders and decoders used by the experiment.
- An NVIDIA GPU with CUDA for the EnCodec stage. There is no CPU fallback for
  EnCodec.
- Enough free space for datasets, models and results.
- At least 15 GiB free on the `data/cache` filesystem to prepare the PCM
  baseline.

Python dependencies and their versions are recorded in `pyproject.toml` and
`uv.lock`.

## Installation

After cloning the repository, enter its root and install the required `uv`
version.

Linux:

```bash
curl -LsSf https://astral.sh/uv/0.13.8/install.sh | sh
```

Windows PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/0.13.8/install.ps1 | iex"
```

Synchronize the environment:

```bash
uv sync --locked
```

This creates the project's `.venv`. You do not need to activate it to use the
commands below.

## Full run

Run the complete scientific pipeline:

```bash
uv run -m codeco.main
```

The pipeline reuses compatible downloads, models, caches and checkpoints. If a
stage fails, fix the cause and run the same command again to resume.

To discard generated state and start a new scientific run:

```bash
uv run -m codeco.main --clean
```

`--clean` removes:

- `data/cache/`;
- `data/checkpoints/`;
- `data/prepared/`;
- `data/samples/`;
- `results/`.

It preserves:

- `data/datasets/`;
- `data/downloads/`;
- `data/models/`;
- `data/tests/`.

`uv run -m codeco.main --test` runs the whole pipeline quickly on the fixed
examples of `config/standalone-examples.json` and writes everything under
`data/tests/pipeline/`. Combined with `--clean`, it only clears
`data/tests/pipeline/`.

## Running a single stage

Each stage module can be run on its own:

```bash
uv run -m codeco.<module>          # real stage
uv run -m codeco.<module> --test   # test flow on the fixed examples
```

Without `--test`, the command runs only that module's real stage, exactly as
`codeco.main` calls it, and reads the real output of the previous stage. If
that output does not exist, the run stops with a message naming the missing
input; nothing earlier is rebuilt implicitly.

| Module | Real stage reads | `--test` |
| --- | --- | --- |
| `environment` | — | same as the real stage |
| `download_datasets` | — | same as the real stage |
| `prepare_table` | manifest and datasets | loads the fixed examples |
| `flops` | — | 2 repetitions, `data/tests/flops/` |
| `ffmpeg` | prepared baseline | `data/tests/ffmpeg/` |
| `encodec` | prepared baseline | `data/tests/encodec/` |
| `embeddings` | prepared baseline | `data/tests/embeddings/` |
| `classify` | `results/tables/{birdnet,perch}_embeddings.csv` | `data/tests/classify/` |
| `analyze` | `results/tables/` | `data/tests/analyze/` |
| `graph` | `results/tables/` | `data/tests/graph/` |

The other command-line options of each module apply only to `--test`; the real
stage always uses the same arguments as `codeco.main`.

## Datasets and models

`datasets()` first checks `data/datasets/`. A dataset that is already extracted
and valid is not downloaded again. Incomplete downloads stay in
`data/downloads/` so they can resume; archives are removed after extraction and
full validation.

Models are stored persistently in:

```text
data/models/
├── birdnet/
├── huggingface/
└── tensorflow_hub/
```

`--clean` does not remove these models.

## Baseline, cache and checkpoints

`prepare_baseline()` creates `data/cache/clip_table.parquet` and materializes
the baseline in `data/cache/baseline_pcm/`. Each dataset has one memory-mappable
NumPy file, and `index.parquet` maps `dataset + clip_id` to its position.

The cache avoids re-reading and resampling the WAV files for every condition.
FFmpeg, EnCodec and the embedding producers all read the same prepared PCM. The
cache is rebuilt only when the manifest, the protocol or the clip sequence
changes.

Checkpoints live in `data/cache/checkpoints.sqlite3` or in stage-specific
directories. Work is recorded in batches, so a run can resume without repeating
completed results.

Every project-owned file path is persisted relative to the repository root.
When caches, indexes or checkpoints are loaded, the pipeline resolves them
against the root discovered by `CodecoPath`, so the checkout can be moved or
copied without keeping references to its previous location.

## Test runs

The test flows (`--test`) run each stage without starting `environment()`,
`datasets()` or `prepare_baseline()`. The stages that process clips use the 80
real, balanced examples of `config/standalone-examples.json`:

- 40 clips per dataset;
- two classes per dataset;
- 20 training, 10 validation and 10 test clips per dataset.

The FLOPs test does not use this set; it uses its own deterministic 4-second
signal. The examples' audio files must already be in `data/datasets/`.

To check the whole flow on this set, run in order:

```bash
uv run -m codeco.flops --test
uv run -m codeco.ffmpeg --test
uv run -m codeco.encodec --test
uv run -m codeco.embeddings --test
uv run -m codeco.classify --test
uv run -m codeco.analyze --test
uv run -m codeco.graph --test
```

Dependent stages reuse the corresponding test artifacts: `classify` consumes
the `embeddings` indexes, `analyze` combines the FFmpeg and EnCodec metrics, and
`graph` consumes the analysis. `analyze` also checks that the baseline and every
codec condition contain exactly the 80 configured clips; partial results are
rejected.

All test artifacts live under `data/tests/`:

```text
data/tests/
├── flops/
├── ffmpeg/
├── encodec/
├── embeddings/
├── classify/
├── analyze/
├── graph/
└── pipeline/      # codeco.main --test
```

These files are disposable and are never mixed with the scientific results.

## Results

The integrated run writes human-readable outputs under `results/`:

```text
results/
├── benchmarks/
│   └── flops.csv
├── tables/
│   ├── corpus_summary.csv, natural_class_distributions.csv, selections/
│   ├── ffmpeg_metrics.csv
│   ├── encodec_metrics.csv
│   ├── birdnet_embeddings.csv
│   ├── perch_embeddings.csv
│   ├── classification_<dataset>_<model>_<head>.csv
│   ├── classification_noninferiority.csv
│   ├── paired_index_errors.csv
│   ├── alignment_summary.csv
│   ├── index_correlations.csv
│   ├── index_preservation.csv
│   ├── index_best_ccc.csv
│   ├── index_largest_agreement_gaps.csv
│   ├── index_largest_normalized_errors.csv
│   ├── reconstruction_summary.csv
│   ├── rate_distortion.csv
│   └── pareto_front.csv
├── graphs/
│   ├── natural_class_distributions.png
│   ├── class_selection_sensitivity.png
│   ├── selected_class_distributions.png
│   ├── perch_padding.png
│   ├── payload_distortion.png
│   ├── index_preservation_heatmap_<dataset>.png
│   ├── index_scatter_<dataset>_<index>.png
│   ├── scatter_<dataset>_<index>.png
│   ├── rate_distortion_<dataset>.png
│   └── f1_vs_bitrate_<head>_<protocol>.{png,pdf}
└── logs/
```

`ffmpeg_metrics.csv` holds the single baseline and the FLAC, MP3, AAC, Opus and
LC3 conditions. `encodec_metrics.csv` holds only the three EnCodec conditions.
The analysis combines both files and compares every reconstruction with the
same baseline by `dataset + clip_id`.

The acoustic-index correlations include Pearson, Spearman and Lin's
concordance correlation coefficient (CCC). The rate-distortion tables keep
bitrate, Mel-SSIM, SNR and Mel-RMSE. `classification_noninferiority.csv` holds
the change in macro-F1 and balanced accuracy against the uncompressed baseline,
with bootstrap confidence intervals and the non-inferiority test at a 0.02
margin.

The `f1_vs_bitrate` figures plot the change in macro-F1 against effective
bitrate for the `mlp` head, under `train_orig_test_comp` and
`train_comp_test_comp`. The PDF copy is meant for LaTeX.

## Code layout

```text
src/codeco/
├── main.py               # Codeco: chains the stages
├── environment.py        # environment()
├── download_datasets.py  # datasets()
├── flops.py              # flops()
├── prepare_table.py      # prepare_baseline() and the fixed test examples
├── ffmpeg.py             # ffmpeg()
├── encodec.py            # encodec()
├── embeddings/           # embeddings()
│   ├── __init__.py       #   orchestration: BirdNET, then Perch
│   ├── __main__.py       #   command line
│   ├── birdnet.py        #   BirdNET backend
│   ├── perch.py          #   Perch backend
│   └── common.py         #   conditions, reconstruction, EnCodec pool, checkpoint, cache reuse
├── classify/             # classify()
│   ├── __init__.py       #   orchestration per model and head
│   ├── __main__.py       #   command line
│   └── common.py         #   classifiers, training and evaluation
├── analyze.py            # analyze()
├── graph.py              # graphs()
├── metrics.py            # acoustic indices v1 and reconstruction metrics
├── alignment.py          # signed normalized cross-correlation alignment
├── shared.py             # code shared by several stages: logging, checkpoint,
│                         #   clip loading, evaluation tasks (FFmpeg/EnCodec)
├── protocol.py, codec_config.py, corpora.py, provenance.py, codeco_path.py
```

`metrics.py` keeps its constants in commented blocks. The acoustic-index and
log-Mel values are frozen: changing them changes the results. The
acoustic-index version enters the FFmpeg and EnCodec run fingerprints, but the
log-Mel constants do not, so a deliberate change to them must bump
`IMPLEMENTATION_VERSION` in `ffmpeg.py` and `encodec.py`; otherwise cached
results computed with the old values would be reused.

Lint the code with:

```bash
uv run ruff check src/codeco
```

## Repository structure

```text
.
├── config/             # Manifest, protocol and experiment settings
├── data/               # Datasets, models, caches, checkpoints and tests
├── results/            # Human-readable scientific results
├── scripts/            # Auxiliary scripts (local FFmpeg LC3 build)
├── src/codeco/         # Pipeline implementation
├── pyproject.toml      # Project metadata and dependencies
├── uv.lock             # Reproducible dependency resolution
└── README.md
```

Large or reproducible directories under `data/` and `results/` should not be
versioned. The code, the configuration and the environment files determine the
reproducible execution of the experiment.
