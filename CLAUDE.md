# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository context

This is a fork of SEEM (Segment Everything Everywhere All at Once) on the `v1.0` branch, extended for **medical image segmentation** — primarily thyroid (THYROID_XL, TN3K) and polyp (NeoDB) datasets. Most active development happens in `configs/seem/seem_thyroid_*`, `configs/seem/seem_polyp_*`, `configs/seem/seem_tn3k_*` plus the matching dataset registration / mapper / evaluator files. Upstream X-Decoder + SEEM architectures are intact; medical work is layered on top by config + new dataset registrations rather than forks of the model code.

Branch `v1.0` is the working branch (NOT `main`). The latest commit `medical SEEM` introduces the medical extensions.

## Single entry point

Everything (training, evaluation) goes through `entry.py`:

```bash
python entry.py {train|evaluate} --conf_files <yaml...> --overrides KEY VALUE KEY VALUE ...
```

- `--conf_files` accepts multiple YAMLs; later files override earlier (see `utils/arguments.py`).
- `--overrides` is a flat KEY VALUE list. Values are coerced to the type already present in the YAML (so `FP16 True` becomes a real bool). Dotted keys (e.g. `MODEL.DECODER.SPATIAL.ENABLED`) navigate nested dicts.
- Distributed runs use `mpirun -n N`; the world size is read from `OMPI_COMM_WORLD_SIZE`. Single-GPU runs work without mpirun.
- `train_logs.txt` is deleted at the start of every run — don't store anything there you want to keep.
- `entry.py` only knows the `xdecoder` trainer (`opt['TRAINER']` must be `xdecoder`). All medical SEEM configs reuse this trainer.

## Common commands

Reproducing existing experiments — there are dozens of `train_*.sh` / `evaluate_*.sh` scripts at the repo root that wrap `entry.py` with a specific config + override block. Examples:

```bash
# Thyroid baseline (4 GPUs)
bash train_baseline.sh

# Thyroid SEEM with adapter + balance sampler (the main "good" recipe)
bash train_balance_3_4_adapter.sh

# Polyp finetune
bash train_polyp_adapter.sh

# Evaluate against a saved checkpoint (paths are hardcoded inside)
bash evaluate.sh
bash evaluate_balance_3_4_adapter.sh
```

When writing a new run, start by copying the closest existing `*.sh` and editing the config path, `RESUME_FROM`, `CUDA_VISIBLE_DEVICES`, and any override knobs — don't try to invoke `entry.py` from scratch.

Single-checkpoint evaluation pattern (see `evaluate.sh`):

```bash
python entry.py evaluate \
  --conf_files configs/seem/<config>.yaml \
  --overrides WEIGHT True \
              RESUME_FROM <path/to/model_state_dict.pt> \
              TEST.BATCH_SIZE_TOTAL 1 \
              MODEL.DECODER.TEST.SAVE_IMAGE True \
              MODEL.DECODER.TEST.SAVE_DIR <out_dir>
```

Demo: `bash assets/scripts/run_demo.sh` (installs deps then `python demo/seem/app.py`).

## Required environment setup

Install (from `assets/readmes/INSTALL.md`):

```bash
pip install -r assets/requirements/requirements.txt
pip install -r assets/requirements/requirements_custom.txt
# Custom CUDA ops — only needed if training the deformable vision encoder
cd modeling/vision/encoder/ops && sh make.sh && cd -
```

Required env vars before any run touching standard datasets:

```bash
export DETECTRON2_DATASETS=/pth/to/xdecoder_data
export DATASET=/pth/to/xdecoder_data
export DATASET2=/pth/to/xdecoder_data
export VLDATASET=/pth/to/xdecoder_data
export PATH=$PATH:/pth/to/xdecoder_data/coco_caption/jre1.8.0_321/bin
export PYTHONPATH=$PYTHONPATH:/pth/to/xdecoder_data/coco_caption
```

## Architecture (the parts you need to read multiple files to grok)

The model is assembled in three layers; understand them in this order:

1. **`modeling/architectures/`** — top-level model classes registered via a name-based registry (`build.py`). `MODEL.NAME` in YAML selects which class to instantiate. The medical configs use `seem_model_v1` (`seem_model_v1.py`); v0 and `seem_model_demo` exist for legacy/inference. `build_model(opt)` looks up `_model_entrypoints[opt['MODEL']['NAME']]` — adding a new architecture means adding a `@register_model`-decorated class and importing it from `architectures/__init__.py`.

2. **`modeling/body/xdecoder_head.py`** — the shared head wired up by all SEEM/X-Decoder architectures. Composes:
   - **`modeling/vision/backbone/`** (focal, davit, swin, sam, etc., chosen by `MODEL.BACKBONE.NAME`)
   - **`modeling/vision/encoder/`** (pixel decoder; deformable variant uses the custom CUDA ops in `encoder/ops/`)
   - **`modeling/interface/`** (the query decoder — `seem_v1.py` is current, `seem_v0.py` legacy, `xdecoder.py` for X-Decoder configs). The `prototype/attention_data_struct_seemv1.py` defines the multi-task attention routing inside the decoder.
   - **`modeling/language/`** (`vlpencoder.py` is the default; medical configs flip `MODEL.TEXT.ARCH` to `adapter_encoder` for the BGE-based adapter language encoder).

3. **`modeling/modules/`** — `criterion.py` (multi-task loss), `matcher.py` (Hungarian matching for queries↔GT), `point_features.py` (point-sample loss). Loss weights are config-driven (`MODEL.DECODER.COST_*`, `MODEL.DECODER.*_WEIGHT`).

The orchestration plumbing:

- **`pipeline/XDecoderPipeline.py`** is the only pipeline (`PIPELINE: XDecoderPipeline` in every config). It owns model build, dataloader build, and per-step forward/eval. The trainer talks to it, not to the model directly.
- **`trainer/`** has three layers: `distributed_trainer.py` → `default_trainer.py` → `xdecoder_trainer.py`. The XDecoder trainer adds the optimizer/scheduler logic (param groups, `SOLVER.FIX_PARAM` to freeze backbone/lang_encoder/pixel_decoder, `SOLVER.LR_MULTIPLIER` for per-module LR scaling).
- **`datasets/build.py`** assembles loaders. `LOADER.JOINT: True` enables the multi-dataset `JointLoader` (key dataset set by `LOADER.KEY_DATASET`).
- **`datasets/registration/__init__.py`** is the registration manifest — every dataset must be imported here to be visible. Medical additions: `register_thyroid_xl_semseg`, `register_polyp_neod_semseg`, `register_tn3k`.
- **`datasets/dataset_mappers/`** holds per-dataset mappers; medical-specific ones include `thyroid_xl_semseg_dataset_mapper.py` and `polyp_neod_semseg_dataset_mapper.py`. Adding a dataset = registration file + dataset mapper + entry in both `__init__.py` files.
- **`datasets/evaluation/`** holds task-specific evaluators (`grounding_evaluation_polyp.py` is the medical-specific one).

## Config conventions worth knowing

- `RESUME_FROM` is the path to the pretrained / previous checkpoint (`.pt`); `WEIGHT True` means load weights, `RESUME True` additionally restores optimizer state.
- `SAVE_DIR` (e.g. `./data/output/<run_name>`) gets `run_<N>/` subdirs. Best checkpoints land under `<SAVE_DIR>/<config_basename>_conf~/run_<N>/0000best/default/model_state_dict.pt` — that's what eval scripts point `RESUME_FROM` at.
- Toggling between recipes is mostly: change `--conf_files`, then a small `--overrides` block. Don't edit the YAMLs in-place for one-off experiments — pass overrides instead, and that's also why the override key path navigation in `utils/arguments.py` matters.
- Frozen-module training is critical for medical finetuning: `SOLVER.FIX_PARAM.backbone True`, `SOLVER.FIX_PARAM.lang_encoder True`, `SOLVER.FIX_PARAM.pixel_decoder True` is the default in most medical recipes.
- `FIND_UNUSED_PARAMETERS True` is required when partial freezing leaves disconnected graph branches under DDP; nearly every medical config sets it.

## Things to avoid

- Don't touch `Mask2Former/` or `coco-caption/` — they're vendored third-party code.
- Don't add a new model by editing existing architecture files; add a new file under `modeling/architectures/`, decorate with `@register_model`, import from `__init__.py`. Same pattern for backbones (`modeling/vision/backbone/`), language encoders (`modeling/language/`), and dataset mappers.
- The `coco-caption` evaluator needs Java on `PATH` (see env vars above) — captioning eval will silently skip metrics otherwise.
