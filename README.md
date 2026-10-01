# Medical SEEM — Thyroid & TN3K Segmentation

A medical-imaging fork of **SEEM** (*Segment Everything Everywhere all at Once*, Zou et al., NeurIPS 2023), extended for ultrasound thyroid nodule segmentation on the **THYROID_XL** and **TN3K** datasets.

The upstream X-Decoder + SEEM architecture is unchanged. Medical adaptation is layered on top via:

- **Adapter modules** in the Focal-L backbone and the pixel decoder (`USE_ADAPTER: True`, `ADAPTER_RATIO: 0.25`) — backbone weights stay frozen, only the adapters and decoder train.
- A **BGE-based adapter language encoder** (`adapter_encoder` + `BAAI/bge-large-en-v1.5`) replacing the vanilla CLIP text encoder.
- **Area-balanced sampling** (`BALANCE_SAMPLING`), **class-aware contrastive loss**, and a **boundary-aware point sampler** for thin/small nodule structures.
- **Semantic loss** branch for the multi-class thyroid setup (background / benign / malignant).

Branch `v1.0` is the active development branch; `main` mirrors upstream SEEM.

---

## Repository layout

| Area | Path |
| --- | --- |
| Entry point (train/eval) | `entry.py` |
| Pipeline | `pipeline/XDecoderPipeline.py` |
| Architecture | `modeling/architectures/seem_model_v1.py` |
| Decoder head | `modeling/interface/seem_v1.py` |
| Adapter lang encoder | `modeling/language/adapter_encoder.py` |
| Losses | `modeling/modules/criterion.py` |
| Configs (medical) | `configs/seem/seem_thyroid_*.yaml`, `configs/seem/seem_tn3k_*.yaml` |
| Dataset registration | `datasets/registration/register_thyroid_xl_semseg.py`, `register_tn3k.py` |
| Dataset mappers | `datasets/dataset_mappers/thyroid_xl_semseg_dataset_mapper.py`, `tn3k_dataset_mapper.py` |
| Evaluators | `datasets/evaluation/grounding_evaluation.py` |
| Training scripts | `train_*.sh` at the repo root |

---

## Installation

```bash
pip install -r assets/requirements/requirements.txt
pip install -r assets/requirements/requirements_custom.txt
# Custom CUDA ops (only needed for the deformable pixel decoder)
cd modeling/vision/encoder/ops && sh make.sh && cd -
```

Required environment variables before any run that touches standard datasets:

```bash
export DETECTRON2_DATASETS=/path/to/xdecoder_data
export DATASET=/path/to/xdecoder_data
export DATASET2=/path/to/xdecoder_data
export VLDATASET=/path/to/xdecoder_data
export PATH=$PATH:/path/to/xdecoder_data/coco_caption/jre1.8.0_321/bin
export PYTHONPATH=$PYTHONPATH:/path/to/xdecoder_data/coco_caption
```

See [INSTALL.md](assets/readmes/INSTALL.md) for the upstream installation notes.

---

## Pretrained checkpoint

All medical recipes start from the public SEEM-Focal-L SEEM_v1 checkpoint:

- `seem_focall_v1.pt` — [HuggingFace](https://huggingface.co/xdecoder/SEEM/blob/main/seem_focall_v1.pt)

Place it at the repo root (or anywhere — just point `RESUME_FROM` at it).

---

## Datasets

| Dataset | Registration name(s) | Image size | Task |
| --- | --- | --- | --- |
| **THYROID_XL** | `thyroid_xl_train_sem_seg`, `thyroid_xl_test_sem_seg` | 640 | Multi-class thyroid nodule segmentation (background / benign / malignant) |
| **TN3K** | `tn3k_train_fold{0..4}`, `tn3k_val_fold{0..4}` | 640 | Binary thyroid nodule segmentation, 5-fold CV |

Both datasets are registered through `datasets/registration/__init__.py`; the per-dataset `INPUT` block in each YAML (e.g. `THYROID_XL.INPUT.IMAGE_SIZE`) is what the dataset mapper reads.

---

## Single entry point

Every run — training or evaluation — goes through `entry.py`:

```bash
python entry.py {train|evaluate} \
    --conf_files <yaml> [<yaml> ...] \
    --overrides KEY VALUE KEY VALUE ...
```

- `--conf_files` accepts multiple YAMLs; later files override earlier (`utils/arguments.py`).
- `--overrides` is a flat `KEY VALUE` list. Values are coerced to the type already in the YAML (so `FP16 True` becomes a real bool). Dotted keys navigate nested dicts (e.g. `MODEL.DECODER.SPATIAL.ENABLED True`).
- Multi-GPU runs use `mpirun -n N`; world size is read from `OMPI_COMM_WORLD_SIZE`. Single-GPU runs work without `mpirun`.

`SAVE_DIR/<config_basename>_conf~/run_<N>/0000best/default/model_state_dict.pt` is where the best checkpoint lands; that is what every `evaluate_*.sh` script's `RESUME_FROM` points at.

---

## Training — best recipes

Both best runs use the adapter recipe (frozen backbone + frozen pixel decoder + trainable adapters), area-balanced sampling, the BGE adapter language encoder, and a boundary-aware point sampler.

### ThyroidXL (best run)

`train_balance_3_4_adapter_boundary.sh` — 4 GPUs, Focal-L backbone, 50 epochs:

```bash
pkill -9 -f "entry.py" 2>/dev/null
pkill -9 -f "mpirun"   2>/dev/null
sleep 2

export NCCL_BLOCKING_WAIT=1
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=1
export NCCL_TIMEOUT=1800
unset DISPLAY

NCCL_P2P_PXN_LEVEL=0 NCCL_DEBUG=INFO CUDA_VISIBLE_DEVICES=4,3,2,1 mpirun -n 4 python entry.py train \
    --conf_files configs/seem/seem_thyroid_pretrained_lang_encoder_adaptive_backbone_contrastive_balance_sampler_4_3_100_epoch_boundary_sample.yaml \
    --overrides \
    FP16 True \
    THYROID_XL.INPUT.IMAGE_SIZE 640 \
    TEST.BATCH_SIZE_TOTAL 4 \
    TRAIN.BATCH_SIZE_TOTAL 16 \
    SOLVER.MAX_NUM_EPOCHS 50 \
    EVAL_AT_START False \
    WEIGHT True \
    MODEL.DECODER.TOP_SPATIAL_LAYERS 10 \
    MODEL.DECODER.SPATIAL.ENABLED True \
    MODEL.DECODER.GROUNDING.ENABLED True \
    FIND_UNUSED_PARAMETERS True \
    ATTENTION_ARCH.SPATIAL_MEMORIES 32 \
    MODEL.DECODER.SPATIAL.MAX_ITER 5 \
    ATTENTION_ARCH.QUERY_NUMBER 3 \
    STROKE_SAMPLER.MAX_CANDIDATE 10 \
    RESUME_FROM ./seem_focall_v1.pt
```

Or just:

```bash
bash train_balance_3_4_adapter_boundary.sh
```

Key knobs in the config:
- `MODEL.BACKBONE.FOCAL.USE_ADAPTER: True`, `ADAPTER_RATIO: 0.25` — backbone adapters.
- `MODEL.ENCODER.USE_ADAPTER: True` — pixel-decoder adapters.
- `MODEL.TEXT.ARCH: adapter_encoder`, `HF_TAG: BAAI/bge-large-en-v1.5` — BGE-based language encoder.
- `SOLVER.FIX_PARAM: {backbone: True, lang_encoder: True, pixel_decoder: True}` with `IGNORE_FIX: [MLP_Adapter, Space_Adapter, gamma_adapter]` — freeze everything except adapters and decoder head.
- `DATALOADER.BALANCE_SAMPLING: True` with `BALANCE_SAMPLING_WEIGHTS: [4, 3]` — area-balanced sampling between the two foreground classes.
- Boundary-aware point sampler — controlled by `MODEL.DECODER.BOUNDARY_*` flags in the config.

### TN3K — two-stage, fold-finetuned (best run)

The TN3K best recipe **resumes from a ThyroidXL adapter checkpoint** and finetunes per fold. Train ThyroidXL first (above), then point `RESUME_FROM` at its best `model_state_dict.pt`.

`train_balance_semantic_tn3k_folds_boundary.sh`:

```bash
NCCL_P2P_PXN_LEVEL=0 NCCL_DEBUG=INFO CUDA_VISIBLE_DEVICES=4,3,2,1 mpirun -n 4 python entry.py train \
    --conf_files configs/seem/seem_tn3k_pretrained_lang_encoder_adaptive_backbone_contrastive_balance_sampler_semantic_loss_fold_boundary.yaml \
    --overrides \
    FP16 True \
    EVAL_AT_START True \
    THYROID_XL.INPUT.IMAGE_SIZE 640 \
    TEST.BATCH_SIZE_TOTAL 4 \
    TRAIN.BATCH_SIZE_TOTAL 16 \
    SOLVER.MAX_NUM_EPOCHS 50 \
    WEIGHT True \
    MODEL.DECODER.COST_SPATIAL.CLASS_WEIGHT 1.0 \
    MODEL.DECODER.COST_SPATIAL.MASK_WEIGHT 1.0 \
    MODEL.DECODER.COST_SPATIAL.DICE_WEIGHT 1.0 \
    MODEL.DECODER.TOP_SPATIAL_LAYERS 10 \
    MODEL.DECODER.SPATIAL.ENABLED True \
    MODEL.DECODER.GROUNDING.ENABLED True \
    FIND_UNUSED_PARAMETERS True \
    ATTENTION_ARCH.SPATIAL_MEMORIES 32 \
    MODEL.DECODER.SPATIAL.MAX_ITER 5 \
    ATTENTION_ARCH.QUERY_NUMBER 3 \
    STROKE_SAMPLER.MAX_CANDIDATE 10 \
    RESUME_FROM ./data/output/pretrained_lang_encoder_adaptive_backbone_contrastive_balance_sampler_semantic_loss/seem_thyroid_pretrained_lang_encoder_adaptive_backbone_contrastive_balance_sampler_semantic_loss.yaml_conf~/run_2/0000best/default/model_state_dict.pt
```

Or:

```bash
bash train_balance_semantic_tn3k_folds_boundary.sh
```

The config trains on `tn3k_train_fold3` / evaluates on `tn3k_val_fold3` by default. To run a different fold, pass an override:

```bash
bash train_balance_semantic_tn3k_folds_boundary.sh \
    DATASETS.TRAIN '["tn3k_train_fold0"]' \
    DATASETS.TEST  '["tn3k_val_fold0"]'
```

(or edit the YAML — anything passed in `--overrides` works for these keys too).

---

## Evaluation

Single-checkpoint evaluation pattern (mirrors the `evaluate_*.sh` scripts):

```bash
python entry.py evaluate \
    --conf_files configs/seem/<config>.yaml \
    --overrides \
        WEIGHT True \
        RESUME_FROM <path/to/model_state_dict.pt> \
        TEST.BATCH_SIZE_TOTAL 1 \
        MODEL.DECODER.TEST.SAVE_IMAGE True \
        MODEL.DECODER.TEST.SAVE_DIR <out_dir>
```

A ready-made wrapper for the ThyroidXL adapter recipe lives at `evaluate_balance_3_4_adapter.sh`; TN3K analogues live next to it.

---

## Notes & gotchas

- `train_logs.txt` is **deleted at the start of every run** — don't store anything in it you want to keep.
- `entry.py` only knows the `xdecoder` trainer (`TRAINER: xdecoder`). All medical configs reuse it.
- `FIND_UNUSED_PARAMETERS: True` is required when partial freezing leaves disconnected graph branches under DDP — every medical recipe sets it.
- If `mpirun` hangs at startup and you have a TensorBoard server on port 6006, `touch ~/.Xauthority` — NVIDIA libs probe X displays and stall on the TB port otherwise.
- The Java-based coco-caption evaluator needs Java on `PATH` (see env vars above); captioning eval will silently skip metrics if not.

---

## Upstream references

This project is built on top of:

- **SEEM** (Zou et al., NeurIPS 2023) — [paper](https://arxiv.org/pdf/2304.06718.pdf) · [original repo](https://github.com/UX-Decoder/Segment-Everything-Everywhere-All-At-Once)
- **X-Decoder** — generalist decoder for pixel + image + language tasks
- **Focal-L** backbone — [FocalNet](https://github.com/microsoft/FocalNet)
- **BGE** — [BAAI/bge-large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5)

If you use this code, please also cite the upstream SEEM paper.
