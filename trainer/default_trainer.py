# --------------------------------------------------------
# X-Decoder -- Generalized Decoding for Pixel, Image, and Language
# Copyright (c) 2022 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Modified by Xueyan Zou (xueyan@cs.wisc.edu)
# --------------------------------------------------------

from datetime import datetime
import time
import os
import sys
import importlib
import json
import random
import wandb
import logging
import numpy as np
import copy
import contextlib
import shutil
from typing import Any, Callable, Union
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from mpi4py import MPI
from infinibatch import iterators

from .distributed_trainer import DistributedTrainer
from .utils_trainer import UtilsTrainer
from .utils.misc import *
from .utils.serialization import JSONEncoder, filter_jsonable

logger = logging.getLogger(__name__)

def find_nested_values_gen(data, search_key):
    if isinstance(data, dict):
        for key, value in data.items():
            if key == search_key:
                yield value
            if isinstance(value, (dict, list)):
                yield from find_nested_values_gen(value, search_key)

    elif isinstance(data, list):
        for item in data:
            yield from find_nested_values_gen(item, search_key)


def find_nested_values_by_suffix(data, suffix):
    """Yield every leaf value whose key endswith `suffix`. Used to grab all
    cIoU variants (cIoU, benign_cIoU, malignant_cIoU, ...) for the
    best-checkpoint metric."""
    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(key, str) and key.endswith(suffix) and isinstance(value, (int, float)):
                yield float(value)
            if isinstance(value, (dict, list)):
                yield from find_nested_values_by_suffix(value, suffix)
    elif isinstance(data, list):
        for item in data:
            yield from find_nested_values_by_suffix(item, suffix)


class DefaultTrainer(UtilsTrainer, DistributedTrainer):

    def __init__(self, opt):
        """
        Set up the task the model is being trained for.
        """
        logger.info(f"Initializing DefaultTrainer")
        super().__init__(opt)
        base_name = 'base_dir'
        base_path =  os.path.join(self.opt['base_path'], '__init__.py')
        spec = importlib.util.spec_from_file_location(base_name, base_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[base_name] = module
        spec.loader.exec_module(module)
        logger.info(f"Imported {base_name} at base_path {self.opt['base_path']}")

        pipeline_module = importlib.import_module(f"base_dir.pipeline.{self.opt['PIPELINE']}")
        pipeline_class = getattr(pipeline_module, self.opt['PIPELINE'])
        logger.info(f"Pipeline for training: {self.opt['PIPELINE']}")
        self.pipeline = pipeline_class(self.opt)

    def eval(self, ):
        logger.info('-----------------------------------------------')
        logger.info("Evaluating model ... ")
        self.mode = "eval"

        # self.model_names, self.raw_models, self.criteria = self.pipeline.set_up_model()
        self.raw_models = self.pipeline.initialize_model()
        self.model_names = self.raw_models.keys()

        # move models to the device
        for module_name in self.model_names:
            self.raw_models[module_name].to(self.opt['device'])

        # load model during evaluation
        # print(f"WEIGHT: {self.opt['WEIGHT']}")
        # print(f"RESUME_FROM: {self.opt['RESUME_FROM']}")
        if self.opt['WEIGHT'] and os.path.isfile(self.opt['RESUME_FROM']):
            model_path = self.opt['RESUME_FROM'] 
            print(f"Loading model from {model_path}")
            self.load_model(model_path)
        else:
            raise ValueError(f"Model not found: {model_path}")

        results = self._eval_on_set(self.save_folder)
        return results

    def _eval_on_set(self, save_folder):
        logger.info(f"Evaluation start ...")
        if self.opt['FP16']:
            from torch.cuda.amp import autocast
            with autocast():
                results = self.pipeline.evaluate_model(self, save_folder)
        else:        
            results = self.pipeline.evaluate_model(self, save_folder)
        if self.opt['rank'] == 0:
            logger.info(results)
        return results

    def compute_loss(self, forward_func, batch):

        def forward(func, trainer, batch):
            if self.opt['FP16']:
                from torch.cuda.amp import autocast
                with autocast():
                    loss = func(trainer, batch)
            else:
                loss = func(trainer, batch)
            return loss

        loss = forward(forward_func, self, batch)
        return loss

    def backward_loss(self, loss, model_names=['default']):  # noqa: E252

        def backward(loss_tensor):
            if self.opt['FP16']:
                self.grad_scaler.scale(loss_tensor).backward()
            else:
                loss_tensor.backward()
            
        if self.grad_acc_steps > 1:
            loss = loss / self.grad_acc_steps

        backward(loss)
        return loss

    def update_model(self, model_name='default'):
        # Capture per-step gradient norms on tracked parameters BEFORE
        # optimizer.step() / zero_grad clear them. See _init_param_tracking.
        # Cheap when not enabled (no-op if accumulator absent).
        self._capture_step_grads(model_name)

        if self.opt['FP16']:
            self.grad_scaler.unscale_(self.optimizers[model_name])
            self.grad_scaler.step(self.optimizers[model_name])
        else:
            self.optimizers[model_name].step()

        self.optimizers[model_name].zero_grad()
        self.train_params['optim_steps'][model_name] += 1
        self.lr_schedulers[model_name].step()

        # ---- Clamp logit_scale (the CLIP-style temperature) ----------------
        # Set either MODEL.TEXT.LOGIT_SCALE_MAX (raw, in nats) or
        # MODEL.TEXT.LOGIT_SCALE_MAX_EXP (exp(logit_scale), aka temperature).
        # EXP wins if both set. Both default to None → no clamp.
        # Mirrors the eval-time override in XDecoderPipeline so the same
        # numbers can be used in both places.
        self._clamp_logit_scale(model_name)

        if self.opt.get('USE_EMA', False):
            self.update_ema_model(model_name)

    # ------------------------------------------------------------------ #
    # Per-epoch parameter / gradient debug log                           #
    # ------------------------------------------------------------------ #
    # Diagnostic for "is the model actually learning?". Captures, per
    # tracked parameter, per epoch:
    #   - data L2 norm + L2 distance from epoch-0 init (is it moving?)
    #   - per-step grad norm: mean, max, fraction-of-steps-with-zero-grad
    #     (is gradient actually reaching it?)
    #   - LR per param group (is the optimizer using it?)
    # Also dumps per-loss-component running averages so we can see if any
    # loss is silently dominating or silently zero.
    #
    # Tracked params are picked by substring match — `class_embed`,
    # `mask_embed`, `lang_encoder.adapter`, `lang_encoder.logit_scale`.
    # Output: <save_folder>/param_debug.csv, one row per epoch.
    def _init_param_tracking(self):
        """Snapshot initial state of tracked parameters; set up grad accumulators.

        Idempotent and rank-aware: only the rank-0 process maintains the
        actual snapshot/accumulator, but all ranks need the attribute to
        exist (as None) so the per-step hook is a cheap no-op on non-zero
        ranks.
        """
        self._param_track = {}
        self._grad_norm_acc = {}
        self._loss_step_acc = {}  # loss_name -> [values this epoch]

        if self.opt.get('rank', 0) != 0:
            return
        if not hasattr(self, 'raw_models') or 'default' not in self.raw_models:
            return

        # `raw_models['default']` is a BaseModel wrapper; the real net is
        # under `.model`. Iterate the wrapper so we get full dotted names
        # that match the optimizer's param_groups view.
        track_patterns = [
            'sem_seg_head.predictor.class_embed',
            'sem_seg_head.predictor.mask_embed',
            'sem_seg_head.predictor.lang_encoder.adapter',
            'sem_seg_head.predictor.lang_encoder.logit_scale',
        ]
        for name, param in self.raw_models['default'].named_parameters():
            if not any(pat in name for pat in track_patterns):
                continue
            self._param_track[name] = {
                'init_norm': float(param.data.norm().item()),
                'init_clone': param.data.detach().cpu().clone(),
                'requires_grad': bool(param.requires_grad),
                'shape': tuple(param.shape),
            }
            self._grad_norm_acc[name] = []
            logger.info(
                f"[param-track] {name}: shape={tuple(param.shape)}, "
                f"init_norm={self._param_track[name]['init_norm']:.4f}, "
                f"trainable={param.requires_grad}"
            )

    def _capture_step_grads(self, model_name):
        """Per-optim-step: record current grad norm of each tracked param.

        Called from update_model BEFORE optimizer.step (so grads are still
        present). Cheap when tracking is disabled (the attribute checks
        short-circuit).
        """
        acc = getattr(self, '_grad_norm_acc', None)
        if not acc:
            return
        if self.opt.get('rank', 0) != 0:
            return
        for name, param in self.raw_models[model_name].named_parameters():
            if name not in acc:
                continue
            if param.grad is None:
                acc[name].append(0.0)
            else:
                acc[name].append(float(param.grad.detach().norm().item()))

        # Also snapshot the current step's loss values, so we can compute
        # per-epoch means of loss components without conflating with the
        # running-from-start averages in LossMeter.
        if hasattr(self, 'train_loss'):
            for ln, meter in self.train_loss.losses.items():
                self._loss_step_acc.setdefault(ln, []).append(float(meter.val))

    def _dump_param_debug_log(self, epoch):
        """End-of-epoch dump: write one CSV row with grad/data/LR stats.

        Output path: <save_folder>/param_debug.csv. Header is written
        once; subsequent epochs append. Rank-0 only.
        """
        if self.opt.get('rank', 0) != 0:
            return
        if not getattr(self, '_param_track', None):
            return

        import csv as _csv

        model = self.raw_models['default']
        row = {'epoch': int(epoch)}

        # LR per scheduler. With one optimizer per model_name and multiple
        # param groups, we summarize as min / max / mean (lets you spot a
        # frozen group with lr=0).
        sched = self.lr_schedulers.get('default') if hasattr(self, 'lr_schedulers') else None
        if sched is not None:
            try:
                last_lr = list(sched.get_last_lr())
                if last_lr:
                    row['lr_min'] = min(last_lr)
                    row['lr_max'] = max(last_lr)
                    row['lr_mean'] = sum(last_lr) / len(last_lr)
                    row['lr_n_groups'] = len(last_lr)
            except Exception:
                pass

        # Per-tracked-param stats.
        for name, param in model.named_parameters():
            if name not in self._param_track:
                continue
            track = self._param_track[name]
            cur_data_norm = float(param.data.norm().item())
            try:
                delta_norm = float(
                    (param.data.detach().cpu() - track['init_clone']).norm().item()
                )
            except RuntimeError:
                # Shape mismatch shouldn't happen, but be defensive.
                delta_norm = float('nan')
            grads = self._grad_norm_acc.get(name, [])
            mean_g = (sum(grads) / len(grads)) if grads else 0.0
            max_g = max(grads) if grads else 0.0
            zero_g = sum(1 for g in grads if g == 0.0)
            # Short key (strip the verbose prefix) for CSV column names.
            key = (name
                   .replace('sem_seg_head.predictor.', '')
                   .replace('lang_encoder.', 'le_')
                   .replace('.', '_'))
            row[f'{key}__data_norm'] = cur_data_norm
            row[f'{key}__delta_from_init'] = delta_norm
            row[f'{key}__init_norm'] = track['init_norm']
            row[f'{key}__grad_mean'] = mean_g
            row[f'{key}__grad_max'] = max_g
            row[f'{key}__steps_with_zero_grad'] = zero_g
            row[f'{key}__total_steps'] = len(grads)
            row[f'{key}__requires_grad'] = int(track['requires_grad'])
            # Reset accumulator for next epoch.
            self._grad_norm_acc[name] = []

            # For logit_scale (scalar), also dump the current raw value
            # and its exp — easiest place to see if it's drifting.
            if 'logit_scale' in name and param.numel() == 1:
                v = float(param.data.item())
                row[f'{key}__value'] = v
                try:
                    row[f'{key}__exp'] = float(np.exp(v))
                except Exception:
                    pass

        # Per-loss-component stats: mean of THIS epoch's per-step values
        # (separate from LossMeter's cumulative-from-start average). Lets
        # you see if a loss is silently zero.
        for ln, vals in self._loss_step_acc.items():
            if vals:
                row[f'loss_{ln}__epoch_mean'] = sum(vals) / len(vals)
                row[f'loss_{ln}__epoch_max'] = max(vals)
                row[f'loss_{ln}__epoch_min'] = min(vals)
        # Reset for next epoch.
        self._loss_step_acc = {}

        # Write CSV. We accumulate keys across epochs (new loss components
        # may appear at later layers), so use DictWriter with extrasaction
        # 'ignore' and re-read the header if needed.
        os.makedirs(self.save_folder, exist_ok=True)
        log_path = os.path.join(self.save_folder, 'param_debug.csv')
        write_header = not os.path.exists(log_path)
        try:
            # If the file exists, re-use its header order. If new keys
            # appeared this epoch that aren't in the header, append them.
            if not write_header:
                with open(log_path, 'r') as f:
                    existing_header = f.readline().strip().split(',')
                missing = [k for k in row.keys() if k not in existing_header]
                if missing:
                    # New columns showed up — rewrite header by reading
                    # existing rows and re-emitting with extended header.
                    with open(log_path, 'r') as f:
                        _ = f.readline()
                        existing_rows = list(_csv.DictReader(
                            f, fieldnames=existing_header
                        ))
                    full_header = existing_header + missing
                    with open(log_path, 'w', newline='') as f:
                        w = _csv.DictWriter(f, fieldnames=full_header)
                        w.writeheader()
                        for r in existing_rows:
                            w.writerow(r)
                    existing_header = full_header
                with open(log_path, 'a', newline='') as f:
                    w = _csv.DictWriter(
                        f, fieldnames=existing_header, extrasaction='ignore'
                    )
                    w.writerow(row)
            else:
                with open(log_path, 'w', newline='') as f:
                    w = _csv.DictWriter(f, fieldnames=list(row.keys()))
                    w.writeheader()
                    w.writerow(row)
            logger.info(f"[param-track] appended row to {log_path}")
        except Exception as e:
            logger.warning(f"[param-track] failed to write CSV: {e}")

    def _clamp_logit_scale(self, model_name='default'):
        """Clamp the lang_encoder's logit_scale during training.

        Two config knobs (under MODEL.TEXT):
          - LOGIT_SCALE_MAX_EXP / LOGIT_SCALE_MAX: the ceiling (EXP wins).
          - LOGIT_SCALE_CLAMP_WARMUP_EPOCHS (default 0): number of training
            epochs to skip the clamp at the start. Useful for from-scratch
            training where early epochs need temperature growth to make the
            grounding loss's contribution to embedding separation gradient
            non-trivial. After warmup, the clamp is enforced every step.

        When both ceiling knobs are unset, this function is a no-op.
        """
        import math
        text_cfg = self.opt.get('MODEL', {}).get('TEXT', {}) or {}
        max_exp = text_cfg.get('LOGIT_SCALE_MAX_EXP', None)
        max_raw = text_cfg.get('LOGIT_SCALE_MAX', None)
        if max_exp is not None:
            max_value = math.log(float(max_exp))
        elif max_raw is not None:
            max_value = float(max_raw)
        else:
            return  # no clamp configured

        # Warmup gating: count epochs that have completed updates so far. We
        # use train_params['updates_per_epoch'] and the running optim step to
        # infer the current epoch (cheap; avoids plumbing epoch through).
        warmup_epochs = int(text_cfg.get('LOGIT_SCALE_CLAMP_WARMUP_EPOCHS', 0))
        if warmup_epochs > 0:
            updates_per_epoch = max(
                int(self.train_params.get('updates_per_epoch', 1) or 1), 1
            )
            cur_step = int(self.train_params.get('optim_steps', {}).get(model_name, 0))
            cur_epoch = cur_step // updates_per_epoch
            if cur_epoch < warmup_epochs:
                # During warmup we still want to LOG once per epoch what the
                # natural value is, so users can see the trajectory and
                # decide whether their cap is sensible.
                if cur_step % updates_per_epoch == 0 and self.opt.get('rank', 0) == 0:
                    wrapper = self.raw_models[model_name]
                    inner = getattr(wrapper, 'model', wrapper)
                    try:
                        ls = inner.sem_seg_head.predictor.lang_encoder.logit_scale
                        logger.info(
                            f"[logit_scale clamp warmup] epoch {cur_epoch}/"
                            f"{warmup_epochs}: skipping clamp; current "
                            f"logit_scale={ls.item():.4f} (exp={math.exp(ls.item()):.2f}), "
                            f"cap would be {max_value:.4f} (exp={math.exp(max_value):.2f})"
                        )
                    except AttributeError:
                        pass
                return  # don't clamp during warmup

        # raw_models[model_name] is a BaseModel wrapper; the real net is at
        # `.model`. Fall back to the wrapper for plain nn.Modules.
        wrapper = self.raw_models[model_name]
        inner = getattr(wrapper, 'model', wrapper)
        try:
            ls = inner.sem_seg_head.predictor.lang_encoder.logit_scale
        except AttributeError:
            # Lang encoder might not exist on every architecture; silently skip
            # rather than spamming warnings every step.
            return

        with torch.no_grad():
            ls.clamp_(max=max_value)

    def _dump_epoch_log(self, epoch, results, logit_scale_value):
        """Append one JSON line per epoch to <save_folder>/epoch_log.jsonl.

        Each line carries: epoch index, the full evaluator output (so every
        metric the evaluator reports is preserved), the per-dataset cosine
        similarity matrix between class text embeddings (already produced by
        XDecoderPipeline.evaluate_model), the class-name axis for that
        matrix, a flat `metrics` sub-dict with the headline scalars used
        downstream for plotting (f1, cIoU, mIoU + cos(benign, malignant)),
        and a top-level `class_embed_diag` section that surfaces the
        SupCon-relevant query-class-embed cosines emitted by the polyp
        evaluator (intra/inter pair cos, centroid cos, separation, pool
        counts). Those numbers also live inside `metrics[dataset]` under
        the `grounding.class_embed_*` prefix, but the dedicated section
        makes them trivial to find when scanning or plotting.

        Rank-0 only — the caller already gates on rank.
        """
        try:
            from modeling.utils.misc import get_class_names
        except Exception:
            get_class_names = lambda _n: None  # noqa: E731 — degrade gracefully

        record = {
            'epoch': int(epoch),
            'logit_scale': logit_scale_value,
            'logit_scale_exp': (float(np.exp(logit_scale_value))
                                if logit_scale_value is not None else None),
            'results': results,
            'class_names': {},
            'cosine': {},
            'metrics': {},
            # Top-level surfacing of the eval-time SupCon diagnostic. Populated
            # below by sniffing `class_embed_*` keys out of the grounding
            # results block per dataset. Kept separate from `cosine` (which
            # is the text-embedding similarity matrix) so the two question
            # surfaces — "are the text vectors separated?" vs "are the
            # query class_embeds separated?" — don't get confused.
            'class_embed_diag': {},
        }

        # results keys look like "<dataset>/<eval_type>" and "<dataset>/similarity".
        # Walk once, pair similarity ↔ metrics by dataset prefix.
        for key, value in results.items():
            if not isinstance(key, str) or '/' not in key:
                continue
            dataset_label, kind = key.split('/', 1)
            if kind == 'similarity':
                names = get_class_names(dataset_label) or []
                record['class_names'][dataset_label] = list(names)
                record['cosine'][dataset_label] = value
                # Pairwise cos for every class pair, named for readability.
                if value and len(value) == len(names):
                    pair_map = {}
                    for i in range(len(names)):
                        for j in range(i + 1, len(names)):
                            pair_map[f"{names[i]}__{names[j]}"] = float(value[i][j])
                    record['metrics'].setdefault(dataset_label, {})['cos_pairs'] = pair_map
                    # Convenience: cos(benign, malignant) if both present.
                    try:
                        i_b = names.index('benign')
                        i_m = names.index('malignant')
                        record['metrics'][dataset_label]['cos_benign_malignant'] = float(value[i_b][i_m])
                    except ValueError:
                        pass
            else:
                # eval-type payload, e.g. {'grounding': {...}}. Flatten the
                # inner block (grounding / sem_seg / ...) and keep all scalars.
                # Also peel off the class_embed_* family into a dedicated
                # `class_embed_diag[dataset]` bucket — same numbers, easier
                # to find than under `metrics[dataset]['grounding.class_embed_*']`.
                flat = {}
                ce_diag = {}
                if isinstance(value, dict):
                    for inner_k, inner_v in value.items():
                        if isinstance(inner_v, dict):
                            for m_k, m_v in inner_v.items():
                                if isinstance(m_v, (int, float)):
                                    flat[f"{inner_k}.{m_k}"] = float(m_v)
                                    if isinstance(m_k, str) and m_k.startswith('class_embed_'):
                                        # Strip the redundant `class_embed_` prefix
                                        # since the section name already says it.
                                        # e.g. `class_embed_intra_cos_class_0` →
                                        # `intra_cos_class_0`.
                                        short_k = m_k[len('class_embed_'):]
                                        ce_diag[short_k] = float(m_v)
                if flat:
                    record['metrics'].setdefault(dataset_label, {}).update(flat)
                if ce_diag:
                    record['class_embed_diag'][dataset_label] = ce_diag

        os.makedirs(self.save_folder, exist_ok=True)
        log_path = os.path.join(self.save_folder, 'epoch_log.jsonl')
        try:
            with open(log_path, 'a') as f:
                f.write(json.dumps(record, cls=JSONEncoder) + '\n')
            logger.info(f"[epoch {epoch}] appended eval+cos log to {log_path}")
        except Exception as e:
            logger.warning(f"[epoch {epoch}] failed to append epoch log: {e}")

    def update_ema_model(self, model_name='default'):
        ema_decay = self.opt.get('EMA_DECAY', 0.999)
        with torch.no_grad():
            msd = self.raw_models[model_name].state_dict()
            esd = self.ema_models[model_name].state_dict()
            for k, ema_v in esd.items():
                model_v = msd[k].detach()
                if ema_v.dtype.is_floating_point:
                    # logger.info(f"Updating EMA model for {k}")
                    ema_v.mul_(ema_decay).add_(model_v, alpha=(1. - ema_decay))
                else:
                    ema_v.copy_(model_v)

    def train_step(self, batch):
        # labels = np.concatenate([np.array(b['labels']) for b in batch], axis=0)
        # print(np.unique(labels, return_counts=True))

        self.grad_acc_batches.append(batch) # support batch accumulation

        if self.is_gradient_accumulation_boundary():
            # set all modules and criteria into training mode
            for model_name in self.model_names:
                self.models[model_name].train()

            assert len(self.grad_acc_batches) == self.grad_acc_steps

            total_batch_sample = 0
            for batch_index, batch in enumerate(self.grad_acc_batches):

                loss_info, sample_size_info, extra_info = \
                    self.pipeline.forward_step(self,
                                            batch,
                                            self.grad_acc_batches,
                                            batch_index,
                                            is_distributed=(self.opt['world_size'] > 1))

                self.train_loss.update_iter(loss_info)
                total_batch_sample += sample_size_info['num_samples']

            if self.opt['FP16']:
                # Update GradScaler after an effective batch
                self.grad_scaler.update()

            # update losses and item counts of an effective batch to the AverageMeters
            if self.opt['world_size'] > 1:
                total_batch_sample = torch.tensor(total_batch_sample).to(self.opt['device'])
                torch.distributed.all_reduce(total_batch_sample, torch.distributed.ReduceOp.SUM)
                total_batch_sample = total_batch_sample.item()

            self.train_params['total_batch_size'] += total_batch_sample
            self.grad_acc_batches = []

        self.train_params['num_updates'] += 1
        
    def init_train(self):
        self.mode = "train"
        logger.info('-------------------------------------------------------')
        logger.info("Training on rank: {}".format(self.opt['rank']))

        self.raw_models = self.pipeline.initialize_model()
        self.model_names = list(self.raw_models.keys())

        # move models to the device
        for module_name in self.model_names:
            self.raw_models[module_name].to(self.opt['device'])

        self.train_dataloaders = self.pipeline.get_dataloaders(self, 'train', is_evaluation=False)
        self.train_params = {
                             "updates_per_epoch": len(self.train_dataloaders),
                             "total_batch_size": 0,
                             "num_updates": 0,
                             "optim_steps": {module_name: 0 for module_name in self.model_names},
                             "start_epoch_idx": 0,
                             "start_batch_idx": 0,
                             "current_epoch_idx": 0,
                             "current_batch_idx": 0,
                             "resume_epoch_idx": 0, 
                             }

        self.train_loss = LossMeter()
        self.grad_acc_batches = []

        if self.opt['CUDA']:
            torch.cuda.empty_cache()

        self.create_optimizer_and_scheduler()
        self.models = {model_name: self.raw_models[model_name] for model_name in self.model_names}
        self._initialize_ddp()

        
        if self.opt.get('WEIGHT', False):
            self.load_weight(self.opt['RESUME_FROM'], must_exist=True)
        if self.opt.get('RESUME', False):
            self.load_checkpoint(self.opt['RESUME_FROM'], must_exist=True)

        # Initialize the parameter-tracking debug log AFTER weight load so
        # "init" reflects the actual starting state of training (not random
        # init), and AFTER optimizer creation so we can read LR/param_groups.
        # See _init_param_tracking for what it captures.
        self._init_param_tracking()

        if self.opt.get('USE_EMA', False):
            logger.info("Initializing EMA models after loading weights/checkpoint...")
            total_ema_params = 0
            self.ema_models = {}
            for module_name in self.model_names:
                self.ema_models[module_name] = copy.deepcopy(self.raw_models[module_name])
                self.ema_models[module_name].to(self.opt['device'])
                for param in self.ema_models[module_name].parameters():
                    param.requires_grad = False
                total_ema_params += sum(p.numel() for p in self.ema_models[module_name].parameters())
            logger.info(f"Total EMA parameters: {total_ema_params}")

        ######################
        # Start the main loop
        ######################
        if self.opt['rank'] == 0:
            # Train!
            logger.info("***** Running training *****")
            logger.info(f"  Num of GPUs = {self.opt['world_size']}")
            logger.info(f"  Num Epochs = {self.opt['SOLVER']['MAX_NUM_EPOCHS']}")
            logger.info(f"  Num of Mini Batches per Epoch = {self.train_params['updates_per_epoch']}")
            logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {self.opt['SOLVER']['MAX_NUM_EPOCHS'] * self.train_params['updates_per_epoch']}")
            logger.info(f"  Gradient Accumulation steps = {self.grad_acc_steps}")
            logger.info(f"  Total optimization steps = {self.opt['SOLVER']['MAX_NUM_EPOCHS'] * self.train_params['updates_per_epoch'] // self.grad_acc_steps}")

    def train(self):
        """
        Training
        """
        self.init_train()
        current_optim_steps = self._get_and_validate_current_optim_steps()
        num_epochs = self.opt['SOLVER']['MAX_NUM_EPOCHS']

        if self.opt.get('EVAL_AT_START', False):
            results = self._eval_on_set(self.save_folder)
            # if self.opt['rank'] == 0 and self.opt['WANDB']:
            #     wandb.log(results)

        train_prev_logged_time = datetime.now()
        best_metric = -1
        for epoch in range(self.train_params['start_epoch_idx'], num_epochs):
            self.train_params['current_epoch_idx'] = epoch
            logger.info(f"Start epoch: {epoch} training.")
            
            epoch_start_time = datetime.now()
            for batch_idx, batch in enumerate(self.train_dataloaders):
                if self.train_params['current_epoch_idx'] == self.train_params['start_epoch_idx']:
                    if batch_idx < self.train_params['start_batch_idx']: # skip the first few batches for resuming
                        continue

                self.train_params['current_batch_idx'] = batch_idx
                prev_optim_steps = current_optim_steps
                prev_total_batch_size = self.train_params['total_batch_size']

                # update
                self.prev_optim_steps = prev_optim_steps

                for b_item in batch: # IMPROVE: add epochs for sampling schedule
                    b_item['epoch'] = epoch
                    b_item['total_epoch'] = num_epochs

                self.train_step(batch)

                current_optim_steps = self._get_and_validate_current_optim_steps()
                
                # logging
                if prev_optim_steps != current_optim_steps:  # an optimizer update was made
                    log_first = self.opt.get("LOG_FIRST", 10)
                    log_every = self.opt.get("LOG_EVERY", 100)
                    if (current_optim_steps % log_every == 0) or (epoch == 0 and current_optim_steps <= log_first): # print logging

                        last_lr = {}
                        for module_name in self.model_names:
                            last_lr[module_name] = self.lr_schedulers[module_name].get_last_lr()[0]

                        train_time_delta = (datetime.now() - train_prev_logged_time).total_seconds()
                        train_prev_logged_time = datetime.now()
                        MB = 1024.0 * 1024.0
                        memory = torch.cuda.max_memory_allocated() / MB

                        if self.opt['rank'] == 0:
                            if self.opt['WANDB']:
                                # log for wandb
                                wb_loss_info = {key: obj.val for key, obj in self.train_loss.losses.items()}
                                # wandb.log(wb_loss_info, step=self.prev_optim_steps)

                            # log for terminal
                            logger.info(f"epochs[{epoch:6}] optim steps[{current_optim_steps:.0f}] "
                                        f"learning rate[{', '.join([f'{key}: {val}' for key, val in last_lr.items()])}] "
                                        f"train loss[{', '.join([f'{key}: {obj.val:.5f}/{obj.avg:.5f}' for key, obj in self.train_loss.losses.items()])}] "
                                        # f"total_loss[{total_loss:.5f}/{total_loss_avg:.5f} "
                                        f"items per batch[{self.train_params['total_batch_size'] - prev_total_batch_size}] "
                                        f"items per second[{(self.train_params['total_batch_size'] - prev_total_batch_size) / train_time_delta:.2f}] "
                                        f"total items[{self.train_params['total_batch_size']}] "
                                        f"mini batches[{self.train_params['num_updates']:6}] "
                                        f"memory[{memory:.0f}] "
                                        f"epoch remaining[{str((datetime.now() - epoch_start_time) / (batch_idx + 1) * (self.train_params['updates_per_epoch'] - batch_idx - 1)).split('.')[0]}]")

                # evaluate and save ckpt every epoch
                if batch_idx + 1 == self.train_params['updates_per_epoch']: # end of a loader
                #     self.save_checkpoint(self.train_params['num_updates'])
                #     # results = self._eval_on_set(self.save_folder)
                #     if self.opt['rank'] == 0 and self.opt['WANDB']:
                #         wandb.log(results)
                    break
            
            results = self._eval_on_set(self.save_folder)
            if self.opt['rank'] == 0:
                _logit_scale_value = None
                for _mn in self.model_names:
                    # raw_models[_mn] is a BaseModel wrapper; the real net is at
                    # `.model`. Going via getattr() with default=None silently
                    # bails out, so step through explicitly and log on failure.
                    _wrapper = self.raw_models[_mn]
                    _inner = getattr(_wrapper, 'model', _wrapper)  # unwrap BaseModel; fall back to wrapper for plain nn.Modules
                    _ls = None
                    try:
                        _ls = _inner.sem_seg_head.predictor.lang_encoder.logit_scale
                    except AttributeError as e:
                        logger.warning(
                            f"[epoch {epoch}] could not read logit_scale on {_mn}: {e}"
                        )
                        print(f"[epoch {epoch}] could not read logit_scale on {_mn}: {e}")
                    if _ls is not None:
                        logger.info(
                            f"[epoch {epoch}] {_mn}.lang_encoder.logit_scale = {_ls.item():.6f} "
                            f"(exp = {_ls.exp().item():.4f})"
                        )
                        print(
                            f"[epoch {epoch}] {_mn}.lang_encoder.logit_scale = {_ls.item():.6f} "
                            f"(exp = {_ls.exp().item():.4f})"
                        )
                        if _mn == 'default':
                            _logit_scale_value = float(_ls.item())

                # Per-epoch JSONL dump: eval metrics + per-dataset cosine
                # similarity matrices. The pipeline already attaches
                # `<dataset>/similarity` to `results`; here we record class
                # names alongside so the matrix axes are interpretable, and
                # surface a few "fast path" scalars (f1, cIoU, cos pairs) so
                # downstream plotting doesn't have to re-walk the tree.
                self._dump_epoch_log(epoch, results, _logit_scale_value)

                # Per-epoch grad/data/LR debug dump. Independent of the eval
                # JSONL above so it survives evaluator changes. Output:
                # <save_folder>/param_debug.csv (rank-0 only, no-op when
                # tracking wasn't initialized).
                self._dump_param_debug_log(epoch)
            # Best-checkpoint criterion. Configurable via `BEST_CKPT_METRIC`:
            #   "cIoU"  (default) — sum every cIoU-suffixed metric in the
            #     results tree (grounding cIoU + per-class cIoU). Rewards
            #     cumulative pixel-pool overlap, weights per-class evenly.
            #     Right for medical eval with multiple classes.
            #   "mIoU"  — sum every mIoU-suffixed metric. Rewards per-image
            #     macro-IoU. Right for class-agnostic segmentation benchmarks
            #     (e.g. polyp_simple) where Kvasir/CVC convention reports mIoU.
            #   "grounding_mIoU" — strict: only the top-level grounding
            #     `mIoU` key, ignoring per-class breakdowns. Use when the
            #     dataset is single-class and you want a clean number.
            metric_name = str(self.opt.get('BEST_CKPT_METRIC', 'cIoU'))
            if metric_name == 'grounding_mIoU':
                # Only the class-agnostic mIoU per dataset (skip per-class
                # `<class>_mIoU` like `polyp_mIoU`).
                values = []
                def _walk(node):
                    if isinstance(node, dict):
                        for k, v in node.items():
                            if k == 'mIoU' and isinstance(v, (int, float)):
                                values.append(float(v))
                            elif isinstance(v, (dict, list)):
                                _walk(v)
                    elif isinstance(node, list):
                        for item in node:
                            _walk(item)
                _walk(results)
            else:
                values = list(find_nested_values_by_suffix(results, metric_name))
            final_metric = sum(values)
            if self.opt['rank'] == 0:
                logger.info(
                    f"[epoch {epoch}] best-ckpt metric ({metric_name}) "
                    f"= sum of {len(values)} values "
                    f"= {final_metric:.4f} (values: {values})"
                )
            
            if self.opt['world_size'] > 1:
                final_metric = torch.tensor(final_metric).to(self.opt['device'])
                torch.distributed.broadcast(final_metric, src=0)
                final_metric = final_metric.item()

            if final_metric > best_metric:
                best_metric = final_metric
                self.save_checkpoint('best')
            self.save_checkpoint('last')
            logger.info(f"This epoch takes {datetime.now() - epoch_start_time}")
            logger.info(f"PROGRESS: {100.0 * (epoch + 1) / num_epochs:.2f}%")
            logger.info(f"Config files are at {self.opt['conf_files']}")