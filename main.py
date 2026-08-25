import os

import json
import math
import time
import fsspec
import hydra
import lightning as L
import omegaconf
import rich.syntax
import rich.tree
import torch
from pathlib import Path

print(
    f"[DEV VERSION] Executing: {Path(__file__).resolve()}",
    flush=True,
)

import dataloader
import diffusion
import utils

omegaconf.OmegaConf.register_new_resolver(
  'cwd', os.getcwd)
omegaconf.OmegaConf.register_new_resolver(
  'device_count', torch.cuda.device_count)
omegaconf.OmegaConf.register_new_resolver(
  'eval', eval)
omegaconf.OmegaConf.register_new_resolver(
  'div_up', lambda x, y: (x + y - 1) // y)


def _load_from_checkpoint(config, tokenizer):
  if 'hf' in config.backbone:
    return diffusion.Diffusion(
      config, tokenizer=tokenizer).to('cuda')
  
  return diffusion.Diffusion.load_from_checkpoint(
    config.eval.checkpoint_path,
    tokenizer=tokenizer,
    config=config)


@L.pytorch.utilities.rank_zero_only
def _print_config(
  config: omegaconf.DictConfig,
  resolve: bool = True,
  save_cfg: bool = True) -> None:
  """Prints content of DictConfig using Rich library and its tree structure.
  
  Args:
    config (DictConfig): Configuration composed by Hydra.
    resolve (bool): Whether to resolve reference fields of DictConfig.
    save_cfg (bool): Whether to save the configuration tree to a file.
  """

  style = 'dim'
  tree = rich.tree.Tree('CONFIG', style=style, guide_style=style)

  fields = config.keys()
  for field in fields:
    branch = tree.add(field, style=style, guide_style=style)

    config_section = config.get(field)
    branch_content = str(config_section)
    if isinstance(config_section, omegaconf.DictConfig):
      branch_content = omegaconf.OmegaConf.to_yaml(
        config_section, resolve=resolve)

    branch.add(rich.syntax.Syntax(branch_content, 'yaml'))
  rich.print(tree)
  if save_cfg:
    with fsspec.open(
      '{}/config_tree.txt'.format(
        config.checkpointing.save_dir), 'w') as fp:
      rich.print(tree, file=fp)


@L.pytorch.utilities.rank_zero_only
def _print_batch(train_ds, valid_ds, tokenizer, k=64):
  for dl_type, dl in [
    ('train', train_ds), ('valid', valid_ds)]:
    print(f'Printing {dl_type} dataloader batch.')
    batch = next(iter(dl))
    print('Batch input_ids.shape', batch['input_ids'].shape)
    first = batch['input_ids'][0, :k]
    last = batch['input_ids'][0, -k:]
    print(f'First {k} tokens:', tokenizer.decode(first))
    print('ids:', first)
    print(f'Last {k} tokens:', tokenizer.decode(last))
    print('ids:', last)


def generate_samples(config, logger, tokenizer):
  logger.info('Generating samples.')

  model = _load_from_checkpoint(
    config=config,
    tokenizer=tokenizer)
    
  # =========================================================
  # Phase 2: hidden-state drift instrumentation
  # =========================================================

  hidden_drift_collector = None

  if os.environ.get(
      "MDLM_HIDDEN_DRIFT",
      "0"
  ) == "1":

      from scripts.hidden_drift_collector import (
          HiddenDriftCollector
      )

      output_csv = os.environ.get(
          "MDLM_HIDDEN_DRIFT_CSV"
      )

      if output_csv is None:
          raise ValueError(
              "MDLM_HIDDEN_DRIFT_CSV "
              "must be specified when "
              "MDLM_HIDDEN_DRIFT=1"
          )

      hidden_drift_collector = (
          HiddenDriftCollector(
              diffusion_model=model,
              num_steps=
                  config.sampling.steps,
              output_csv=output_csv,
          )
      )

      hidden_drift_collector.register()

  representation_collector = None

  if os.environ.get(
      "MDLM_REP_DRIFT",
      "0"
  ) == "1":

      from scripts.representation_drift_collector import (
          RepresentationDriftCollector
      )

      output_csv = os.environ.get(
          "MDLM_REP_DRIFT_CSV"
      )

      if output_csv is None:
          raise ValueError(
              "MDLM_REP_DRIFT_CSV must be specified"
          )

      representation_collector = (
          RepresentationDriftCollector(
              diffusion_model=model,
              num_steps=config.sampling.steps,
              output_csv=output_csv,
          )
      )

      representation_collector.register()
  
  model.gen_ppl_metric.reset()
  # =========================================================
  # Phase 3 interventions
  # =========================================================

  phase3a_reuse = None
  phase3b_reuse = None

  phase3a_enabled = (
      os.environ.get(
          "MDLM_PHASE3A_STALE_REUSE",
          "0"
      )
      == "1"
  )

  phase3b_enabled = (
      os.environ.get(
          "MDLM_PHASE3B_KV_REUSE",
          "0"
      )
      == "1"
  )

  if phase3a_enabled and phase3b_enabled:
      raise RuntimeError(
          "Do not enable Phase 3A and "
          "Phase 3B in the same run."
      )


  # =========================================================
  # Phase 3A:
  # trajectory-level stale hidden-state reuse
  # =========================================================

  if phase3a_enabled:

      from scripts.phase3a_stale_hidden_reuse import (
          StaleHiddenReuse
      )

      layer_string = os.environ.get(
          "MDLM_PHASE3A_STALE_REUSE_LAYERS",
          ""
      )

      layers = [
          int(x)
          for x in layer_string.split(",")
          if x.strip()
      ]

      refresh_interval = int(
          os.environ.get(
              "MDLM_PHASE3A_STALE_REUSE_INTERVAL",
              "2"
          )
      )

      phase3a_reuse = StaleHiddenReuse(
          diffusion_model=model,
          num_steps=config.sampling.steps,
          layers=layers,
          refresh_interval=refresh_interval,
      )

      phase3a_reuse.register()


  # =========================================================
  # Phase 3B:
  # trajectory-level stale K/V inside bidirectional attention
  # =========================================================

  if phase3b_enabled:

      from scripts.phase3b_kv_reuse import (
          StaleKVReuse
      )

      layer_string = os.environ.get(
          "MDLM_PHASE3B_KV_REUSE_LAYERS",
          ",".join(
              str(i)
              for i in range(12)
          )
      )

      layers = [
          int(x)
          for x in layer_string.split(",")
          if x.strip()
      ]

      phase3b_reuse = StaleKVReuse(
          diffusion_model=model,

          num_steps=config.sampling.steps,

          layers=layers,

          start_frac=float(
              os.environ.get(
                  "MDLM_PHASE3B_KV_START_FRAC",
                  "0.0"
              )
          ),

          end_frac=float(
              os.environ.get(
                  "MDLM_PHASE3B_KV_END_FRAC",
                  "1.0"
              )
          ),

          refresh_interval=int(
              os.environ.get(
                  "MDLM_PHASE3B_KV_INTERVAL",
                  "2"
              )
          ),

          max_tokens_per_layer=int(
              os.environ.get(
                  "MDLM_PHASE3B_KV_MAX_TOKENS",
                  "32"
              )
          ),

          seed=int(
              os.environ.get(
                  "MDLM_PHASE3B_KV_SEED",
                  "123"
              )
          ),

          require_full_budget=(
              os.environ.get(
                  "MDLM_PHASE3B_KV_REQUIRE_FULL_BUDGET",
                  "1"
              )
              == "1"
          ),
      )

      phase3b_reuse.register()

  phase4 = None

  if os.environ.get(
      "MDLM_PHASE4",
      "0"
  ) == "1":

      from scripts.phase4a_selective_refresh import (
          SelectiveBidirectionalRefresh
      )

      phase4 = SelectiveBidirectionalRefresh(
          diffusion_model=model,

          num_steps=config.sampling.steps,

          policy=os.environ.get(
              "MDLM_PHASE4_POLICY",
              "selective"
          ),

          selective_start_frac=float(
              os.environ.get(
                  "MDLM_PHASE4_START_FRAC",
                  "0.75"
              )
          ),

          refresh_interval=int(
              os.environ.get(
                  "MDLM_PHASE4_REFRESH_INTERVAL",
                  "2"
              )
          ),

          grace_steps=int(
              os.environ.get(
                  "MDLM_PHASE4_GRACE_STEPS",
                  "1"
              )
          ),

          sparse_output_head=(
              os.environ.get(
                  "MDLM_PHASE4_SPARSE_HEAD",
                  "1"
              )
              == "1"
          ),

          trace_csv=os.environ.get(
              "MDLM_PHASE4_TRACE_CSV",
              None
          ),
      )

      phase4.install()

  if (
    phase4 is not None
    and (
        phase3a_reuse is not None
        or phase3b_reuse is not None
    )
):
    raise RuntimeError(
        "Run Phase 3 and Phase 4 separately."
    )

  # =========================================================
  # Phase 5:
  # hybrid stock-dense -> selective refresh
  # =========================================================

  phase5 = None

  if (
      os.environ.get(
          "MDLM_PHASE5",
          "0"
      )
      == "1"
  ):

      from scripts.phase5_hybrid_refresh import (
          HybridSelectiveRefresh
      )

      phase5 = HybridSelectiveRefresh(
          diffusion_model=model,

          num_steps=config.sampling.steps,

          selective_start_frac=float(
              os.environ.get(
                  "MDLM_PHASE5_START_FRAC",
                  "0.75"
              )
          ),

          refresh_interval=int(
              os.environ.get(
                  "MDLM_PHASE5_REFRESH_INTERVAL",
                  "2"
              )
          ),

          grace_steps=int(
              os.environ.get(
                  "MDLM_PHASE5_GRACE_STEPS",
                  "1"
              )
          ),

          trace_csv=os.environ.get(
              "MDLM_PHASE5_TRACE_CSV",
              None
          ),
      )

      phase5.install()

  if (
      phase5 is not None
      and (
          phase4 is not None
          or phase3a_reuse is not None
          or phase3b_reuse is not None
      )
  ):
      raise RuntimeError(
          "Do not combine Phase 5 "
          "with Phase 3/4 interventions."
      )

  if config.eval.disable_ema:
    logger.info('Disabling EMA.')
    model.ema = None

  stride_length = config.sampling.stride_length
  num_strides = config.sampling.num_strides

  sample_times = []
  peak_gpu_mbs = []
  text_samples = None

  for _ in range(config.sampling.num_sample_batches):

    if config.sampling.semi_ar:
      if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

      start = time.perf_counter()

      _, intermediate_samples, _ = (
        model.restore_model_and_semi_ar_sample(
          stride_length=stride_length,
          num_strides=num_strides,
          dt=1 / config.sampling.steps))

      if torch.cuda.is_available():
        torch.cuda.synchronize()

      elapsed = time.perf_counter() - start
      text_samples = intermediate_samples[-1]

    else:
      if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

      start = time.perf_counter()

      samples = model.restore_model_and_sample(
        num_steps=config.sampling.steps)

      if torch.cuda.is_available():
        torch.cuda.synchronize()

      elapsed = time.perf_counter() - start

      text_samples = model.tokenizer.batch_decode(samples)

      # Sampling timing stops BEFORE generative-PPL evaluation.
      if torch.cuda.is_available():
        peak_gpu_mbs.append(
          torch.cuda.max_memory_allocated() / 1024**2
        )

      model.compute_generative_perplexity(text_samples)

    sample_times.append(elapsed)

  print('Text samples:', text_samples)

  gen_ppl_value = None
  gen_ppl_valid = False

  if not config.sampling.semi_ar:
    gen_ppl_tensor = model.gen_ppl_metric.compute()

    print(
      'Generative perplexity:',
      gen_ppl_tensor
    )

    value = float(
      gen_ppl_tensor.detach().cpu().item()
    )

    if math.isfinite(value):
      gen_ppl_value = value
      gen_ppl_valid = True

  total_sample_time = sum(sample_times)
  mean_sample_time = total_sample_time / len(sample_times)

  batch_size = int(config.loader.eval_batch_size)
  num_batches = int(config.sampling.num_sample_batches)
  num_sequences = batch_size * num_batches
  seq_length = int(config.model.length)

  seconds_per_sequence = (
    total_sample_time / num_sequences
  )

  tokens_per_second = (
    num_sequences * seq_length / total_sample_time
  )

  metrics = {
    "sampler": str(config.sampling.predictor),
    "steps": int(config.sampling.steps),
    "seed": int(config.seed),
    "seq_length": seq_length,
    "batch_size": batch_size,
    "num_sample_batches": num_batches,

    "sample_time_total_sec": total_sample_time,
    "sample_time_mean_batch_sec": mean_sample_time,
    "seconds_per_sequence": seconds_per_sequence,
    "tokens_per_second": tokens_per_second,

    "peak_gpu_mb": (
      max(peak_gpu_mbs)
      if peak_gpu_mbs
      else None
    ),

    "gen_ppl": gen_ppl_value,
    "gen_ppl_valid": gen_ppl_valid,
  }

  # Machine-readable line for benchmark script.
  print(
    "INFERENCE_METRICS_JSON="
    + json.dumps(metrics)
  )

  '''if hidden_drift_collector is not None:

    hidden_drift_collector.save()

    hidden_drift_collector.remove()
'''

  # =========================================================
  # Phase 3 summaries
  # =========================================================

  if phase3a_reuse is not None:

      print(
          "PHASE3A_REUSE_JSON="
          + json.dumps(
              phase3a_reuse.summary()
          )
      )

      phase3a_reuse.remove()


  if phase3b_reuse is not None:

      print(
          "PHASE3B_KV_REUSE_JSON="
          + json.dumps(
              phase3b_reuse.summary()
          )
      )

      phase3b_reuse.remove()

  if phase4 is not None:

    print(
        "PHASE4_METRICS_JSON="
        + json.dumps(
            phase4.summary()
        )
    )

    phase4.remove()

  if phase5 is not None:

    print(
        "PHASE5_METRICS_JSON="
        + json.dumps(
            phase5.summary()
        )
    )

    phase5.remove()

  return text_samples

 

def _ppl_eval(config, logger, tokenizer):
  logger.info('Starting Zero Shot Eval.')

  model = _load_from_checkpoint(config=config,
                                tokenizer=tokenizer)
  if config.eval.disable_ema:
    logger.info('Disabling EMA.')
    model.ema = None

  wandb_logger = None
  if config.get('wandb', None) is not None:
    wandb_logger = L.pytorch.loggers.WandbLogger(
      config=omegaconf.OmegaConf.to_object(config),
      ** config.wandb)
  callbacks = []
  if 'callbacks' in config:
    for _, callback in config.callbacks.items():
      callbacks.append(hydra.utils.instantiate(callback))
  trainer = hydra.utils.instantiate(
    config.trainer,
    default_root_dir=os.getcwd(),
    callbacks=callbacks,
    strategy=hydra.utils.instantiate(config.strategy),
    logger=wandb_logger)
  _, valid_ds = dataloader.get_dataloaders(
    config, tokenizer, skip_train=True, valid_seed=config.seed)
  trainer.validate(model, valid_ds)


def _train(config, logger, tokenizer):
  logger.info('Starting Training.')
  wandb_logger = None
  if config.get('wandb', None) is not None:
    wandb_logger = L.pytorch.loggers.WandbLogger(
      config=omegaconf.OmegaConf.to_object(config),
      ** config.wandb)

  if (config.checkpointing.resume_from_ckpt
      and config.checkpointing.resume_ckpt_path is not None
      and utils.fsspec_exists(
        config.checkpointing.resume_ckpt_path)):
    ckpt_path = config.checkpointing.resume_ckpt_path
  else:
    ckpt_path = None

  # Lightning callbacks
  callbacks = []
  if 'callbacks' in config:
    for _, callback in config.callbacks.items():
      callbacks.append(hydra.utils.instantiate(callback))

  train_ds, valid_ds = dataloader.get_dataloaders(
    config, tokenizer)
  _print_batch(train_ds, valid_ds, tokenizer)

  model = diffusion.Diffusion(
    config, tokenizer=valid_ds.tokenizer)

  trainer = hydra.utils.instantiate(
    config.trainer,
    default_root_dir=os.getcwd(),
    callbacks=callbacks,
    strategy=hydra.utils.instantiate(config.strategy),
    logger=wandb_logger)
  trainer.fit(model, train_ds, valid_ds, ckpt_path=ckpt_path)


@hydra.main(version_base=None, config_path='configs',
            config_name='config')
def main(config):
  """Main entry point for training."""\

  L.seed_everything(config.seed)
  _print_config(config, resolve=True, save_cfg=True)
  
  logger = utils.get_logger(__name__)
  tokenizer = dataloader.get_tokenizer(config)

  if config.mode == 'sample_eval':
    generate_samples(config, logger, tokenizer)
  elif config.mode == 'ppl_eval':
    _ppl_eval(config, logger, tokenizer)
  else:
    _train(config, logger, tokenizer)


if __name__ == '__main__':
  main()