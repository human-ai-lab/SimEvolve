from __future__ import annotations

import argparse
import copy
import json
import logging
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

from torch import Tensor
from st_backbone.dataset import STTrainDataset, STTrainDatasetConfig
from st_backbone.model import (
    DecodeConfig,
    LoraConfigSection,
    STModel,
    STModelConfig,
    _configure_trainable_parameters,
    create_st_model,
)

from .checkpoint import _maybe_resume_training, _maybe_save_best_checkpoint, _save_training_checkpoint
from .reward import RewardScorer, XCometRewardScorer
from .rollout import (
    Rollout,
    _sample_num_frames,
    _sample_rollout_batch,
    _should_validate,
    _split_chunks,
    _streaming_generate,
    _text_len,
    batched_sequence_log_probs_full_context,
    collect_rollouts,
)

logger = logging.getLogger(__name__)


def _split_chunks(waveform: Tensor, chunk_seconds: float, sample_rate: int) -> list[Tensor]:
    chunk_samples = max(1, int(round(chunk_seconds * sample_rate)))
    return [waveform[start : start + chunk_samples] for start in range(0, waveform.numel(), chunk_samples)]
def _normalize_text(text: str, tgt_lang: str) -> str:
    text = text.strip()
    if tgt_lang in {"ja", "ko", "zh", "zh-cn", "zh-tw"}:
        return "".join(text.split())
    return " ".join(text.split())
def _join_streaming_text(texts: list[str], tgt_lang: str) -> str:
    texts = [text for text in texts if text]
    if tgt_lang in {"ja", "ko", "zh", "zh-cn", "zh-tw"}:
        return "".join(texts)
    return " ".join(texts)
def _text_len(text: str, lang: str) -> int:
    if lang in {"ja", "ko", "zh", "zh-cn", "zh-tw"}:
        return len("".join(text.split()))
    return len(text.split())
def _metric_key(raw: str) -> str:
    return raw.replace("/", "_").replace(" ", "_") or "unknown"
def _mean(values: list[float] | list[int]) -> float:
    return float(sum(values) / len(values)) if values else 0.0
def _std(values: list[float] | list[int]) -> float:
    if not values:
        return 0.0
    mean = _mean(values)
    return float((sum((float(value) - mean) ** 2 for value in values) / len(values)) ** 0.5)
def _prefix_metrics(prefix: str, metrics: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}/{key}": value for key, value in metrics.items()}
def _load_yaml(path: Path) -> dict[str, Any]:
    with path.expanduser().open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
def _save_config_snapshot(cfg: dict[str, Any], out_dir: Path) -> None:
    with (out_dir / "config.resolved.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
def _apply_config_overrides(cfg: dict[str, Any], overrides: list[str]) -> None:
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Config override must be key=value: {override}")
        key, raw_value = override.split("=", 1)
        target: dict[str, Any] = cfg
        parts = key.split(".")
        if any(not part for part in parts):
            raise ValueError(f"Invalid config override key: {key}")
        for part in parts[:-1]:
            child = target.get(part)
            if child is None:
                child = {}
                target[part] = child
            if not isinstance(child, dict):
                raise ValueError(f"Cannot override nested key under non-dict config value: {part}")
            target = child
        target[parts[-1]] = yaml.safe_load(raw_value)


def _rollout_num_tokens(rollout: Rollout) -> int:
    return sum(int(ids.numel()) for ids in rollout.generated_ids)
def _rollout_metrics(rollouts: list[Rollout]) -> dict[str, float]:
    rewards = [r.reward for r in rollouts]
    advantages = [r.advantage for r in rollouts]
    hyp_lens = [_text_len(r.hypothesis, str(r.sample.get("tgt_lang", ""))) for r in rollouts]
    token_lens = [_rollout_num_tokens(r) for r in rollouts]
    return {
        "reward_mean": _mean(rewards),
        "reward_max": max(rewards) if rewards else 0.0,
        "reward_min": min(rewards) if rewards else 0.0,
        "reward_std": _std(rewards),
        "advantage_mean": _mean(advantages),
        "advantage_std": _std(advantages),
        "hyp_len_mean": _mean(hyp_lens),
        "token_len_mean": _mean(token_lens),
        "num_rollouts": float(len(rollouts)),
    }
def _rollout_lang_pair_metrics(rollouts: list[Rollout]) -> dict[str, float]:
    grouped_rewards: dict[str, list[float]] = {}
    for rollout in rollouts:
        grouped_rewards.setdefault(_rollout_lang_pair(rollout), []).append(rollout.reward)

    return {
        f"reward_mean/{_metric_key(lang_pair)}": _mean(rewards)
        for lang_pair, rewards in grouped_rewards.items()
    }
def _validation_lang_pair_metrics(rows: list[dict[str, Any]], reward_name: str) -> dict[str, float]:
    grouped_rewards: dict[str, list[float]] = {}
    for row in rows:
        if reward_name not in row:
            continue
        lang_pair = f"{row.get('src_lang', '')}-{row.get('tgt_lang', '')}"
        grouped_rewards.setdefault(lang_pair, []).append(float(row[reward_name]))

    return {
        f"reward/{_metric_key(lang_pair)}": _mean(rewards)
        for lang_pair, rewards in grouped_rewards.items()
    }
def _rollout_lang_pair(rollout: Rollout) -> str:
    return f"{rollout.sample.get('src_lang', '')}-{rollout.sample.get('tgt_lang', '')}"


def _make_validation_progress_bar(cfg: dict[str, Any], total: int, step: int) -> Any | None:
    output_cfg = cfg.get("output", {})
    if not bool(output_cfg.get("progress_bar", True)):
        return None
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return None
    return tqdm(
        total=total,
        desc=f"validation@{step}",
        dynamic_ncols=True,
        leave=False,
    )
def _make_progress_bar(cfg: dict[str, Any]) -> Any | None:
    output_cfg = cfg.get("output", {})
    if not bool(output_cfg.get("progress_bar", True)):
        return None
    try:
        from tqdm.auto import tqdm
    except ImportError:
        logger.warning("tqdm is not installed; progress bar disabled.")
        return None
    return tqdm(
        total=int(cfg["rollout"].get("max_steps", 1000)),
        desc="GRPO",
        dynamic_ncols=True,
    )
def _set_progress_postfix(progress: Any | None, **values: Any) -> None:
    if progress is not None:
        progress.set_postfix(**values)
def _set_progress_position(progress: Any | None, step: int) -> None:
    if progress is None or step <= 0:
        return
    progress.n = step
    progress.refresh()
def _update_progress_bar(progress: Any | None, metrics: dict[str, float], *, num_updates: int = 1) -> None:
    if progress is None:
        return
    progress.set_postfix(
        reward=f"{metrics.get('reward_mean', 0.0):.3f}",
        loss=f"{metrics.get('loss', 0.0):.3f}",
        kl=f"{metrics.get('kl', 0.0):.3f}",
        samples=int(metrics.get("batch_num_samples", 0.0)),
    )
def _init_wandb(cfg: dict[str, Any]) -> Any | None:
    wandb_cfg = cfg.get("wandb", {})
    if not bool(wandb_cfg.get("enabled", False)):
        return None
    try:
        import wandb
    except ImportError as ex:
        raise RuntimeError("wandb logging is enabled, but `wandb` is not installed.") from ex

    return wandb.init(
        entity=wandb_cfg.get("entity"),
        project=wandb_cfg.get("project", "SwiftST"),
        name=wandb_cfg.get("run_name"),
        group=wandb_cfg.get("group"),
        job_type=wandb_cfg.get("job_type", "rl_post"),
        id=wandb_cfg.get("run_id"),
        resume=wandb_cfg.get("resume", "allow"),
        config=cfg,
    )
def _log_wandb(run: Any | None, metrics: dict[str, float], step: int) -> None:
    if run is not None:
        run.log(metrics, step=step)


def _load_model(cfg: dict[str, Any], device: torch.device) -> STModel:
    model_cfg = _load_model_config(Path(cfg["model"]["config_path"]))
    model_cfg.torch_dtype = str(cfg["model"].get("dtype", model_cfg.torch_dtype))
    model = create_st_model(model_cfg)
    checkpoint = cfg["model"].get("checkpoint")
    if checkpoint:
        state = torch.load(_resolve_checkpoint_path(Path(checkpoint)), map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        logger.info("Loaded SFT checkpoint: %s", checkpoint)
    _configure_trainable_parameters(model)
    model.to(device)
    return model
def _load_reference_model(cfg: dict[str, Any], device: torch.device) -> STModel:
    ref_cfg = copy.deepcopy(cfg)
    ref_model = _load_model(ref_cfg, device)
    ref_model.requires_grad_(False)
    ref_model.eval()
    return ref_model
def _load_reward_scorer(cfg: dict[str, Any]) -> RewardScorer:
    scorer = str(cfg.get("reward", {}).get("scorer", "xcomet")).lower()
    if scorer not in {"xcomet", "xcomet-xl", "comet"}:
        raise ValueError("rl_post reward is XCOMET-only; set reward.scorer: xcomet.")
    logger.info("Using persistent XCOMET reward scorer.")
    return XCometRewardScorer(cfg)
def _set_policy_train_mode(model: STModel) -> None:
    model.train()
    if model.config.freeze_encoder:
        model.audio_encoder.eval()
def _load_model_config(path: Path) -> STModelConfig:
    with path.expanduser().open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    overrides = dict(raw.get("model", raw).get("config_overrides", raw.get("model", raw)) or {})
    if overrides.get("lora") is not None:
        overrides["lora"] = LoraConfigSection(**overrides["lora"])
    if overrides.get("decode") is not None:
        overrides["decode"] = DecodeConfig(**overrides["decode"])
    for key in ("careless_whisper_source_dir", "prompt_path", "decode_config_path"):
        if overrides.get(key) is not None:
            overrides[key] = Path(overrides[key])
    return STModelConfig(**overrides)
def _load_dataset(cfg: dict[str, Any]) -> STTrainDataset:
    dataset = STTrainDataset(_dataset_config_from(cfg["dataset"]))
    dataset.log_summary("rl_post")
    return dataset
def _load_validation_dataset(cfg: dict[str, Any]) -> STTrainDataset:
    valid_cfg = cfg.get("validation", {})
    raw = dict(cfg["dataset"])
    raw["splits"] = valid_cfg.get("splits", raw.get("valid_splits", "dev_st"))
    if valid_cfg.get("max_sentences_per_lang_pair") is not None:
        raw["max_sentences_per_lang_pair"] = valid_cfg["max_sentences_per_lang_pair"]
    dataset = STTrainDataset(_dataset_config_from(raw))
    dataset.log_summary("rl_post_validation")
    return dataset
def _dataset_config_from(raw_cfg: dict[str, Any]) -> STTrainDatasetConfig:
    raw = dict(raw_cfg)
    for key in ("manifest_root", "audio_root", "manifest_list"):
        if raw.get(key) is not None:
            raw[key] = Path(raw[key])
    return STTrainDatasetConfig(**raw)
def _make_decode_config(cfg: dict[str, Any], *, seed: int) -> DecodeConfig:
    rollout = cfg["rollout"]
    return DecodeConfig(
        max_new_tokens=int(rollout.get("max_new_tokens", 64)),
        do_sample=True,
        beam_num=1,
        top_p=rollout.get("top_p"),
        top_k=rollout.get("top_k"),
        temperature=float(rollout.get("temperature", 0.7)),
        min_length=1,
        seed=seed,
    )
def _make_validation_decode_config(cfg: dict[str, Any]) -> DecodeConfig:
    rollout = cfg["rollout"]
    valid = cfg.get("validation", {})
    do_sample = bool(valid.get("do_sample", False))
    temperature = float(valid.get("temperature", 0.7 if do_sample else 0.0))
    return DecodeConfig(
        max_new_tokens=int(valid.get("max_new_tokens", rollout.get("max_new_tokens", 64))),
        do_sample=do_sample,
        beam_num=int(valid.get("beam_num", 1)),
        top_p=valid.get("top_p", rollout.get("top_p") if do_sample else None),
        top_k=valid.get("top_k", rollout.get("top_k") if do_sample else None),
        temperature=temperature,
        min_length=1,
        seed=int(valid.get("seed", rollout.get("seed", 0))),
    )
def _resolve_checkpoint_path(path: Path) -> Path:
    path = path.expanduser()
    if path.is_file():
        return path
    model_pt = path / "model.pt"
    if model_pt.is_file():
        return model_pt
    candidates = sorted(path.glob("model/pp_*/tp_*/sdp_*.pt"))
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        raise RuntimeError(f"Multiple checkpoint shards under {path}; pass the shard path.")
    raise FileNotFoundError(f"Checkpoint not found: {path}")
def _resolve_device(raw: str) -> torch.device:
    if raw == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but unavailable; falling back to CPU.")
        raw = "cpu"
    return torch.device(raw)


def update_policy(
    model: STModel,
    optimizer: torch.optim.Optimizer,
    rollouts: list[Rollout],
    cfg: dict[str, Any],
    *,
    current_step: int,
    max_steps: int,
    progress: Any | None = None,
) -> dict[str, float]:
    update_epochs = int(cfg["grpo"].get("update_epochs", 20))
    clip_range = float(cfg["grpo"].get("clip_range", 0.2))
    kl_coef = float(cfg["grpo"].get("kl_coef", 0.0))
    max_grad_norm = float(cfg["optimizer"].get("max_grad_norm", 1.0))
    valid_rollouts = [rollout for rollout in rollouts if _rollout_num_tokens(rollout) > 0]
    num_valid_rollouts = len(valid_rollouts)
    logprob_micro_batch_size = max(1, int(cfg["grpo"].get("logprob_micro_batch_size", 4)))

    num_updates = 0
    last_metrics = {"loss": 0.0, "pg_loss": 0.0, "kl": 0.0, "num_updates": 0.0}
    if num_valid_rollouts == 0:
        return last_metrics

    for update_epoch in range(update_epochs):
        if current_step + num_updates >= max_steps:
            break
        _set_progress_postfix(
            progress,
            phase="update",
            step=current_step + num_updates + 1,
            update_epoch=update_epoch + 1,
            update_epochs=update_epochs,
        )
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        pg_loss_sum = 0.0
        kl_sum = 0.0
        ratio_sum = 0.0
        ratio_count = 0
        ratio_max = 0.0
        clip_count = 0
        approx_kl_sum = 0.0
        positive_advantage_count = 0

        for batch_start in range(0, num_valid_rollouts, logprob_micro_batch_size):
            batch = valid_rollouts[batch_start : batch_start + logprob_micro_batch_size]
            _set_progress_postfix(
                progress,
                phase="update",
                step=current_step + num_updates + 1,
                update_epoch=update_epoch + 1,
                update_epochs=update_epochs,
                rollout=min(batch_start + len(batch), num_valid_rollouts),
                rollouts=num_valid_rollouts,
            )
            batch_log_probs = batched_sequence_log_probs_full_context(model, batch, cfg)

            batch_losses = []
            batch_pg_losses = []
            batch_kls = []
            for rollout, log_probs in zip(batch, batch_log_probs):
                if log_probs.numel() == 0:
                    continue

                old_log_probs = rollout.old_log_probs.to(log_probs.device)
                log_ratio = log_probs - old_log_probs
                ratio = torch.exp(log_ratio)
                ratio_detached = ratio.detach()
                ratio_sum += float(ratio_detached.sum().cpu())
                ratio_count += int(ratio_detached.numel())
                ratio_max = max(ratio_max, float(ratio_detached.max().cpu()))
                clip_count += int(((ratio_detached < 1.0 - clip_range) | (ratio_detached > 1.0 + clip_range)).sum().cpu())
                approx_kl_sum += float(((ratio_detached - 1.0) - log_ratio.detach()).sum().cpu())
                advantage = torch.tensor(rollout.advantage, device=log_probs.device)
                if rollout.advantage > 0.0:
                    positive_advantage_count += 1
                unclipped = ratio * advantage
                clipped = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range) * advantage
                pg_loss = -torch.minimum(unclipped, clipped).mean()

                kl = torch.zeros((), device=log_probs.device)
                if kl_coef > 0.0 and rollout.ref_log_probs is not None:
                    ref_log_probs = rollout.ref_log_probs.to(log_probs.device)
                    kl = 0.5 * (log_probs - ref_log_probs).pow(2).mean()

                loss = pg_loss + kl_coef * kl
                batch_losses.append(loss)
                batch_pg_losses.append(pg_loss)
                batch_kls.append(kl)

            if not batch_losses:
                continue

            micro_loss = torch.stack(batch_losses).sum() / num_valid_rollouts
            micro_loss.backward()

            loss_sum += sum(float(loss.detach().cpu()) for loss in batch_losses)
            pg_loss_sum += sum(float(loss.detach().cpu()) for loss in batch_pg_losses)
            kl_sum += sum(float(loss.detach().cpu()) for loss in batch_kls)

            del batch_log_probs, batch_losses, batch_pg_losses, batch_kls, micro_loss

        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            max_grad_norm,
        )
        optimizer.step()
        num_updates += 1

        last_metrics = {
            "loss": loss_sum / num_valid_rollouts,
            "pg_loss": pg_loss_sum / num_valid_rollouts,
            "kl": kl_sum / num_valid_rollouts,
            "num_updates": float(num_updates),
            "clip_frac": float(clip_count / max(ratio_count, 1)),
            "approx_kl_policy_old": float(approx_kl_sum / max(ratio_count, 1)),
            "ratio_mean": float(ratio_sum / max(ratio_count, 1)),
            "ratio_max": float(ratio_max),
            "positive_advantage_frac": float(positive_advantage_count / max(num_valid_rollouts, 1)),
        }
        if progress is not None:
            progress.update(1)
            progress.set_postfix(
                phase="update",
                step=current_step + num_updates,
                update_epoch=update_epoch + 1,
                update_epochs=update_epochs,
                loss=f"{last_metrics['loss']:.3f}",
                kl=f"{last_metrics['kl']:.3f}",
            )

    return last_metrics


@torch.no_grad()
def validate(
    model: STModel,
    dataset: STTrainDataset,
    reward_scorer: RewardScorer,
    cfg: dict[str, Any],
    step: int,
) -> dict[str, float]:
    valid_cfg = cfg.get("validation", {})
    model.eval()

    samples = list(dataset._samples)
    limit = valid_cfg.get("num_samples")
    if limit is not None:
        samples = samples[: int(limit)]

    decode_cfg = _make_validation_decode_config(cfg)
    rows: list[dict[str, Any]] = []
    valid_progress = _make_validation_progress_bar(cfg, len(samples), step)

    try:
        for sample in samples:
            prepared = dataset._prepare_example(sample)
            chunks = _split_chunks(
                prepared["source"],
                float(valid_cfg.get("chunk_size_seconds", cfg["rollout"].get("chunk_size_seconds", 1.0))),
                int(cfg["dataset"].get("sample_rate", 16000)),
            )
            _, hypothesis = _streaming_generate(
                model,
                chunks,
                prepared["src_lang"],
                prepared["tgt_lang"],
                decode_cfg,
                cfg,
            )
            rows.append(
                {
                    "id": prepared["id"],
                    "src": prepared.get("source_text", ""),
                    "mt": hypothesis,
                    "ref": prepared["target_text"],
                    "src_lang": prepared["src_lang"],
                    "tgt_lang": prepared["tgt_lang"],
                }
            )
            if valid_progress is not None:
                valid_progress.update(1)
    finally:
        if valid_progress is not None:
            valid_progress.close()

    if rows:
        logger.info("validation generated %d hypothesis/hypotheses; scoring with %s.", len(rows), reward_scorer.name)
        scores = reward_scorer.score_texts(
            [str(row["src"]) for row in rows],
            [str(row["mt"]) for row in rows],
            [str(row["ref"]) for row in rows],
        )
        for row, score in zip(rows, scores):
            row[reward_scorer.name] = score

    bleu_metrics = _compute_validation_bleu(rows)

    out_dir = Path(cfg["output"]["dir"]).expanduser()
    _save_validation_rows(rows, out_dir / "validation" / f"step_{step}.jsonl")

    if rows:
        logger.info("validation hypothesis: %s", rows[0]["mt"])
        logger.info("validation reference: %s", rows[0]["ref"])

    scorer_values = [float(row[reward_scorer.name]) for row in rows if reward_scorer.name in row]
    reward_score = _mean(scorer_values)
    metrics = {
        "num_samples": float(len(rows)),
        "reward": reward_score,
        reward_scorer.name: reward_score,
        **bleu_metrics,
        **_validation_lang_pair_metrics(rows, reward_scorer.name),
    }

    logger.info(
        "validation step=%d %s=%.4f bleu=%.4f n=%d",
        step,
        reward_scorer.name,
        metrics[reward_scorer.name],
        metrics.get("bleu", 0.0),
        len(rows),
    )
    _set_policy_train_mode(model)
    return metrics
def _save_validation_rows(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    logger.info("Saved validation predictions: %s", path)
def _compute_validation_bleu(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {"bleu": 0.0}
    hyps = [str(row["mt"]) for row in rows]
    refs = [str(row["ref"]) for row in rows]
    return {"bleu": _compute_bleu_score(hyps, refs)}
def _compute_bleu_score(hyps: list[str], refs: list[str]) -> float:
    if not hyps:
        return 0.0
    try:
        import sacrebleu

        return float(sacrebleu.corpus_bleu(hyps, [refs]).score)
    except Exception:
        return _fallback_corpus_bleu(hyps, refs)
def _fallback_corpus_bleu(hyps: list[str], refs: list[str]) -> float:
    if not hyps:
        return 0.0
    scores = []
    for hyp, ref in zip(hyps, refs):
        hyp_tokens = hyp.split()
        ref_tokens = ref.split()
        if not hyp_tokens or not ref_tokens:
            scores.append(0.0)
            continue
        overlap = len(set(hyp_tokens) & set(ref_tokens))
        scores.append(100.0 * overlap / max(len(hyp_tokens), 1))
    return _mean(scores)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--set", action="append", default=[], help="Override config with dotted key=value, e.g. rollout.max_steps=100.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    cfg = _load_yaml(args.config)
    _apply_config_overrides(cfg, args.set)
    seed = int(cfg["rollout"].get("seed", 0))
    random.seed(seed)
    torch.manual_seed(seed)

    device = _resolve_device(cfg["model"].get("device", "cuda"))
    model = _load_model(cfg, device)
    use_reference_model = bool(cfg["grpo"].get("reference_model"))
    if not use_reference_model and float(cfg["grpo"].get("kl_coef", 0.0)) > 0.0:
        logger.warning("grpo.reference_model=false; forcing grpo.kl_coef=0.0 because KL needs reference log-probs.")
        cfg["grpo"]["kl_coef"] = 0.0
    ref_model = _load_reference_model(cfg, device) if use_reference_model else None
    dataset = _load_dataset(cfg)
    valid_dataset = _load_validation_dataset(cfg) if bool(cfg.get("validation", {}).get("enabled", False)) else None
    reward_scorer = _load_reward_scorer(cfg)
    wandb_run = _init_wandb(cfg)
    _set_policy_train_mode(model)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer_cfg = cfg["optimizer"]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(optimizer_cfg.get("lr", 1e-5)),
        betas=tuple(float(x) for x in optimizer_cfg.get("betas", [0.9, 0.95])),
        weight_decay=float(optimizer_cfg.get("weight_decay", 0.01)),
    )

    out_dir = Path(cfg["output"]["dir"]).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_config_snapshot(cfg, out_dir)

    samples = dataset._get_reader_samples(is_train=True, seed=seed)
    rng = random.Random(seed)
    step = 0
    rollout_step = 0
    best_valid_score: float | None = None
    last_valid_metrics: dict[str, float] | None = None

    resume_state = _maybe_resume_training(model, optimizer, out_dir, cfg, rng, device)
    if resume_state is not None:
        step = int(resume_state.get("step", 0))
        rollout_step = int(resume_state.get("rollout_step", 0))
        best_valid_score = resume_state.get("best_valid_score")
        last_valid_metrics = resume_state.get("last_valid_metrics")

    progress = _make_progress_bar(cfg)
    _set_progress_position(progress, step)

    if step == 0 and valid_dataset is not None and bool(cfg["validation"].get("at_start", False)):
        valid_metrics = validate(model, valid_dataset, reward_scorer, cfg, step)
        last_valid_metrics = valid_metrics
        best_valid_score = _maybe_save_best_checkpoint(model, out_dir, valid_metrics, best_valid_score, step)
        _log_wandb(wandb_run, _prefix_metrics("valid", valid_metrics), step)

    max_update_steps = int(cfg["rollout"].get("max_steps", 1000))
    while step < max_update_steps:
        rollout_step += 1
        batch_samples = _sample_rollout_batch(samples, rng, cfg)
        _set_progress_postfix(progress, phase="rollout", samples=len(batch_samples), step=step)
        rollouts = collect_rollouts(model, ref_model, dataset, batch_samples, reward_scorer, cfg, rollout_step, progress=progress)
        update_metrics = update_policy(
            model,
            optimizer,
            rollouts,
            cfg,
            current_step=step,
            max_steps=max_update_steps,
            progress=progress,
        )
        num_updates = int(update_metrics.pop("num_updates", 0))
        if num_updates == 0:
            logger.warning("No optimizer update was performed for rollout step %d.", rollout_step)
            continue

        step += num_updates
        train_metrics = {**update_metrics, **_rollout_metrics(rollouts)}
        train_metrics.update(_rollout_lang_pair_metrics(rollouts))
        train_metrics["num_updates"] = float(num_updates)
        train_metrics["rollout_step"] = float(rollout_step)
        train_metrics["batch_num_samples"] = float(len(batch_samples))
        train_metrics["batch_source_frames"] = float(sum(_sample_num_frames(sample) for sample in batch_samples))

        if step % int(cfg["output"].get("log_every_steps", 1)) == 0:
            logger.info(
                "step=%d rollout=%d updates=%d samples=%d frames=%.0f reward=%.4f/%.4f loss=%.4f pg=%.4f kl=%.4f hyp_len=%.1f hyp=%s",
                step,
                rollout_step,
                num_updates,
                int(train_metrics["batch_num_samples"]),
                train_metrics["batch_source_frames"],
                train_metrics["reward_mean"],
                train_metrics["reward_max"],
                update_metrics["loss"],
                update_metrics["pg_loss"],
                update_metrics["kl"],
                train_metrics["hyp_len_mean"],
                rollouts[0].hypothesis[:160] if rollouts else "",
            )
            _log_wandb(wandb_run, _prefix_metrics("train", train_metrics), step)

        _update_progress_bar(progress, train_metrics, num_updates=num_updates)

        if step % int(cfg["output"].get("save_every_steps", 100)) == 0:
            ckpt_dir = out_dir / f"step_{step}"
            _save_training_checkpoint(
                model,
                optimizer,
                ckpt_dir,
                step=step,
                rollout_step=rollout_step,
                rng=rng,
                train_metrics=train_metrics,
                last_valid_metrics=last_valid_metrics,
                best_valid_score=best_valid_score,
            )
            _save_training_checkpoint(
                model,
                optimizer,
                out_dir / "last",
                step=step,
                rollout_step=rollout_step,
                rng=rng,
                train_metrics=train_metrics,
                last_valid_metrics=last_valid_metrics,
                best_valid_score=best_valid_score,
            )

        if _should_validate(valid_dataset, cfg, step):
            valid_metrics = validate(model, valid_dataset, reward_scorer, cfg, step)
            last_valid_metrics = valid_metrics
            best_valid_score = _maybe_save_best_checkpoint(model, out_dir, valid_metrics, best_valid_score, step)
            _log_wandb(wandb_run, _prefix_metrics("valid", valid_metrics), step)

    _save_training_checkpoint(
        model,
        optimizer,
        out_dir / "last",
        step=step,
        rollout_step=rollout_step,
        rng=rng,
        train_metrics=None,
        last_valid_metrics=last_valid_metrics,
        best_valid_score=best_valid_score,
    )
    if progress is not None:
        progress.close()
    reward_scorer.close()
    if wandb_run is not None:
        wandb_run.finish()
