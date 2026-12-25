"""Token-weighted causal LM training with PEFT adapters."""

import json
import logging
import math
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict, PositiveFloat, PositiveInt
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader


class SFTConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    epochs: PositiveInt = 2
    batch_size: PositiveInt = 2
    grad_accum: PositiveInt = 16
    lr: PositiveFloat = 2e-4
    max_length: PositiveInt = 2048
    seed: int = 42
    device: str = "auto"
    gradient_checkpointing: bool = True


def resolve_device(device):
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def masked_loss(logits, labels):
    targets = labels[:, 1:]
    active = targets != -100
    predictions = logits[:, :-1][active].float()
    gold = targets[active]
    if not gold.numel():
        raise ValueError("batch contains no supervised next tokens")
    loss = F.cross_entropy(predictions, gold, reduction="sum")
    return loss, (predictions.detach().argmax(-1) == gold).sum(), gold.numel()


def train_lora_sft(
    train_examples: list[dict[str, list[int]]],
    val_examples: list[dict[str, list[int]]],
    model_path: str,
    output_dir: str | Path,
    config: SFTConfig,
    model_and_tokenizer: tuple[Any, Any] | None = None,
    *,
    adapter_dir: str | Path | None = None,
    max_steps: int | None = None,
) -> dict[str, Any]:
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
        set_seed,
    )

    if not train_examples or not val_examples:
        raise ValueError("training and validation examples are required")
    set_seed(config.seed)
    device = resolve_device(config.device)
    cuda = device.type == "cuda"
    if model_and_tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        kwargs = {"dtype": torch.bfloat16 if cuda else torch.float32, "attn_implementation": "sdpa"}
        try:
            base = AutoModelForCausalLM.from_pretrained(model_path, use_kernels=False, **kwargs)
        except TypeError:
            kwargs["torch_dtype"] = kwargs.pop("dtype")
            base = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    else:
        base, tokenizer = model_and_tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if config.gradient_checkpointing and hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable()
        if hasattr(base, "enable_input_require_grads"):
            base.enable_input_require_grads()
    base.config.use_cache = False
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=True).to(device)
    else:
        model = get_peft_model(
            base,
            LoraConfig(
                r=32,
                lora_alpha=64,
                lora_dropout=0.05,
                task_type="CAUSAL_LM",
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
            ),
        ).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.lr)

    def collate(rows):
        return {
            key: pad_sequence(
                [torch.tensor(row[key]) for row in rows], batch_first=True, padding_value=pad
            ).to(device)
            for key, pad in (
                ("input_ids", tokenizer.pad_token_id),
                ("attention_mask", 0),
                ("labels", -100),
            )
        }

    train = DataLoader(train_examples, config.batch_size, shuffle=True, collate_fn=collate)
    val = DataLoader(val_examples, config.batch_size, collate_fn=collate)
    per_epoch = math.ceil(len(train) / config.grad_accum)
    total = max_steps if max_steps is not None else per_epoch * config.epochs
    if total <= 0:
        raise ValueError("expected positive optimizer step count")
    completed = 0
    scheduler = get_cosine_schedule_with_warmup(optimizer, round(total * 0.05), total)

    def run_epoch(loader, training):
        nonlocal completed
        model.train(training)
        tokens = pending = 0
        loss_sum = correct = 0
        for index, batch in enumerate(loader, 1):
            labels = batch.pop("labels")
            with (
                torch.set_grad_enabled(training),
                torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda),
            ):
                loss, hits, n = masked_loss(model(**batch).logits, labels)
            loss_sum += loss.detach().double()
            correct += hits
            tokens += n
            if training:
                loss.backward()
                pending += n
                if index % config.grad_accum == 0 or index == len(loader):
                    for p in params:
                        if p.grad is not None:
                            p.grad.div_(pending)
                    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    pending = 0
                    completed += 1
                    if completed >= total:
                        break
        return loss_sum.item() / tokens, correct.item() / tokens

    history = []
    for epoch in range(1, math.ceil(total / per_epoch) + 1):
        train_loss, train_acc = run_epoch(train, True)
        val_loss, val_acc = run_epoch(val, False)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_token_accuracy": train_acc,
                "val_loss": val_loss,
                "val_token_accuracy": val_acc,
            }
        )
        logging.getLogger(__name__).info("SFT %s", history[-1])

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, save_embedding_layers=False)
    tokenizer.save_pretrained(output)
    metrics = dict(
        config=config.model_dump(),
        history=history,
        train_size=len(train_examples),
        val_size=len(val_examples),
        optimizer_steps=total,
        **history[-1],
    )
    (output / "train_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    return metrics
