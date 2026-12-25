"""Pairwise relevance using the Qwen3 reranker chat template."""
from typing import Any

import torch

from ..retrieval.dense_index import TASK, autocast, precision, resolve_device

MODEL = "Qwen/Qwen3-Reranker-0.6B"
PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on "
          "the Query and the Instruct provided. Note that the answer can only be "
          "\"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class QwenReranker:
    def __init__(self, model_name: str = MODEL, device: str = "auto",
                 batch_size: int = 64, model_bundle: Any = None) -> None:
        self.device = resolve_device(device)
        self.batch_size = batch_size
        if model_bundle is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
            model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=precision(self.device)
            ).to(self.device)
        else:
            tokenizer, model = model_bundle
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.labels = [tokenizer.convert_tokens_to_ids(s) for s in ("no", "yes")]
        self.prefix = tokenizer.encode(PREFIX, add_special_tokens=False)
        self.suffix = tokenizer.encode(SUFFIX, add_special_tokens=False)

    @torch.inference_mode()
    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores = []
        for start in range(0, len(pairs), self.batch_size):
            prompts = [f"<Instruct>: {TASK}\n<Query>: {q}\n<Document>: {d}"
                       for q, d in pairs[start:start + self.batch_size]]
            tokens = self.tokenizer(prompts, add_special_tokens=False, truncation=True,
                                    max_length=512 - len(self.prefix) - len(self.suffix))
            ids = [self.prefix + row + self.suffix for row in tokens["input_ids"]]
            batch = self.tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in batch.items()}
            with autocast(self.device):
                logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits
            scores.extend(logits[:, -1, self.labels].float().softmax(-1)[:, 1].tolist())
        return scores
