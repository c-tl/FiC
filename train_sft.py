import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset, SequentialSampler

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)
from peft import LoraConfig, PeftModel, get_peft_model

MODEL_MAP = {
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
    "llama32": "meta-llama/Llama-3.2-3B-Instruct",
    "phi": "microsoft/phi-4",
    "olmo2": "allenai/OLMo-2-1124-13B-Instruct",
}

# Per-architecture LoRA target modules. Phi-4 fuses qkv into a single qkv_proj and gate/up into gate_up_proj.
LORA_TARGETS_BY_MODEL = {
    "llama":   ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "qwen":    ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "llama32": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "phi":     ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"],
    "olmo2":   ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def encode_example(messages, tokenizer, max_length):
    """Tokenize a conversation with chat template; mask everything except assistant spans."""
    full = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False,
    )
    labels = [-100] * len(full)
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        before_ids = tokenizer.apply_chat_template(
            messages[:i], tokenize=True, add_generation_prompt=True,
        )
        upto_ids = tokenizer.apply_chat_template(
            messages[:i + 1], tokenize=True, add_generation_prompt=False,
        )
        for j in range(len(before_ids), len(upto_ids)):
            if j < len(full):
                labels[j] = full[j]

    if len(full) > max_length:
        full = full[:max_length]
        labels = labels[:max_length]
    return full, labels


class SFTDataset(Dataset):
    def __init__(self, examples, tokenizer, max_length):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        msgs = self.examples[idx]["messages"]
        ids, labels = encode_example(msgs, self.tokenizer, self.max_length)
        return {
            "input_ids": ids,
            "labels": labels,
            "attention_mask": [1] * len(ids),
        }


@dataclass
class PadCollator:
    pad_id: int
    label_pad_id: int = -100

    def __call__(self, features):
        max_len = max(len(f["input_ids"]) for f in features)
        out = {"input_ids": [], "labels": [], "attention_mask": []}
        for f in features:
            pad = max_len - len(f["input_ids"])
            out["input_ids"].append(f["input_ids"] + [self.pad_id] * pad)
            out["labels"].append(f["labels"] + [self.label_pad_id] * pad)
            out["attention_mask"].append(f["attention_mask"] + [0] * pad)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}


class NoShuffleTrainer(Trainer):
    """Keeps the ordered->shuffled traversal intact: no per-epoch reshuffling.

    Accelerate's prepared DataLoader handles per-rank sharding; we only need
    to guarantee that the underlying sampler is sequential.
    """

    def _get_train_sampler(self, dataset=None):
        ds = dataset if dataset is not None else self.train_dataset
        if ds is None:
            return None
        return SequentialSampler(ds)


def build_combined(data_dir, model_type, seed, data_files=None):
    """If data_files is provided, concat those files in order (each internally
    shuffled once). Otherwise default to [ordered, shuffled]."""
    if data_files is None:
        paths = [
            Path(data_dir) / f"sft_train_ordered_{model_type}.jsonl",
            Path(data_dir) / f"sft_train_shuffled_{model_type}.jsonl",
        ]
    else:
        paths = [Path(p) for p in data_files]
    combined = []
    sizes = []
    for i, p in enumerate(paths):
        chunk = load_jsonl(p)
        random.Random(seed + i).shuffle(chunk)
        combined.extend(chunk)
        sizes.append(len(chunk))
    return combined, sizes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_type", choices=list(MODEL_MAP.keys()), required=True)
    ap.add_argument("--data_dir", default="data/_sft")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--per_device_batch", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--max_length", type=int, default=2048)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume_adapter", default=None,
                    help="Path to a previously-trained LoRA adapter to continue training from. "
                         "If set, skips the fresh get_peft_model and loads the existing adapter as trainable.")
    ap.add_argument("--data_files", nargs="+", default=None,
                    help="Explicit list of jsonl files to concat (in order, no reshuffle between). "
                         "Overrides the default ordered+shuffled convention.")
    args = ap.parse_args()

    set_seed(args.seed)
    base_model = MODEL_MAP[args.model_type]

    is_main = int(os.environ.get("RANK", "0")) == 0
    if is_main:
        print(f"[sft] base model: {base_model}")
        print(f"[sft] output dir: {args.output_dir}")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    combined, sizes = build_combined(args.data_dir, args.model_type, args.seed, args.data_files)
    if is_main:
        print(f"[sft] chunks={sizes}  total={len(combined)}")
    # For save_steps computation: one epoch = one pass over the first chunk
    # (each --data_files entry is one epoch).
    n_first = sizes[0]

    train_ds = SFTDataset(combined, tokenizer, args.max_length)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    eff_batch = args.per_device_batch * args.grad_accum * world_size
    # Save once per epoch (one checkpoint per chunk).
    steps_per_chunk = math.ceil(n_first / eff_batch)
    save_steps = max(1, steps_per_chunk)
    total_steps = math.ceil(len(combined) / eff_batch)
    if is_main:
        print(f"[sft] world_size={world_size}  effective_batch={eff_batch}")
        print(f"[sft] steps_per_chunk={steps_per_chunk}  save_steps={save_steps}  total_steps={total_steps}")

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    if args.resume_adapter:
        if is_main:
            print(f"[sft] resuming LoRA from: {args.resume_adapter}")
        model = PeftModel.from_pretrained(model, args.resume_adapter, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            target_modules=LORA_TARGETS_BY_MODEL[args.model_type],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
    if is_main:
        model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=1,          # single pass over concatenated ordered+shuffled
        per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        logging_steps=10,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=None,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        optim="adamw_torch",
        seed=args.seed,
        report_to=[],
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )

    trainer = NoShuffleTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        tokenizer=tokenizer,
        data_collator=PadCollator(pad_id=tokenizer.pad_token_id),
    )

    # Auto-resume from latest checkpoint in output_dir if one exists (preempt-safe).
    ckpts = sorted(
        Path(args.output_dir).glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[1]),
    )
    resume_ckpt = str(ckpts[-1]) if ckpts else None
    if resume_ckpt and is_main:
        print(f"[sft] auto-resume from checkpoint: {resume_ckpt}")
    trainer.train(resume_from_checkpoint=resume_ckpt)

    if is_main:
        final_dir = Path(args.output_dir) / "final"
        trainer.model.save_pretrained(final_dir)
        tokenizer.save_pretrained(final_dir)
        print(f"[sft] final adapter saved to {final_dir}")


if __name__ == "__main__":
    main()
