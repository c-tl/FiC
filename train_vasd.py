"""View-Asymmetric Self-Distillation (VASD).

Teacher: base model on single-turn concat-view prompt.
Student: LoRA model on the multi-turn trace. 

"""
import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)
from peft import PeftModel

MODEL_MAP = {
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
    "llama32": "meta-llama/Llama-3.2-3B-Instruct",
    "phi": "microsoft/phi-4",
    "olmo2": "allenai/OLMo-2-1124-13B-Instruct",
}

# Matches tasks/math/task_math.py: populate_concat_prompt wraps a bullet-list
# of shards in the "Q: ...\nA:" template from prompts/math/math_full_prompt.txt.
MATH_FULL_TEMPLATE = "Q: [[QUESTION]]\nA:"


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_distill_records_math(sft_path):
    """Parse sft_train_ordered_{model}.jsonl -> list of
    {task_id, system, shards, final_answer}. The intermediate turns are
    generated on-policy at runtime, so only the final answer is kept.
    Requires 'ordered' so shards[0] is the goal-revealing shard.
    """
    out = []
    for r in load_jsonl(sft_path):
        msgs = r["messages"]
        system = msgs[0]["content"] if msgs and msgs[0]["role"] == "system" else ""
        shards = [m["content"] for m in msgs if m["role"] == "user"]
        assistants = [m["content"] for m in msgs if m["role"] == "assistant"]
        if len(shards) < 2 or not assistants:
            continue
        out.append({
            "task_id": r["task_id"],
            "system": system,
            "shards": shards,
            "final_answer": assistants[-1],
        })
    return out


class DistillDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        return self.records[idx]


@dataclass
class PassthroughCollator:
    """Yield the batch as a list of raw dicts; on-policy generation and
    tokenization happen inside compute_loss."""

    def __call__(self, features):
        return {"raw": list(features)}


def encode_final_only(messages, tokenizer, max_length):
    """Tokenize full chat template; supervise ONLY the last assistant span."""
    full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    labels = [-100] * len(full)
    last = max(i for i, m in enumerate(messages) if m["role"] == "assistant")
    before = tokenizer.apply_chat_template(messages[:last], tokenize=True, add_generation_prompt=True)
    upto = tokenizer.apply_chat_template(messages[:last + 1], tokenize=True, add_generation_prompt=False)
    for j in range(len(before), len(upto)):
        if j < len(full):
            labels[j] = full[j]
    if len(full) > max_length:
        full = full[:max_length]
        labels = labels[:max_length]
    return full, labels


def pad_batch(ids_list, labels_list, pad_id, device):
    max_len = max(len(x) for x in ids_list)
    B = len(ids_list)
    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    labels = torch.full((B, max_len), -100, dtype=torch.long)
    attn = torch.zeros((B, max_len), dtype=torch.long)
    for i, (ids, lab) in enumerate(zip(ids_list, labels_list)):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        labels[i, :len(lab)] = torch.tensor(lab, dtype=torch.long)
        attn[i, :n] = 1
    return input_ids.to(device), labels.to(device), attn.to(device)


def gen_intermediate_turns(underlying, tokenizer, system, shards, max_new_tokens, temperature, device):
    """Generate the N-1 intermediate assistant turns one by one under the student (LoRA on).

    Runs in eval mode + no_grad + use_cache=True (temporarily). Returns list
    of decoded turn strings in shard order.
    """
    messages = [{"role": "system", "content": system}]
    turns = []
    N = len(shards)
    for t in range(N - 1):
        messages.append({"role": "user", "content": shards[t]})
        prompt_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
        ).to(device)
        attn = torch.ones_like(prompt_ids)
        out = underlying.generate(
            input_ids=prompt_ids,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=1.0,
            pad_token_id=tokenizer.pad_token_id,
            use_cache=True,
        )
        gen_ids = out[0, prompt_ids.shape[1]:]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        messages.append({"role": "assistant", "content": text})
        turns.append(text)
    return turns


def distill_divergence(s_log_probs, t_log_probs, loss_type):
    """Per-token divergence averaged over supervised positions.

    Inputs are log-softmax rows of shape (N, V) already aligned position-wise.
    """
    if loss_type == "kl_forward":
        t_p = t_log_probs.exp()
        return (t_p * (t_log_probs - s_log_probs)).sum(-1).mean()
    if loss_type == "kl_reverse":
        s_p = s_log_probs.exp()
        return (s_p * (s_log_probs - t_log_probs)).sum(-1).mean()
    if loss_type == "jsd":
        t_p = t_log_probs.exp()
        s_p = s_log_probs.exp()
        m_p = 0.5 * (t_p + s_p)
        m_lp = m_p.clamp_min(1e-12).log()
        kl_t = (t_p * (t_log_probs - m_lp)).sum(-1)
        kl_s = (s_p * (s_log_probs - m_lp)).sum(-1)
        return (0.5 * (kl_t + kl_s)).mean()
    raise ValueError(f"unknown loss_type={loss_type}")


def gather_supervised_per_example(logits, labels):
    """Per-example shift-by-one + gather. Returns a list of logits_i (the
    logits at example i's supervised positions) so that downstream code can
    align student vs. teacher spans example-by-example (important when
    student gets truncated)."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return [shift_logits[i][shift_labels[i] != -100] for i in range(shift_logits.size(0))]


class DistillTrainer(Trainer):
    def __init__(
        self, *args,
        distill_tokenizer,
        max_length,
        loss_type,
        refusal_temperature,
        refusal_max_tokens,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # compute_loss() returns a per-micro-batch mean and ignores
        # num_items_in_batch. Newer transformers (e.g. 4.49) divide the loss by
        # gradient_accumulation_steps only when model_accepts_loss_kwargs is
        # False, and a PEFT model's forward(**kwargs) makes it True, so the
        # gradient became the SUM over the GA micro-batches (4x with GA=4).
        # Older transformers (4.44) scale in accelerator.backward instead and
        # ignore this attribute.
        self.model_accepts_loss_kwargs = False
        self._tok = distill_tokenizer
        self._max_len = max_length
        self._loss_type = loss_type
        self._r_temp = refusal_temperature
        self._r_max = refusal_max_tokens
        self._rng = random.Random()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        raw = inputs["raw"]
        device = next(model.parameters()).device
        underlying = model.module if hasattr(model, "module") else model

        underlying.eval()
        student_msgs_list, teacher_msgs_list = [], []
        with torch.no_grad():
            for ex in raw:
                shards = list(ex["shards"])
                if len(shards) > 2:
                    rest = shards[1:]
                    self._rng.shuffle(rest)
                    shards = [shards[0]] + rest
                turns = gen_intermediate_turns(
                    underlying, self._tok, ex["system"], shards,
                    self._r_max, self._r_temp, device,
                )
                concat_query = math_concat_builder(shards)
                final_answer = ex["final_answer"]
                msgs = [{"role": "system", "content": ex["system"]}]
                for i, sh in enumerate(shards):
                    msgs.append({"role": "user", "content": sh})
                    if i < len(shards) - 1:
                        msgs.append({"role": "assistant", "content": turns[i]})
                msgs.append({"role": "assistant", "content": final_answer})
                student_msgs_list.append(msgs)
                teacher_msgs_list.append([
                    {"role": "system", "content": ex["system"]},
                    {"role": "user", "content": concat_query},
                    {"role": "assistant", "content": final_answer},
                ])
        underlying.train()

        s_ids, s_lab = zip(*[
            encode_final_only(m, self._tok, self._max_len) for m in student_msgs_list
        ])
        t_ids, t_lab = zip(*[
            encode_final_only(m, self._tok, self._max_len) for m in teacher_msgs_list
        ])
        s_in, s_labels, s_attn = pad_batch(s_ids, s_lab, self._tok.pad_token_id, device)
        t_in, t_labels, t_attn = pad_batch(t_ids, t_lab, self._tok.pad_token_id, device)

        student_out = model(input_ids=s_in, attention_mask=s_attn, use_cache=False)
        with torch.no_grad(), underlying.disable_adapter():
            teacher_out = underlying(input_ids=t_in, attention_mask=t_attn, use_cache=False)

        # Per-example gather so we can align truncated student spans with their
        # (usually untruncated) teacher counterpart.
        s_per = gather_supervised_per_example(student_out.logits, s_labels)
        t_per = gather_supervised_per_example(teacher_out.logits, t_labels)

        s_parts, t_parts = [], []
        for sl, tl in zip(s_per, t_per):
            n = min(sl.size(0), tl.size(0))
            if n == 0:
                continue
            s_parts.append(sl[:n])
            t_parts.append(tl[:n])

        if s_parts:
            s_pick = torch.cat(s_parts, dim=0)
            t_pick = torch.cat(t_parts, dim=0)
            s_logp = F.log_softmax(s_pick.float(), dim=-1)
            t_logp = F.log_softmax(t_pick.float(), dim=-1)
            loss = distill_divergence(s_logp, t_logp, self._loss_type)
        else:
            # Every example was truncated past its final-answer span; keep a
            # zero loss attached to the student graph so DDP backward still syncs.
            loss = student_out.logits.sum() * 0.0

        return (loss, student_out) if return_outputs else loss


def math_concat_builder(shards):
    bullets = "\n".join(f"- {s}" for s in shards) + "\n"
    return MATH_FULL_TEMPLATE.replace("[[QUESTION]]", bullets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_type", choices=list(MODEL_MAP.keys()), required=True)
    ap.add_argument("--sft_adapter", required=True,
                    help="Path to the SFT LoRA adapter to initialize the student from.")
    ap.add_argument("--data_file", default=None,
                    help="Default: data/_sft/sft_train_ordered_{model}.jsonl.")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--per_device_batch", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--num_epochs", type=int, default=1)
    ap.add_argument("--max_length", type=int, default=4096)
    ap.add_argument("--loss", choices=["jsd", "kl_forward", "kl_reverse"], default="jsd")
    ap.add_argument("--refusal_temperature", type=float, default=1.0)
    ap.add_argument("--refusal_max_tokens", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_steps", type=int, default=None,
                    help="Override default save_steps. Default: max(50, total_steps//8).")
    ap.add_argument("--logging_steps", type=int, default=5)
    ap.add_argument("--resume_from_checkpoint", default=None,
                    help="Path to a checkpoint-N dir to resume from, or 'auto' "
                         "to auto-detect the latest checkpoint in --output_dir.")
    args = ap.parse_args()

    set_seed(args.seed)
    base_model = MODEL_MAP[args.model_type]
    data_file = args.data_file or f"data/_sft/sft_train_ordered_{args.model_type}.jsonl"

    is_main = int(os.environ.get("RANK", "0")) == 0
    if is_main:
        print(f"[distill] base={base_model}")
        print(f"[distill] sft_adapter={args.sft_adapter}")
        print(f"[distill] data={data_file}  loss={args.loss}  out={args.output_dir}")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    records = load_distill_records_math(data_file)

    random.Random(args.seed).shuffle(records)
    if is_main:
        print(f"[distill] records={len(records)}")

    train_ds = DistillDataset(records)

    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    )
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model = PeftModel.from_pretrained(model, args.sft_adapter, is_trainable=True)
    if is_main:
        model.print_trainable_parameters()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    eff_batch = args.per_device_batch * args.grad_accum * world_size
    total_steps = math.ceil(len(records) * args.num_epochs / eff_batch)
    save_steps = args.save_steps if args.save_steps is not None else max(50, total_steps // 8)
    if is_main:
        print(f"[distill] world={world_size}  eff_batch={eff_batch}  "
              f"total_steps={total_steps}  save_steps={save_steps}  logging_steps={args.logging_steps}")

    targs = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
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
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )

    trainer = DistillTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        tokenizer=tokenizer,
        data_collator=PassthroughCollator(),
        distill_tokenizer=tokenizer,
        max_length=args.max_length,
        loss_type=args.loss,
        refusal_temperature=args.refusal_temperature,
        refusal_max_tokens=args.refusal_max_tokens,
    )

    resume = args.resume_from_checkpoint
    if resume == "auto":
        resume = True
    trainer.train(resume_from_checkpoint=resume)

    if is_main:
        final = Path(args.output_dir) / "final"
        trainer.model.save_pretrained(final)
        tokenizer.save_pretrained(final)
        print(f"[distill] final adapter saved to {final}")


if __name__ == "__main__":
    main()
