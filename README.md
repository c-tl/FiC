<h1 align="center">Found in Conversation: LLMs Teach Themselves to Close the Multi-Turn Gap</h1>

<p align="center">
  <a href="https://cs.stanford.edu/~tlchen/">Tianlang Chen</a>,
  <a href="https://cs.stanford.edu/~shirwu/">Shirley Wu</a>,
  <a href="https://cs.stanford.edu/people/jure/">Jure Leskovec</a>
  <br>
  Stanford
</p>


<p align="center">
  <a href="https://neurips.cc/virtual/2026/poster/148841"><img src="https://img.shields.io/badge/NeurIPS-2026-1f6feb.svg" alt="NeurIPS 2026"></a>
  <a href="https://arxiv.org/abs/2605.24432"><img src="https://img.shields.io/badge/arXiv-2605.24432-b31b1b.svg" alt="arXiv 2605.24432"></a>
  <a href="https://c-tl.github.io/FiC/"><img src="https://img.shields.io/badge/Project-Page-6a4ce2.svg" alt="Project page"></a>
</p>

> Contact: tlchen@cs.stanford.edu 

**TLDR:** LLMs solve a task well when all information is specified in one turn, but degrade significantly when the necessary details arrive across multiple conversational turns, which is how users typically interact. FiC lets the model teach itself to close this gap, recovering 92–100% of single-turn accuracy.

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Overview of FiC. Stage 1, supervised fine-tuning: build a multi-turn corpus by sharding single-turn problems, construct gold answers that defer at intermediate turns and answer at the final turn, and train a LoRA adapter with a causal-LM loss. Stage 2, View-Asymmetric Self-Distillation: the frozen backbone on the single-turn teacher view and the backbone plus LoRA on the multi-turn student view, aligned with a Jensen-Shannon loss on the final answer.">
</p>
<p align="center">
  <em>Overview of Found in Conversation (FiC).</em>
</p>

## Problem: Lost in Conversation

Users rarely specify a task in a single message. They start with an underspecified request and add details over later turns. [Laban et al.](https://arxiv.org/abs/2505.06120) show that LLMs handle this setting poorly. Across 15 leading models, task performance drops by 39% on average when the same information arrives over multiple turns instead of in one prompt.

## Method

FiC trains a LoRA adapter on the model's own frozen backbone in two stages.

**Stage 1: SFT for grounded context.** Supervised fine-tuning on sharded multi-turn conversations teaches the model to defer while information is missing and to answer once it is complete. This serves as a behavioral warm-start.

**Stage 2: View-Asymmetric Self-Distillation (VASD).** The same backbone sees two views of the same information. The frozen model on the single-turn view teaches its LoRA-adapted copy on the multi-turn view through a token-level distillation loss on the final answer.

**VASD highlights**

- **Dense signal.** Token-level supervision avoids sparse-reward credit assignment.
- **Aligned signal.** The teacher-student gap is exactly the multi-turn gap.
- **No external teacher required.** The asymmetry is in the input view, not capacity.

## Results

<p align="center">
  <img src="assets/results.png" width="65%" alt="Bar chart of accuracy on Math (GSM8K) for five models. Multi-turn accuracy with FiC is 60.4 for Llama-3.2-3B, 71.7 for Llama-3.1-8B, 78.7 for Qwen2.5-7B, 77.1 for OLMo-2-13B and 82.4 for Phi-4-14B, well above each multi-turn baseline and close to the single-turn baseline. Single-turn attainment is 100%, 100%, 93%, 94% and 92%.">
</p>

## Usage

### Setup

```bash
pip install -r requirements.txt
```

- `OPENAI_API_KEY`: required for the user simulator gpt-4o-mini.
- `HF_TOKEN`: required for the gated Llama checkpoints.

### Training

```bash
bash launch_sft.sh llama # Stage 1: SFT

SFT_ADAPTER=$SFT_ADAPTER_PATH \
bash launch_vasd.sh llama # Stage 2: VASD
```

### Evaluation

```bash
LORA_ADAPTER_PATH=$VASD_ADAPTER_PATH \
python run_simulations.py --models llama-3.1 --N_sharded_runs 10
```

## Acknowledgements

This codebase builds on [Lost in Conversation](https://github.com/microsoft/lost_in_conversation) by Laban et al.

## Citation

```bibtex
@article{chen2026found,
  title   = {Found in Conversation: {LLM}s Teach Themselves to Close the Multi-Turn Gap},
  author  = {Chen, Tianlang and Wu, Shirley and Leskovec, Jure},
  journal = {Advances in Neural Information Processing Systems},
  year    = {2026}
}
```
