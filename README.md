# Mixture-of-Thought-Tokens: Unifying Perception and Reasoning for Free-form Multimodal Grounding

<p align="center">
  <a href="https://arxiv.org/abs/2607.24407"><img src="https://img.shields.io/badge/arXiv-2607.24407-b31b1b.svg" alt="arXiv"></a>
  <a href="https://github.com/TG0110/Motto"><img src="https://img.shields.io/badge/Code-GitHub-181717.svg" alt="GitHub"></a>
  <a href="https://tg0110.github.io/prbench.github.io/"><img src="https://img.shields.io/badge/PR--Bench-Project%20Page-2ea44f.svg" alt="PR-Bench Project Page"></a>
  <a href="https://huggingface.co/datasets/thisis1go/PR-Bench"><img src="https://img.shields.io/badge/PR--Bench-Hugging%20Face-ffcc4d.svg" alt="PR-Bench on Hugging Face"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#release-status">Release Status</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#inference">Inference</a> ·
  <a href="#pr-bench">PR-Bench</a> ·
  <a href="#citation">Citation</a>
</p>

## News 🎉
- **[2026-07-27]** We released the official implementation of **Motto**.

* **[2026-07-25]** We released the official **[PR-Bench evaluation code](https://github.com/TG0110/PR-Bench)** and **[evaluation data](https://huggingface.co/datasets/thisis1go/PR-Bench)**, including evaluation scripts, images, and annotations. We welcome researchers to evaluate their models on PR-Bench.

* **[2026-07-23]** We launched the official **[PR-Bench leaderboard](https://tg0110.github.io/prbench.github.io/)** for tracking and comparing model performance on the benchmark.

- **[2026-07-11]** Our paper **"Mixture-of-Thought-Tokens: Unifying Perception and Reasoning for Free-form Multimodal Grounding"** has been accepted by **ACM Multimedia 2026 (ACM MM 2026)**.

## Overview 🔍

**Motto** (Mixture-of-Thought-Tokens) is a unified framework for free-form multimodal
grounding. It is designed to bridge the gap between fine-grained visual perception
and compositional semantic reasoning, enabling a single model to ground diverse and
arbitrary queries.

Motto introduces two key components:

- **Spatially-Grounded Thought Tokenization** explicitly aligns thought tokens with
  spatial locations, providing clear spatial correspondence and interpretable visual
  evidence.
- **Context-Adaptive Chain-of-Tokens** dynamically selects between perceptual and
  reasoning-oriented grounding within an interleaved reasoning process, allowing the
  model to adapt to queries of different complexity.

The framework supports a broad range of grounding scenarios, including short referring
expressions, long and reasoning-intensive descriptions, multiple targets, rejection of
invalid references, visual prompts, and multi-image grounding.

This repository contains the Motto model architecture and a minimal single-image
inference pipeline. It is the official code repository for the paper
**“Mixture-of-Thought-Tokens: Unifying Perception and Reasoning for Free-form
Multimodal Grounding.”**

## Release Status 🚀

| Component | Status |
| --- | --- |
| Paper | Available |
| Model code | Available |
| Model checkpoints | **Coming soon** |
| PR-Bench dataset | Available |
| PR-Bench evaluation toolkit | Available |


## Installation ⚙️

Create a Python environment and install the runtime dependencies:

```bash
conda create -n motto python=3.10 -y
conda activate motto

pip install torch transformers pillow qwen-vl-utils
```

Clone this repository:

```bash
git clone https://github.com/TG0110/Motto.git
cd Motto
```

The exact dependency versions used for the official checkpoints will be published
together with the model release.

## Inference 🤖

Run single-image grounding with:

```bash
python tools/infer_one.py \
  --checkpoint_path /path/to/motto-checkpoint \
  --image_path /path/to/image.jpg \
  --phrase "the person wearing a red jacket" \
  --output_path outputs/prediction.jpg
```

The default prompt asks the model to locate the target phrase in the input image. A
complete custom prompt can be supplied with `--question`:

```bash
python tools/infer_one.py \
  --checkpoint_path /path/to/motto-checkpoint \
  --image_path /path/to/image.jpg \
  --question "Which object would be used to protect someone from the rain?" \
  --output_path outputs/reasoning_prediction.jpg
```

## PR-Bench 📊

The paper also introduces **PR-Bench**, a referring expression comprehension benchmark
for diagnosing the perception-reasoning gap in multimodal grounding models. PR-Bench
contains 6,000 curated image-expression pairs across six categories:

- Visual-cue Perception: **Attribute**, **Position**, and **Interaction**;
- Compositional Reasoning: **Relation**, **Commonsense**, and **Rejection**.

PR-Bench is a benchmark contribution of the Motto paper, while this repository focuses
primarily on the Motto model and its inference code.

- [PR-Bench project page and leaderboard](https://tg0110.github.io/prbench.github.io/)
- [PR-Bench repository](https://github.com/TG0110/PR-Bench)
- [PR-Bench dataset on Hugging Face](https://huggingface.co/datasets/thisis1go/PR-Bench)

## Citation 📚

If you find Motto or PR-Bench useful in your research, please cite our paper.

```bibtex
@article{gao2026motto,
  title   = {Mixture-of-Thought-Tokens: Unifying Perception and Reasoning for Free-form Multimodal Grounding},
  author  = {Gao, Tianyi and Fang, Han and Ding, Tianyi and Li, Hao and Wei, Xin and Sun, Hongbo and Dong, Xiaodong and Yuan, Ye and Xu, Jinglin and Liang, Kongming and Sun, Hao and Xin, Jingmin},
  journal = {arXiv preprint arXiv:2607.24407},
  year    = {2026}
}
```

## Contact ✉️

For questions about Motto, PR-Bench, or benchmark submissions, please contact:

```text
tyigao@stu.xjtu.edu.cn
```
