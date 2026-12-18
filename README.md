<div align="center">

# CHDP: Cooperative Hybrid Diffusion Policies for Reinforcement Learning in Parameterized Action Space

**Bingyi Liu**<sup>1,2</sup>, **Jinbo He**<sup>1</sup>, **Haiyong Shi**<sup>1</sup>, **Enshu Wang**<sup>3\*</sup>, **Weizhen Han**<sup>1\*</sup>, **Jingxiang Hao**<sup>3</sup>, **Peixi Wang**<sup>1</sup>, **Zhuangzhuang Zhang**<sup>4</sup>

<sup>1</sup>Wuhan University of Technology &nbsp;|&nbsp; <sup>2</sup>Hubei Key Lab of Transportation IoT &nbsp;|&nbsp; <sup>3</sup>Wuhan University &nbsp;|&nbsp; <sup>4</sup>City University of Hong Kong

</div>

---

Official implementation of **CHDP** (*AAAI 2026*). CHDP formulates Parameterized Action MDP (PAMDP) control as a cooperative game between a **discrete latent diffusion policy** and a **continuous parameter diffusion policy**, bridged by a **learnable Q-guided codebook** and trained via **sequential policy updates**.

<p align="center">
  <img src="assets/chdp_overview.png" alt="CHDP Framework Overview" width="100%">
</p>
<p align="center">
  <em>Overview of CHDP. (Left) Inference: the discrete diffusion policy generates a latent vector <code>e</code> quantized by the Q-guided codebook into discrete action <code>a<sup>d</sup></code> and codeword <code>e<sub>k</sub></code>, which conditions the continuous diffusion policy for <code>a<sup>c</sup></code>. (Right) Training: sequential policy updates optimize the discrete policy first, followed by joint updates of the continuous policy and codebook.</em>
</p>

## Engineering Improvements in This Release

Compared with the paper version, this release incorporates three key engineering improvements:

- **GPU-Resident Replay Buffer**: Stores the replay buffer directly on the training GPU to eliminate per-step CPU-to-GPU transfer overhead.
- **Recency-Biased Replay Sampling**: Introduces bucketed linear recency-decay sampling (with a minimum weight floor) to prioritize fresh transitions and accelerate convergence in large discrete action spaces.
- **Step-2 Discrete Latent Smoothing**: Applies Gaussian smoothing noise to the Step-2 discrete latent embedding when the codebook is enabled, improving stability across complex and high-dimensional tasks.

## Limitations & Future Work

- **Toward More Realistic Benchmarks**: While CHDP achieves strong results across all 8 standard PAMDP benchmarks, several of these classic environments (`Platform`, `Goal`, `Catch Point`, `Hard Move`) are somewhat outdated and toy compared to modern control tasks. Given that reinforcement learning in hybrid action spaces remains relatively under-explored, we hope to extend this line of work to **harder and more realistic scenarios**.
- **More Principled Online Diffusion RL**: CHDP currently adapts Diffusion-QL—originally designed for **offline RL**—directly to the **online RL** setting by combining Q-guidance with a diffusion behavior-cloning loss over the replay buffer. While effective in practice (especially with recency-biased replay), backpropagating Q-gradients through multi-step denoising chains while anchoring to historical online data is not the most elegant formulation. Exploring more principled ways to integrate generative policies with online RL (e.g., flow matching, one-step distillation, or weighted diffusion objectives) is an exciting direction for future work.

## Benchmark Results

Evaluated under the paper's exact protocol: mean success rate (± std., %) across **5 fixed seeds**, where each run is scored by the average of its final 5 evaluations (`Platform`: mean episode reward × 100). `CHDP (This Repo*)` reflects the engineering improvements introduced in this release, while `CHDP (Paper)` and the five baselines are from the original paper.

| Environment | HPPO | PATD3 | PDQN-TD3 | HHQN-TD3 | HyAR-TD3 | CHDP (Paper) | **CHDP (This Repo\*)** |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Goal** | 0.0 ± 0.0 | 0.0 ± 0.0 | 71.4 ± 4.3 | 0.0 ± 0.0 | 77.3 ± 4.2 | 80.9 ± 4.9 | **78.9 ± 6.1** |
| **Hard Goal** | 0.0 ± 0.0 | 43.0 ± 10.0 | 0.0 ± 0.0 | 1.2 ± 0.7 | 60.2 ± 5.0 | 79.5 ± 5.0 | **80.4 ± 5.4** |
| **Platform** | 66.3 ± 0.9 | 95.1 ± 3.6 | 96.7 ± 4.1 | 56.7 ± 29.4 | 96.6 ± 2.2 | 99.7 ± 0.2 | **99.3 ± 1.1** |
| **Catch Point** | 55.7 ± 5.2 | 86.7 ± 8.3 | 89.8 ± 3.2 | 23.7 ± 5.5 | 86.6 ± 0.9 | 93.8 ± 0.6 | **93.0 ± 1.6** |
| **Hard Move (`n=4`)** | 3.3 ± 1.3 | 63.9 ± 20.5 | 79.7 ± 4.8 | 81.8 ± 3.5 | 91.4 ± 2.4 | 94.2 ± 1.7 | **93.9 ± 1.6** |
| **Hard Move (`n=6`)** | 2.5 ± 0.4 | 9.8 ± 5.6 | 31.1 ± 8.1 | 47.1 ± 27.6 | 92.3 ± 0.6 | 93.9 ± 1.0 | **94.6 ± 1.9** |
| **Hard Move (`n=8`)** | 2.3 ± 0.9 | 4.6 ± 2.1 | 6.6 ± 2.5 | 18.8 ± 8.9 | 88.3 ± 1.9 | 90.6 ± 2.2 | **90.7 ± 5.8** |
| **Hard Move (`n=10`)** | 3.4 ± 0.5 | 10.3 ± 2.0 | 3.3 ± 0.5 | 11.3 ± 6.3 | 69.0 ± 5.6 | 79.8 ± 5.4 | **82.3 ± 5.1** |
| **Average (8 Envs)** | 16.7 | 39.2 | 47.3 | 30.1 | 82.7 | 89.05 | **89.14** |

<p align="center">
  <img src="assets/learning_curves.png" alt="CHDP Learning Curves across 8 PAMDP Benchmarks" width="100%">
</p>
<p align="center">
  <em>Learning curves across all 8 PAMDP benchmarks (mean ± 1 std. over 5 seeds). Compared with the original paper implementation (dashed blue), this release (solid red) achieves substantially faster convergence on large and complex hybrid action spaces (e.g., <code>Hard Goal</code> and <code>Hard Move</code>).</em>
</p>

## Installation

```bash
git clone https://github.com/Jinbo-He/CHDP.git
cd CHDP
python -m venv .venv
source .venv/bin/activate
pip install -e .
# Optional logging extras (TensorBoard / W&B):
pip install -e ".[logging]"
```

> All benchmark environments (`platform`, `goal`, `hard_goal`, `simple_catch`, `hard_move`) are bundled under `harl/envs/`.

## Quick Start

```bash
# Platform / Goal / Hard Goal / Catch Point
python examples/train.py --env platform --exp_name platform_run
python examples/train.py --env goal --exp_name goal_run
python examples/train.py --env hard_goal --exp_name hard_goal_run
python examples/train.py --env simple_catch --exp_name catch_run

# Hard Move (n = 4, 6, 8, 10 -> 2^n discrete actions)
python examples/train.py --env hard_move --act_dim 4 --exp_name hm4
python examples/train.py --env hard_move --act_dim 6 --exp_name hm6
python examples/train.py --env hard_move --act_dim 8 --exp_name hm8
python examples/train.py --env hard_move --act_dim 10 --exp_name hm10
```

Evaluate a saved checkpoint or launch batched `screen` runs via [run.sh](run.sh):

```bash
python examples/train.py --env hard_move --act_dim 6 --model_dir results/.../models/best_model/seed_4529 --eval_only
PYTHON_BIN=$(which python) bash run.sh
```

## Citation

If you find this repository helpful, please cite our AAAI 2026 paper:

```bibtex
@inproceedings{liu2026chdp,
  title     = {{CHDP:} Cooperative Hybrid Diffusion Policies for Reinforcement Learning in Parameterized Action Space},
  author    = {Liu, Bingyi and He, Jinbo and Shi, Haiyong and Wang, Enshu and Han, Weizhen and Hao, Jingxiang and Wang, Peixi and Zhang, Zhuangzhuang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  pages     = {23640--23648},
  year      = {2026},
  doi       = {10.1609/AAAI.V40I28.39537}
}
```
