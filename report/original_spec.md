# DreamJEPA: JEPA-Style Latent World Model for VLA-Lite Offline Robot Control

## 0. Project Summary

**DreamJEPA** is a 1-week research prototype for offline robot control under limited compute.

The project combines:

- ACT / behavior cloning policy
- VLA-lite interface
- JEPA-style latent world model
- Action candidate generation
- World-model-based action reranking
- Optional preference-based reranking extension

The main idea is:

> Instead of training a large VLA or pixel-level world model, we train a compact latent predictive model inspired by JEPA-style world modeling. This world model predicts future latent representations conditioned on candidate actions, then uses the prediction to rerank actions proposed by an imitation policy.

The project is designed for:

- 1 week of work
- around 30 GPU-hours minimum
- no real robot requirement
- no large VLA fine-tuning requirement
- offline demonstrations only

---

## 1. High-Level Research Goal

### 1.1 Main Question

Can a lightweight JEPA-style latent world model improve action selection for an offline robot policy by reranking candidate action chunks?

### 1.2 Sub-questions

1. Does latent future prediction improve action selection over standard imitation learning?
2. Is latent prediction more useful than direct scalar progress prediction?
3. How much latency does action reranking add?
4. How many candidate action chunks are needed before reranking becomes useful?
5. Does the world model help most in uncertain or failure-prone states?
6. Can this be framed as a lightweight VLA-style embodied AI system?

---

## 2. Why JEPA-Style World Model?

Classic world models often try to predict raw pixels or full future observations. This is expensive and unstable.

A JEPA-style world model instead predicts in representation space:

```text
observation_t
      ↓ encoder
latent_t

observation_t+1
      ↓ target encoder
latent_t+1

latent_t + action_t
      ↓ predictor
predicted_latent_t+1
```

The model learns:

```text
predicted_latent_t+1 ≈ target_latent_t+1
```

This is attractive because:

- it avoids pixel reconstruction;
- it is lighter than video prediction;
- it focuses on semantic/predictive representations;
- it fits limited compute;
- it can be used for planning/reranking;
- it connects naturally to LeCun-style world model ideas.

---

## 3. Project Name Options

Recommended name:

```text
DreamJEPA
```

Alternative names:

```text
JEPA-ACT
DreamACT-JEPA
LatentDreamer-Robot
RoboJEPA
VLA-Lite-JEPA
```

Suggested full title:

```text
DreamJEPA: JEPA-Style Latent World Model for VLA-Lite Offline Robot Control
```

---

## 4. Expected Final Deliverables

By the end of the project, the repo should contain:

- working ACT / BC baseline;
- working offline robot dataset loader;
- trained baseline policy checkpoint;
- JEPA-style latent world model;
- action candidate generation module;
- action reranking module;
- evaluation script;
- result table;
- at least one rollout video or GIF;
- README written like a mini research report;
- limitations and future work;
- CV-ready project description.

Minimum viable result:

```text
ACT baseline vs ACT + JEPA-rerank comparison
```

Strong final result:

```text
ACT baseline
ACT + random candidate rerank
ACT + scalar world model rerank
ACT + JEPA-style latent world model rerank
ACT + hybrid JEPA/progress rerank
```

---

## 5. Recommended Dataset / Environment

### 5.1 Primary Recommendation

Use:

```text
LeRobot + PushT
```

Why:

- small enough for limited compute;
- already used in robot imitation learning examples;
- supports visual/state observations;
- supports continuous action;
- easy to produce rollout videos;
- suitable for ACT-style policies;
- suitable for latent world-model experiments.

### 5.2 Alternative Environments

If PushT setup fails, use one of:

```text
Robomimic Lift
Robomimic Can
Simple custom 2D pushing environment
Gymnasium continuous-control toy environment
```

### 5.3 Decision Rule

Use the first environment that works within Day 1.

Do not spend more than one day debugging environment setup.

If LeRobot/PushT does not run by the end of Day 1, switch to a simpler environment and complete the project.

---

## 6. System Architecture

### 6.1 Overall Pipeline

```text
Offline demonstrations
        ↓
Train ACT / BC policy
        ↓
Policy proposes action chunk
        ↓
Generate candidate action chunks
        ↓
JEPA-style world model predicts future latent for each candidate
        ↓
Scorer ranks candidates
        ↓
Execute best action
        ↓
Evaluate rollout
```

### 6.2 Model Components

```text
Observation Encoder Eθ
Target Encoder Etarget
Action-Conditioned Predictor Pφ
Progress Head Gψ
ACT / BC Policy π
Candidate Generator C
Reranker R
```

### 6.3 Data Flow

```text
o_t, s_t, instruction
        ↓
π(o_t, s_t, instruction)
        ↓
a_base

a_base
        ↓
candidate generator
        ↓
a_1, a_2, ..., a_K

o_t
        ↓
encoder
        ↓
z_t

o_t+1
        ↓
target encoder
        ↓
z_t+1

z_t, a_i
        ↓
predictor
        ↓
z_hat_t+1(i)

z_hat_t+1(i)
        ↓
scorer
        ↓
score_i

best_action = argmax(score_i)
```

---

## 7. VLA-Lite Framing

This project should not claim to train a full VLA model.

Use this framing:

> The project implements a lightweight VLA-style robot control interface where visual/state observations and language/task prompts condition an action policy. The main contribution is not language generalization, but latent world-model-assisted action selection under limited compute.

### 7.1 Input Modalities

Possible inputs:

- image observation;
- low-dimensional robot state;
- object state;
- task instruction;
- action history.

### 7.2 Language Conditioning

For single-task PushT, use templated instruction:

```text
"push the T-shaped block to the target"
"move the object into the goal area"
"align the block with the target"
```

Encode instruction using one of:

1. fixed one-hot task embedding;
2. small learned embedding;
3. frozen sentence-transformer embedding;
4. CLIP text embedding if already available.

Recommended for 1 week:

```text
Use fixed learned task embedding or sentence-transformer embedding.
```

Do not spend too much time on language modeling.

---

## 8. Baseline Policy

### 8.1 Baseline Choice

Use one of:

```text
ACT policy
Behavior Cloning MLP
Behavior Cloning CNN + MLP
Diffusion Policy only if setup is already available
```

Recommended:

```text
ACT or simple BC first
```

### 8.2 Policy Input

```text
o_t: image observation or state vector
s_t: low-dimensional state if available
e_text: instruction embedding
```

### 8.3 Policy Output

```text
a_t:t+H
```

where:

```text
H = action chunk length
```

Example:

```text
H = 8
H = 16
```

### 8.4 Policy Loss

```text
L_policy = mean_squared_error(a_pred, a_demo)
```

For action chunking:

```text
L_policy = Σ ||a_pred_t:t+H - a_demo_t:t+H||²
```

### 8.5 Baseline Evaluation

Record:

- rollout success rate;
- final progress;
- average return;
- inference latency;
- number of failed rollouts;
- video/GIF examples.

---

## 9. JEPA-Style Latent World Model

### 9.1 Core Idea

Train a model that predicts future latent representation from current latent and action.

```text
z_t = Eθ(o_t)
z_target_t+1 = Etarget(o_t+1)
z_hat_t+1 = Pφ(z_t, a_t:t+H)
```

Loss:

```text
L_JEPA = || z_hat_t+1 - stopgrad(z_target_t+1) ||²
```

### 9.2 Encoder Options

Option A: State encoder

```text
s_t → MLP → z_t
```

Pros:

- easiest;
- fastest;
- stable;
- low compute.

Cons:

- less visually interesting;
- weaker VLA framing.

Option B: Image encoder

```text
image_t → small CNN → z_t
```

Pros:

- better VLA/world-model framing;
- more impressive.

Cons:

- more compute;
- more debugging.

Option C: Hybrid encoder

```text
image_t → CNN → z_img
state_t → MLP → z_state
concat(z_img, z_state) → z_t
```

Recommended:

```text
Start with state encoder.
Then add image encoder if time remains.
```

### 9.3 Predictor Options

Simple predictor:

```text
concat(z_t, action_chunk) → MLP → z_hat_t+1
```

Better predictor:

```text
z_t + action_chunk sequence → GRU/Transformer → z_hat_t+1
```

Recommended for 1 week:

```text
MLP predictor first.
GRU only if action chunk modeling becomes important.
```

### 9.4 Target Encoder

Simplest version:

```text
target_encoder = encoder
```

Better version:

```text
target_encoder = EMA copy of encoder
```

Recommended:

```text
Start with shared encoder or stop-gradient target.
EMA is optional.
```

### 9.5 Avoid Collapse

Because JEPA-style representation learning can collapse if poorly regularized, use at least one of:

1. supervised state/progress auxiliary target;
2. variance regularization on latent vectors;
3. normalization of latent vectors;
4. frozen pretrained encoder;
5. target stop-gradient.

Recommended simple anti-collapse setup:

```text
Normalize z.
Use stop-gradient on target z.
Add progress prediction head.
```

---

## 10. Progress Head and Scoring

### 10.1 Why Add Progress Head?

Latent prediction alone gives representation learning, but action selection needs a scalar score.

Add a head:

```text
progress_hat = Gψ(z_hat_t+1)
```

The progress target can be:

```text
negative distance to goal
environment reward
improvement in distance-to-goal
success probability
```

### 10.2 Progress Loss

```text
L_progress = MSE(progress_hat, progress_true)
```

### 10.3 Combined World Model Loss

```text
L_total = L_JEPA + α L_progress
```

Recommended:

```text
α = 0.1 to 1.0
```

### 10.4 Candidate Score

Basic score:

```text
score(a_i) = progress_hat_i
```

Hybrid score:

```text
score(a_i) = progress_hat_i - β * latent_prediction_uncertainty_i
```

If risk is available:

```text
score(a_i) = progress_hat_i - λ * risk_hat_i
```

Recommended first version:

```text
score(a_i) = progress_hat_i
```

---

## 11. Candidate Action Generation

### 11.1 Base Action

Policy produces:

```text
a_base = π(o_t, instruction)
```

### 11.2 Candidate Set

Generate K candidates:

```text
a_1, a_2, ..., a_K
```

Candidate methods:

1. Gaussian noise around base action.
2. Dropout sampling from policy.
3. Sampling from stochastic policy head.
4. Perturb only first few actions in the action chunk.
5. Use multiple saved checkpoints.
6. Combine base policy with random exploration actions.

### 11.3 Recommended Candidate Method

For 1-week project:

```python
a_i = a_base + epsilon_i
epsilon_i ~ Normal(0, sigma)
```

Use:

```text
K = 4 or 8
sigma = 0.05 to 0.2 depending on action scale
```

### 11.4 Candidate Constraints

Clip actions to valid range:

```python
a_i = clip(a_i, action_low, action_high)
```

Do not allow candidates to violate environment action bounds.

---

## 12. Action Reranking

### 12.1 Basic Reranking

For each candidate:

```text
z_hat_i = Pφ(z_t, a_i)
score_i = Gψ(z_hat_i)
```

Select:

```text
a_selected = argmax_i score_i
```

Execute:

```text
first action from selected action chunk
```

or execute full chunk depending on environment setup.

### 12.2 Reranking Frequency

Options:

1. rerank every environment step;
2. rerank every H steps;
3. rerank every N control steps.

Recommended:

```text
Rerank every step first for simplicity.
```

If latency is high:

```text
Rerank every 4 steps.
```

### 12.3 Multi-step Latent Rollout

Optional:

```text
z_hat_t+1 = P(z_t, a_t)
z_hat_t+2 = P(z_hat_t+1, a_t+1)
...
```

Score:

```text
score = Σ predicted_progress_over_horizon
```

This is more world-model-like but more error-prone.

Recommended:

```text
Start with one-step prediction.
Add multi-step as ablation.
```

---

## 13. Preference-Based Dual Extension

If a second dual project is needed, build:

```text
PrefDream: Preference-Guided Action Reranking for Offline Robot Control
```

This reuses DreamJEPA infrastructure.

### 13.1 Preference Data

Create synthetic pairwise preferences from rollout quality:

```text
trajectory A > trajectory B if final_progress(A) > final_progress(B)
```

or from action chunks:

```text
candidate A > candidate B if actual_next_progress(A) > actual_next_progress(B)
```

### 13.2 Preference Model

Input:

```text
z_t, action_chunk
```

Output:

```text
reward/preference score rψ(z_t, a)
```

Pairwise probability:

```text
P(A > B) = sigmoid(rψ(A) - rψ(B))
```

Loss:

```text
L_pref = -log sigmoid(rψ(A) - rψ(B))
```

### 13.3 Preference Reranking

For candidates:

```text
score_i = rψ(z_t, a_i)
```

Select:

```text
a_selected = argmax_i score_i
```

### 13.4 Hybrid Reranking

Combine JEPA progress and preference score:

```text
score_i = progress_hat_i + γ * pref_score_i
```

This creates a strong dual-project story:

```text
DreamJEPA: predictive latent world model reranking
PrefDream: preference-based reranking
Hybrid: combine predictive dynamics and preferences
```

---

## 14. Evaluation Plan

### 14.1 Main Methods to Compare

Minimum:

| Method | Description |
|---|---|
| ACT / BC baseline | no reranking |
| ACT + random candidate | sanity check |
| ACT + scalar WM rerank | direct progress predictor |
| ACT + JEPA rerank | proposed method |

Stronger:

| Method | Description |
|---|---|
| ACT + preference rerank | dual extension |
| ACT + JEPA + preference | hybrid |
| Oracle rerank | upper bound using true environment progress |

### 14.2 Main Metrics

| Metric | Meaning |
|---|---|
| Success Rate | percentage of successful rollouts |
| Final Progress | distance/progress toward target |
| Average Return | environment reward |
| Failure Rate | failed rollouts |
| Latency per Step | runtime per decision |
| Reranking Overhead | extra time from candidate scoring |
| Candidate Count | number of candidates K |
| World Model Prediction Error | latent/progress prediction quality |

### 14.3 Ablations

Run:

```text
K = 1, 4, 8
sigma = 0.05, 0.1, 0.2
state encoder vs image encoder
scalar WM vs JEPA-style WM
one-step vs multi-step prediction
with language embedding vs without language embedding
```

Do not run all ablations if time is limited.

Priority:

1. baseline vs JEPA rerank;
2. K ablation;
3. scalar WM vs JEPA WM;
4. latency overhead;
5. failure case analysis.

---

## 15. Suggested Repository Structure

```text
DreamJEPA/
│
├── README.md
├── requirements.txt
├── setup.sh
│
├── configs/
│   ├── policy_act.yaml
│   ├── policy_bc.yaml
│   ├── world_model_scalar.yaml
│   ├── world_model_jepa.yaml
│   ├── rerank.yaml
│   └── pref_rerank.yaml
│
├── data/
│   └── README.md
│
├── src/
│   ├── train_policy.py
│   ├── train_scalar_world_model.py
│   ├── train_jepa_world_model.py
│   ├── train_preference_model.py
│   ├── eval_policy.py
│   ├── eval_rerank.py
│   ├── make_videos.py
│   │
│   ├── models/
│   │   ├── act_policy.py
│   │   ├── bc_policy.py
│   │   ├── encoders.py
│   │   ├── jepa_world_model.py
│   │   ├── scalar_world_model.py
│   │   ├── progress_head.py
│   │   └── preference_model.py
│   │
│   ├── envs/
│   │   ├── pusht_wrapper.py
│   │   └── simple_env_wrapper.py
│   │
│   ├── data/
│   │   ├── dataset_loader.py
│   │   ├── make_transition_dataset.py
│   │   └── make_preference_pairs.py
│   │
│   ├── planning/
│   │   ├── candidate_generator.py
│   │   ├── jepa_reranker.py
│   │   ├── preference_reranker.py
│   │   └── hybrid_reranker.py
│   │
│   └── utils/
│       ├── metrics.py
│       ├── logging.py
│       ├── visualization.py
│       └── seed.py
│
├── experiments/
│   ├── 01_act_baseline/
│   ├── 02_scalar_wm/
│   ├── 03_jepa_wm/
│   ├── 04_jepa_rerank/
│   ├── 05_pref_rerank/
│   └── 06_hybrid/
│
├── results/
│   ├── tables/
│   ├── plots/
│   ├── videos/
│   └── failure_cases/
│
└── report/
    ├── project_report.md
    └── figures/
```

---

## 16. One-Week Execution Plan

### Day 1: Environment Setup and Baseline Sanity Check

Goals:

- install dependencies;
- run environment;
- load dataset;
- run random policy rollout;
- run minimal BC/ACT training loop;
- save one rollout video.

Tasks:

1. Create repository.
2. Install LeRobot or selected environment.
3. Load PushT or fallback dataset.
4. Inspect observation/action shapes.
5. Implement or reuse BC/ACT baseline.
6. Run 100 to 500 training steps as smoke test.
7. Save first rollout.

End-of-day deliverable:

```text
Environment works.
Dataset loads.
Baseline script runs.
One video is saved.
```

Fallback rule:

```text
If PushT/LeRobot is still broken after Day 1, switch to a simpler environment.
```

---

### Day 2: Train Baseline Policy

Goals:

- train baseline policy;
- log training loss;
- evaluate policy;
- save checkpoint;
- create baseline video.

Tasks:

1. Train ACT/BC for a fixed budget.
2. Log loss curves.
3. Evaluate N rollouts.
4. Save checkpoint.
5. Save videos/GIFs.
6. Record baseline metrics.

Metrics:

```text
success rate
final progress
average return
latency
```

End-of-day deliverable:

```text
ACT/BC baseline result table.
Baseline checkpoint.
Baseline rollout videos.
```

---

### Day 3: Build Transition Dataset and Scalar World Model

Goals:

- create transition dataset;
- train simple scalar world model;
- verify progress prediction.

Tasks:

1. Extract tuples:

```text
o_t, s_t, a_t:t+H, o_t+1, s_t+1, progress_t+1
```

2. Define progress target:

```text
progress = -distance_to_goal
```

or:

```text
progress = reward
```

3. Train scalar world model:

```text
state_t + action_chunk → progress_t+1
```

4. Validate prediction.
5. Save prediction plot.

End-of-day deliverable:

```text
Working scalar world model.
Progress prediction loss curve.
Predicted vs true progress plot.
```

This scalar world model is the safety baseline in case JEPA is unstable.

---

### Day 4: Implement JEPA-Style Latent World Model

Goals:

- train latent encoder;
- train action-conditioned predictor;
- add progress head;
- prevent collapse.

Tasks:

1. Implement encoder:

```text
state encoder first
image encoder optional
```

2. Implement predictor:

```text
concat(z_t, action_chunk) → z_hat_t+1
```

3. Implement target:

```text
z_target_t+1 = stopgrad(encoder(o_t+1))
```

4. Implement losses:

```text
L_JEPA = MSE(z_hat_t+1, stopgrad(z_t+1))
L_progress = MSE(progress_hat, progress_true)
L_total = L_JEPA + α L_progress
```

5. Normalize latent vectors.
6. Monitor latent variance.
7. Save checkpoint.

End-of-day deliverable:

```text
JEPA world model checkpoint.
Latent prediction loss.
Progress prediction result.
Collapse check.
```

---

### Day 5: Candidate Generation and JEPA Reranking

Goals:

- generate candidate action chunks;
- score candidates using JEPA world model;
- evaluate reranked policy.

Tasks:

1. Implement candidate generator:

```text
a_i = a_base + Gaussian noise
```

2. Implement action clipping.
3. Implement JEPA scorer:

```text
z_hat_i = predictor(z_t, a_i)
score_i = progress_head(z_hat_i)
```

4. Select best candidate.
5. Run evaluation rollouts.
6. Compare:

```text
ACT baseline
ACT + random candidate
ACT + scalar WM rerank
ACT + JEPA WM rerank
```

End-of-day deliverable:

```text
Main result table.
First JEPA-rerank rollout video.
Latency measurement.
```

---

### Day 6: Ablation and Dual Preference Extension

Goals:

- run compact ablations;
- optionally add preference reranker;
- collect final plots.

Priority ablations:

1. K candidate count:

```text
K = 1, 4, 8
```

2. candidate noise:

```text
sigma = 0.05, 0.1, 0.2
```

3. scalar WM vs JEPA WM.
4. latency overhead.

Optional preference extension:

1. Generate pairwise preferences:

```text
A > B if final_progress(A) > final_progress(B)
```

2. Train preference model:

```text
z_t, action_chunk → score
```

3. Use pairwise ranking loss.
4. Evaluate preference rerank.
5. Evaluate hybrid:

```text
score = progress_hat + γ * pref_score
```

End-of-day deliverable:

```text
Ablation table.
Preference rerank if time permits.
Failure case examples.
```

---

### Day 7: Documentation, Report, and Polish

Goals:

- clean repo;
- write README;
- create diagrams;
- prepare final results;
- write CV description.

Tasks:

1. Clean code.
2. Fix random seeds.
3. Add installation instructions.
4. Add reproducibility commands.
5. Create method diagram.
6. Add result tables.
7. Add videos/GIF links.
8. Add limitations.
9. Add future work.
10. Write CV-ready description.

End-of-day deliverable:

```text
Final GitHub repo.
Final README.
Final project report.
CV description.
Demo video/GIF.
```

---

## 17. Compute Budget

Designed for minimum:

```text
~30 GPU-hours
```

Suggested allocation:

| Component | GPU-hours |
|---|---:|
| Environment/debug | 2 |
| Baseline ACT/BC | 8 |
| Scalar world model | 3 |
| JEPA world model | 6 |
| Reranking evaluation | 5 |
| Ablations | 4 |
| Buffer | 2 |

If more legal/available compute exists, use it for:

- extra seeds;
- better baseline;
- more rollout evaluations;
- more stable JEPA training;
- better videos;
- more ablations.

Do not use extra compute to expand scope before MVP is finished.

---

## 18. Experiment Table Template

Use this table in README:

| Method | Success Rate | Final Progress | Avg Return | Latency / Step | Notes |
|---|---:|---:|---:|---:|---|
| ACT / BC baseline | TBD | TBD | TBD | TBD | imitation only |
| ACT + random candidate | TBD | TBD | TBD | TBD | sanity check |
| ACT + scalar WM rerank | TBD | TBD | TBD | TBD | direct progress model |
| ACT + JEPA WM rerank | TBD | TBD | TBD | TBD | proposed |
| ACT + preference rerank | TBD | TBD | TBD | TBD | optional |
| ACT + JEPA + preference | TBD | TBD | TBD | TBD | optional hybrid |

---

## 19. Failure Case Analysis

Include at least 3 failure cases:

### Failure Case 1: Bad Candidate Set

Problem:

```text
All candidates are poor because they are just noisy versions of a poor base action.
```

Interpretation:

```text
Reranking cannot help if candidate generation has no good action.
```

Possible fix:

```text
Use stochastic policy, diffusion policy, or wider candidate sampling.
```

---

### Failure Case 2: World Model Misranking

Problem:

```text
JEPA model predicts high progress for a bad action.
```

Interpretation:

```text
Latent prediction is not aligned with task reward.
```

Possible fix:

```text
Add stronger progress head or preference-based score.
```

---

### Failure Case 3: Latency Too High

Problem:

```text
Scoring K candidates increases decision latency.
```

Interpretation:

```text
Reranking improves action quality but costs inference time.
```

Possible fix:

```text
Reduce K, rerank every N steps, or use smaller world model.
```

---

## 20. README Structure

Recommended final README:

```text
# DreamJEPA

## Overview
## Motivation
## Method
## Architecture
## Dataset
## Training
## Evaluation
## Results
## Ablations
## Demo Videos
## Failure Cases
## Limitations
## Future Work
## Installation
## Reproducibility
## Citation / References
```

---

## 21. Installation Commands Template

Example:

```bash
git clone https://github.com/<username>/DreamJEPA.git
cd DreamJEPA

conda create -n dreamjepa python=3.10 -y
conda activate dreamjepa

pip install -r requirements.txt
```

If using LeRobot:

```bash
pip install lerobot
```

If using PyTorch:

```bash
pip install torch torchvision torchaudio
```

Add exact commands after environment setup is confirmed.

---

## 22. Reproducibility Commands Template

Train baseline:

```bash
python src/train_policy.py --config configs/policy_act.yaml
```

Train scalar world model:

```bash
python src/train_scalar_world_model.py --config configs/world_model_scalar.yaml
```

Train JEPA world model:

```bash
python src/train_jepa_world_model.py --config configs/world_model_jepa.yaml
```

Evaluate baseline:

```bash
python src/eval_policy.py --checkpoint experiments/01_act_baseline/best.pt
```

Evaluate JEPA rerank:

```bash
python src/eval_rerank.py \
  --policy experiments/01_act_baseline/best.pt \
  --world-model experiments/03_jepa_wm/best.pt \
  --config configs/rerank.yaml
```

Generate videos:

```bash
python src/make_videos.py --method jepa_rerank
```

---

## 23. Minimal Code Skeleton

### 23.1 Candidate Generator

```python
import torch

class GaussianCandidateGenerator:
    def __init__(self, num_candidates=8, sigma=0.1, action_low=-1.0, action_high=1.0):
        self.num_candidates = num_candidates
        self.sigma = sigma
        self.action_low = action_low
        self.action_high = action_high

    def generate(self, base_action):
        candidates = []
        for _ in range(self.num_candidates):
            noise = torch.randn_like(base_action) * self.sigma
            candidate = base_action + noise
            candidate = torch.clamp(candidate, self.action_low, self.action_high)
            candidates.append(candidate)
        return torch.stack(candidates, dim=0)
```

### 23.2 JEPA World Model

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class StateEncoder(nn.Module):
    def __init__(self, state_dim, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
        )

    def forward(self, state):
        z = self.net(state)
        z = F.normalize(z, dim=-1)
        return z


class ActionConditionedPredictor(nn.Module):
    def __init__(self, latent_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z, action_chunk_flat):
        x = torch.cat([z, action_chunk_flat], dim=-1)
        z_hat = self.net(x)
        z_hat = F.normalize(z_hat, dim=-1)
        return z_hat


class ProgressHead(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, z):
        return self.net(z).squeeze(-1)


class JEPAWorldModel(nn.Module):
    def __init__(self, state_dim, action_chunk_dim, latent_dim=64):
        super().__init__()
        self.encoder = StateEncoder(state_dim, latent_dim)
        self.predictor = ActionConditionedPredictor(latent_dim, action_chunk_dim)
        self.progress_head = ProgressHead(latent_dim)

    def forward(self, state_t, action_chunk_flat, state_tp1=None):
        z_t = self.encoder(state_t)
        z_hat_tp1 = self.predictor(z_t, action_chunk_flat)
        progress_hat = self.progress_head(z_hat_tp1)

        output = {
            "z_t": z_t,
            "z_hat_tp1": z_hat_tp1,
            "progress_hat": progress_hat,
        }

        if state_tp1 is not None:
            with torch.no_grad():
                z_target_tp1 = self.encoder(state_tp1)
            output["z_target_tp1"] = z_target_tp1

        return output
```

### 23.3 JEPA Loss

```python
def jepa_loss(output, progress_true, alpha=1.0):
    z_hat = output["z_hat_tp1"]
    z_target = output["z_target_tp1"]
    progress_hat = output["progress_hat"]

    latent_loss = torch.mean((z_hat - z_target.detach()) ** 2)
    progress_loss = torch.mean((progress_hat - progress_true) ** 2)

    total_loss = latent_loss + alpha * progress_loss

    return total_loss, {
        "latent_loss": latent_loss.item(),
        "progress_loss": progress_loss.item(),
        "total_loss": total_loss.item(),
    }
```

### 23.4 JEPA Reranker

```python
class JEPAReranker:
    def __init__(self, world_model, candidate_generator, device="cuda"):
        self.world_model = world_model
        self.candidate_generator = candidate_generator
        self.device = device

    @torch.no_grad()
    def select_action(self, state, base_action):
        candidates = self.candidate_generator.generate(base_action)

        scores = []
        for candidate in candidates:
            action_flat = candidate.flatten().unsqueeze(0).to(self.device)
            state_batch = state.unsqueeze(0).to(self.device)

            output = self.world_model(state_batch, action_flat)
            score = output["progress_hat"].item()
            scores.append(score)

        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        return candidates[best_idx], scores
```

---

## 24. Risk Management

### Risk 1: Environment Setup Fails

Solution:

```text
Switch to simpler environment by end of Day 1.
```

### Risk 2: ACT Training Is Too Slow

Solution:

```text
Use simple BC MLP/CNN baseline.
```

### Risk 3: JEPA Collapses

Solution:

```text
Use state encoder.
Normalize latents.
Add progress head.
Use stop-gradient target.
Report scalar WM baseline.
```

### Risk 4: Reranking Does Not Improve

Solution:

```text
Analyze failure cases.
Report that candidate quality/world-model alignment is the bottleneck.
Show latency and prediction quality anyway.
```

### Risk 5: Language Conditioning Is Weak

Solution:

```text
Frame it as VLA-lite interface, not language generalization.
```

---

## 25. Final Project Claim

Safe claim:

> DreamJEPA is a lightweight embodied AI prototype that studies JEPA-style latent world modeling for action reranking in offline robot control.

Stronger but still safe claim:

> DreamJEPA shows how action-conditioned latent prediction can be used as a low-compute planning signal for VLA-lite robot policies trained from offline demonstrations.

Claims to avoid:

```text
We built a general-purpose VLA.
We implemented V-JEPA 2.
We solved world modeling for robotics.
We achieved general language-conditioned robot control.
```

---

## 26. CV Description

Short version:

> Built DreamJEPA, a lightweight JEPA-style latent world-model prototype for offline robot control. The system trains an imitation policy from demonstrations, predicts future latent representations conditioned on candidate action chunks, and reranks actions to improve task progress under limited compute.

Long version:

> Developed DreamJEPA, a compute-efficient embodied AI prototype combining ACT-style imitation learning, VLA-lite task conditioning, and a JEPA-inspired latent world model. The project studies whether action-conditioned future representation prediction can improve offline robot action selection by reranking candidate action chunks, with evaluation on success rate, task progress, and inference latency.

Dual-project version:

> Extended DreamJEPA with PrefDream, a preference-guided action reranking module that learns pairwise trajectory/action preferences from offline rollouts and compares preference-based scoring against JEPA-style world-model scoring.

---

## 27. Interview Talking Points

### 27.1 What is the project about?

It studies whether a small latent world model can improve action selection for an offline robot policy without training a large VLA model.

### 27.2 Why not train OpenVLA?

Because the goal is a 1-week, limited-compute prototype. Training or fine-tuning a large VLA would be too expensive and would shift the focus away from the research question.

### 27.3 Why JEPA-style?

Because predicting in latent space is cheaper and more semantically meaningful than pixel reconstruction. It is suitable for lightweight world modeling.

### 27.4 What is VLA-lite here?

The policy is conditioned on visual/state observations and task instructions, then outputs robot actions. It is not a general-purpose VLA, but it follows the same observation/instruction/action interface.

### 27.5 What is the main limitation?

The model may only work on a small single-task environment. Also, reranking depends on candidate quality and world-model accuracy.

---

## 28. Final Checklist

Before submission, ensure:

- [ ] Repo runs from README commands.
- [ ] Dataset loading works.
- [ ] Baseline policy trains.
- [ ] Baseline evaluation works.
- [ ] World model trains.
- [ ] JEPA loss is logged.
- [ ] Progress prediction is logged.
- [ ] Reranking works.
- [ ] Result table is filled.
- [ ] At least one video/GIF exists.
- [ ] Limitations are honest.
- [ ] CV description is ready.
- [ ] Project name and claim are not exaggerated.

---

## 29. Keywords

```text
JEPA
V-JEPA-inspired world model
LeCun-style world model
latent world model
action-conditioned prediction
VLA-lite
ACT
behavior cloning
offline robot learning
offline RL
preference-based RL
trajectory reranking
action reranking
embodied AI
robot control
resource-constrained AI
```
