---
title: "SimPO: Code architecture"
parent: "049 SimPO"
nav_order: 1
---
# Code Architecture — SimPO Notebook

## Overview

The notebook implements the SimPO loss (Eq. 6) from scratch in PyTorch on a 2-layer character-level GRU language model (~180K parameters). It trains on 400 synthetic preference pairs and compares against a DPO baseline on the same data. The result is measured by test preference accuracy, reward margin, Spearman correlation between log-probability and response length, and a gamma ablation study. SimPO achieves near-100% test accuracy with lower length-log-probability correlation than the no-length-normalization variant.

## Section-by-Section Breakdown

### 1. Imports & Configuration

Sets random seeds and defines the key constants (copy the values from the code cell, never from memory):
- `EPOCHS = 50` — training epochs (paper uses 1 epoch at full scale)
- `BATCH_SIZE = 32` — mini-batch size
- `LR = 5e-4` — AdamW learning rate
- `BETA = 2.0` — reward scaling factor (paper: 2.0–2.5)
- `GAMMA = 0.8` — target reward margin (paper: 0.5–1.5)
- `DPO_BETA = 0.1` — DPO's beta (paper: 0.1)
- `N_TRAIN_PAIRS = 400`, `N_TEST_PAIRS = 100`, `SEQ_LEN = 32`, `VOCAB_SIZE = 50`

### 2. Synthetic Preference Data

**Function: `generate_preference_data`** — generates (chosen_input, rejected_input, prompts) as LongTensors of shape (n_pairs, prompt_len + seq_len). Chosen completions are alternating two-character patterns; rejected completions are random noise. The prompt is 8 random tokens prepended to each completion.

### 3. Character-Level GRU Language Model

**Class: `TinyLM`** (about 180,000 parameters)
- `nn.Embedding(50, 64)` — token embedding
- `nn.GRU(64, 128, num_layers=2, dropout=0.1)` — 2-layer GRU
- `nn.Linear(128, 50)` — output projection to vocabulary

**Function: `compute_avg_logps`** — takes (batch, seq_len) tokens, runs the model, extracts logits for the completion portion (positions prompt_len-1 to seq_len-2), applies log_softmax, gathers the log-probabilities of the actual completion tokens, and returns their mean (batch,). This is SimPO's length-normalized reward (Eq. 3).

**Function: `compute_sum_logps`** — same but returns the sum of log-probabilities. Used for DPO's reward (which uses summed, not averaged, log-probs).

**Data flow:**
```
Input: (batch, 40)  [8 prompt + 32 completion tokens]
  -> Embedding -> (batch, 40, 64)
  -> GRU(2 layers) -> (batch, 40, 128)
  -> Linear -> (batch, 40, 50) logits
  -> slice completion logits -> (batch, 32, 50)
  -> log_softmax + gather -> (batch, 32) token log-probs
  -> mean (SimPO) or sum (DPO) -> (batch,)
```

### 4. SimPO and DPO Loss Functions

**`simpo_loss(policy_chosen_avg_logps, policy_rejected_avg_logps, beta, gamma)`**
- Reward: r = beta * avg_logps (length-normalized, no reference model)
- Loss: -log sigma(r_chosen - r_rejected - gamma) (Eq. 6)
- Returns: (loss, reward_margin, accuracy)

**`dpo_loss_fn(policy_chosen_logps, policy_rejected_logps, ref_chosen_logps, ref_rejected_logps, beta)`**
- Reward: r = beta * (policy_logps - ref_logps) (summed log-probs, with reference)
- Loss: -log sigma(r_chosen - r_rejected) (Eq. 2)
- Returns: (loss, reward_margin, accuracy)

### 5. Training Loop

- SimPO model: trained with `simpo_loss` using BETA=2.0, GAMMA=0.8
- DPO model: trained with `dpo_loss_fn` using DPO_BETA=0.1, frozen reference model
- Both start from identical random initialization
- Optimizer: AdamW, lr=5e-4, 50 epochs, batch_size=32
- Logged every 10 epochs: loss, reward margin, test accuracy

### 6. Training Curves

Three subplots: (1) Training loss for SimPO vs DPO with random baseline at log(2); (2) Reward margin over epochs; (3) Test preference accuracy over epochs. Both methods converge to high accuracy.

### 7. Final Evaluation

Prints final loss, reward margin, reward accuracy, and likelihood ranking accuracy for both SimPO and DPO. The key insight: SimPO's reward accuracy equals its likelihood ranking accuracy (same metric by construction), while DPO's may diverge.

### 8-9. Length Bias Analysis and Visualization

Trains a SimPO variant without length normalization (using summed log-probs). Computes Spearman correlation between average log-probability and response length on 100 varied-length sequences (lengths 16-63). Three scatter plots show the correlation for SimPO (with LN), SimPO (without LN), and DPO. SimPO with LN should have the lowest correlation, matching the paper's Figure 2.

### 10. Gamma Ablation

Trains SimPO with gamma values [0.0, 0.5, 0.8, 1.5, 2.4] for 30 epochs each. Reports reward accuracy and reward margin for each. Higher gamma produces larger margins and higher accuracy, consistent with the paper's Figure 3a.

## Key Functions

| Function / Class | Purpose |
|---|---|
| `generate_preference_data` | Creates synthetic preference pairs (patterned chosen vs random rejected) |
| `TinyLM` | 2-layer GRU character-level language model (~180K params) |
| `compute_avg_logps` | Computes average log-probability of completion (SimPO's length-normalized reward) |
| `compute_sum_logps` | Computes summed log-probability of completion (for DPO) |
| `simpo_loss` | SimPO objective (Eq. 6): length-normalized reward with target margin |
| `dpo_loss_fn` | DPO objective (Eq. 2) for comparison: log-ratio reward with reference model |

## Deliberate Simplifications vs Full Paper

| Aspect | Paper | Notebook |
|---|---|---|
| Model | Llama-3-8B, Mistral-7B, Gemma-2-9B | 2-layer GRU (~180K params) |
| Dataset | UltraFeedback (human preference annotations) | 400 synthetic pairs (pattern vs noise) |
| Training | 1 epoch with learning-rate schedule, 8xH100 GPUs | 50 epochs, single CPU/GPU, AdamW lr 5e-4 |
| Beta | Tuned per setup (2.0-2.5) | Fixed at 2.0 |
| Gamma | Tuned per setup (0.5-1.5) | Fixed at 0.8 |
| Evaluation | AlpacaEval 2, Arena-Hard, MT-Bench (GPT-4 judge) | Test accuracy on synthetic pairs, Spearman correlation |
