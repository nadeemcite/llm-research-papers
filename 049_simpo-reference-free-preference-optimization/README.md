---
title: "049 SimPO"
nav_order: 50
permalink: "/049_simpo-reference-free-preference-optimization/"
---
# SimPO: Simple Preference Optimization with a Reference-Free Reward (SimPO)
[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/nadymsazad/simpo-reference-free-preference-optimization)

- **Paper:** [SimPO: Simple Preference Optimization with a Reference-Free Reward](https://arxiv.org/abs/2405.14734)
- **Authors:** Yu Meng, Mengzhou Xia, Danqi Chen
- **Lab, year:** University of Virginia; Princeton Language and Intelligence (PLI), Princeton University, 2024 (NeurIPS 2024)

## Summary

In May 2024, researchers at the University of Virginia and Princeton introduced **SimPO (Simple Preference Optimization)**, a reference-free offline preference optimization algorithm that simplifies and improves upon DPO. Direct Preference Optimization (DPO) had already eliminated the need for a separate reward model and RL loop, but it still requires a frozen reference model during training -- doubling memory and compute. SimPO goes further: it removes the reference model entirely.

The key insight is that DPO's implicit reward -- the log-ratio between the policy model and the reference model -- is misaligned with how language models are actually used at inference time. At inference, we rank responses by their average log-probability under the policy model (as in beam search), not by a log-ratio against a reference. SimPO closes this gap by using the average log-probability of a response as the reward directly. This length-normalized reward (dividing the summed log-probability by the response length) eliminates length bias and matches the generation metric. Additionally, SimPO introduces a target reward margin (gamma) into the Bradley-Terry objective, requiring the winning response to exceed the losing response by at least gamma -- not just by any positive amount.

SimPO consistently outperforms DPO and its variants across four training setups (Mistral-Base/Instruct, Llama-3-Base/Instruct) on AlpacaEval 2, Arena-Hard, and MT-Bench. Specifically, SimPO outperforms DPO by up to 6.4 points on AlpacaEval 2 and up to 7.5 points on Arena-Hard. The top model, Gemma-2-9B-it-SimPO, achieves 72.4% length-controlled win rate on AlpacaEval 2 and 59.1% on Arena-Hard, ranking 1st on Chatbot Arena among models under 10B parameters.

This notebook implements the SimPO loss from scratch in PyTorch on a tiny character-level GRU language model, trains it on synthetic preference pairs alongside a DPO baseline, and demonstrates that length normalization reduces the correlation between log-probability and response length -- the paper's core finding.

## What Problem Does It Solve

Imagine you are a teacher grading student essays. DPO is like keeping a copy of each student's first draft and comparing their revised version against it -- you need both the old and new versions to score the improvement. This means storing an extra copy of every student's work and doing twice the comparisons. It works, but it is wasteful.

SimPO is like grading essays on an absolute scale: you just look at how good each essay is on its own, without needing the first draft for comparison. The "score" is simply how confident the student is in their own essay (the average log-probability of each word). Longer essays do not automatically score higher because you divide by length -- a concise essay can beat a rambling one. And you add a minimum passing margin: the good essay must be clearly better, not just barely ahead.

## Core Idea

- **Length-normalized reward:** SimPO replaces DPO's log-ratio reward r(x,y) = beta * log(pi/pi_ref) with the average log-probability r(x,y) = beta/\|y\| * sum log pi(y_i). This is the same metric used for ranking in beam search and multiple-choice tasks, eliminating the train-inference mismatch.
- **Reference-free:** By dropping the reference model, SimPO halves the forward passes per training batch (2 instead of 4) and saves about 10% GPU memory and 20% runtime compared to DPO (Figure 5c).
- **Target reward margin (gamma):** SimPO modifies the Bradley-Terry objective to require the reward difference to exceed gamma, not merely be positive. This improves reward accuracy on held-out data and encourages a cleaner separation between winning and losing responses.

## Key Method Details

- **SimPO loss (Eq. 6):** L_SimPO = -E[log sigma(beta/\|y_w\| * log pi(y_w\|x) - beta/\|y_l\| * log pi(y_l\|x) - gamma)], where y_w is the winning response, y_l is the losing response, beta controls reward scaling, and gamma is the target margin
- **Hyperparameters:** beta between 2.0 and 2.5, gamma between 0.5 and 1.5 for good performance across all setups (Section 3)
- **No KL regularization:** SimPO does not impose explicit KL regularization against a reference model. Low KL divergence is maintained empirically through a small learning rate, diverse preference data, and LLM robustness (Section 2.3)
- **Results:** SimPO outperforms DPO by up to +6.4 LC win rate on AlpacaEval 2 and +7.5 win rate on Arena-Hard across four setups. Gemma-2-9B-it-SimPO achieves 72.4% LC on AlpacaEval 2 and 59.1% on Arena-Hard (Table 1, Table 4)
- **Efficiency:** ~20% faster training and ~10% less GPU memory vs DPO on 8xH100 (Figure 5c)

### Simplifications in This Notebook

- **Tiny model:** A 2-layer character-level GRU (~180K parameters) instead of Llama-3-8B, Mistral-7B, or Gemma-2-9B
- **Dataset:** 400 synthetic preference pairs (patterned vs random completions) instead of UltraFeedback human annotations
- **50 epochs** with AdamW (lr 5e-4) instead of single-epoch full-scale training with a learning-rate schedule
- **BETA = 2.0, GAMMA = 0.8** (within the paper's recommended ranges), instead of per-setup tuned values
- **DPO baseline:** Uses DPO_BETA = 0.1 as in the paper, with a frozen reference model copy

### What the Notebook Result Shows

On 100 synthetic test preference pairs (Kaggle GPU run), SimPO achieves 98% reward accuracy (BETA=2.0, GAMMA=0.8) and DPO also achieves 98% (DPO_BETA=0.1). SimPO's reward accuracy equals its likelihood ranking accuracy (98% = 98%) by construction. DPO shows a slight mismatch: 98% reward accuracy but 97% likelihood accuracy -- the train-inference discrepancy that SimPO's design eliminates.

The Spearman correlation between average log-probability and response length on varied-length sequences (16-63 tokens) is about 0.31 for SimPO (with LN), 0.30 for SimPO without LN, and 0.31 for DPO. In this toy setting with fixed-length training data, the length bias difference is not pronounced -- the paper's Figure 2 finding (rho=0.34 for SimPO vs 0.82 for SimPO w/o LN vs 0.59 for DPO) is observed at scale with real preference data where length variation is greater.

The gamma ablation (0.0, 0.5, 0.8, 1.5, 2.4) shows reward accuracy in the 98-100% range with reward margins of about 12.4-14.7, consistent with the paper's Figure 3a. These are toy results with synthetic data and a tiny model, not comparable to the paper's 7B-9B scale AlpacaEval 2 and Arena-Hard benchmarks.

## Influence

SimPO was accepted to NeurIPS 2024 and quickly adopted by the open-source alignment community. It is integrated into Hugging Face's TRL library as a standard preference optimization method. The key idea -- aligning the training reward with the generation metric via length normalization -- influenced subsequent reference-free alignment research. SimPO's Gemma-2-9B-it model topped the Chatbot Arena leaderboard for sub-10B models at release. About 300 citations on [OpenAlex](https://openalex.org/W4404942998) (checked December 2026).

---

## Resources

| File | Description |
|------|-------------|
| [README.md](README.md) | This overview -- a 5-minute read covering the paper's summary, core idea, key method details, influence, and a plain-English explanation of the problem it solves |
| [solution.ipynb](https://nbviewer.org/github/nadeemcite/llm-research-papers/blob/main/049_simpo-reference-free-preference-optimization/solution.ipynb) | From-scratch PyTorch SimPO loss on a tiny GRU LM with synthetic preference pairs, DPO baseline comparison, length-bias analysis, and gamma ablation |
| [CODE_ARCHITECTURE.md](CODE_ARCHITECTURE.md) | Section-by-section breakdown of the notebook -- what each cell does, data flow, tensor shapes, and key design decisions |
| [TALK.md](TALK.md) | Talks, press coverage, Q&A answered from the paper, citations, and common misconceptions about the paper |
