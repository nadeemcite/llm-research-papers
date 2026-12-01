---
title: "SimPO: Talk & Q&A"
parent: "049 SimPO"
nav_order: 2
---
# TALK — SimPO: Simple Preference Optimization with a Reference-Free Reward (SimPO)

## Talks, Slides and Press Coverage

1. **Yu Meng — "SimPO: Simple Preference Optimization with a Reference-Free Reward" at NeurIPS 2024 (December 2024):** The paper was accepted as a spotlight at NeurIPS 2024. The authors presented the method, showing that length-normalized rewards aligned with generation metrics outperform DPO's reference-based rewards. ([NeurIPS 2024](https://nips.cc/virtual/2024)) 

2. **Hugging Face Daily Papers — "SimPO: Simple Preference Optimization with a Reference-Free Reward" (May 2024):** The paper was featured on Hugging Face's daily papers page, generating significant community discussion about reference-free alignment methods. ([HF Paper Page](https://huggingface.co/papers/2405.14734))

3. **Princeton NLP Group Blog / Project Page — "SimPO" (2024):** The authors released code, models, and a project page with trained checkpoints including Gemma-2-9B-it-SimPO, which topped the Chatbot Arena leaderboard for sub-10B models. ([GitHub](https://github.com/princeton-nlp/SimPO))

## Q&A (answers from the paper)

These answers come from the paper itself, not from an interview. Direct quotes are marked with their section in the [arXiv paper](https://arxiv.org/abs/2405.14734).

**Q1: Why does SimPO use average log-probability instead of summed log-probability as the reward?**
A1 (from the paper, Section 2.2): Using the summed token log probability as the reward suffers from length bias -- longer sequences tend to have lower log probabilities. When the winning response is longer than the losing response, optimizing the summed log probability forces the model to artificially inflate probabilities for longer sequences, increasing the risk of degeneration. The average log-probability (dividing by \|y\|) addresses this by normalizing for length.

**Q2: What is the target reward margin gamma and why is it needed?**
A2 (from the paper, Section 2.3): SimPO introduces a target reward margin gamma to the Bradley-Terry objective, requiring the reward of the winning response to exceed the reward of the losing response by at least gamma. "The margin between two classes is known to influence the generalization capabilities of classifiers." In practice, generation quality initially improves with increasing target margin but degrades when the margin becomes too large.

**Q3: How does SimPO prevent catastrophic forgetting without KL regularization?**
A3 (from the paper, Section 2.3): "Although SimPO does not impose KL regularization, we find that a combination of practical factors ensures effective learning from preference data while maintaining generalization." These factors are: (1) a small learning rate, (2) a preference dataset that covers diverse domains and tasks, and (3) the intrinsic robustness of LLMs to learn from new data without forgetting prior knowledge.

**Q4: How much more efficient is SimPO compared to DPO?**
A4 (from the paper, Section 4.4, Figure 5c): "Compared to a vanilla DPO implementation, SimPO cuts run time by roughly 20% and reduces GPU memory usage by about 10%, thanks to eliminating forward passes with the reference model."

**Q5: What is the key discrepancy that SimPO fixes compared to DPO?**
A5 (from the paper, Section 2.2): DPO's reward formulation creates a mismatch between the reward optimized in training and the log-likelihood optimized during inference. "We observed that only ~50% of the triples from the training set satisfy this condition when trained with DPO" -- meaning DPO's reward ranking does not guarantee the likelihood ranking that guides generation.

## Common Misconceptions

1. **"SimPO is just DPO without the reference model."** — This is incomplete. SimPO makes two changes: (1) it replaces the log-ratio reward with a length-normalized average log-probability, and (2) it adds a target reward margin gamma. Simply removing the reference model from DPO (using summed log-probs without normalization) leads to length exploitation and degeneration, as shown in the ablation (Table 5, "w/o LN" row).

2. **"SimPO always produces shorter responses."** — Not necessarily. The paper explicitly notes that SimPO does not significantly increase response length compared to SFT or DPO models (Table 1). The length normalization prevents length exploitation but does not force brevity.

3. **"SimPO eliminates the need for SFT."** — No. SimPO still requires an SFT model as the starting point for preference optimization. It eliminates the reference model (a frozen copy of the SFT model used during DPO training), not the SFT stage itself.

## Real Citations

1. Yu Meng, Mengzhou Xia, Danqi Chen (2024). "SimPO: Simple Preference Optimization with a Reference-Free Reward." *NeurIPS 2024.* [arXiv:2405.14734](https://arxiv.org/abs/2405.14734) — the original paper.

2. Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn (2023). "Direct Preference Optimization: Your Language Model is Secretly a Reward Model." *NeurIPS 2023.* [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) — DPO, the method SimPO improves upon.

3. Jiwoo Hong, Noah Lee, James Thorne (2024). "ORPO: Monolithic Preference Optimization without Reference Model." [arXiv:2403.07691](https://arxiv.org/abs/2403.07691) — another reference-free method that SimPO compares against and outperforms.

**Citation count:** about 300 citations on [OpenAlex](https://openalex.org/W4404942998) (checked December 2026).
