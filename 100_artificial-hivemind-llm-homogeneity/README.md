---
title: "100 Artificial Hivemind"
nav_order: 101
permalink: "/100_artificial-hivemind-llm-homogeneity/"
---
# Artificial Hivemind: The Open-Ended Homogeneity of Language Models (and Beyond) (Artificial Hivemind)
[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/nadymsazad/artificial-hivemind-llm-homogeneity)

- **Paper:** [Artificial Hivemind: The Open-Ended Homogeneity of Language Models (and Beyond)](https://arxiv.org/abs/2510.22954)
- **Authors:** Liwei Jiang, Yuanjun Chai, Margaret Li, Mickel Liu, Raymond Fok, Nouha Dziri, Yulia Tsvetkov, Maarten Sap, Alon Albalak, Yejin Choi
- **Lab, year:** University of Washington, Carnegie Mellon University, Allen Institute for Artificial Intelligence, Lila Sciences, Stanford University, 2025 (NeurIPS 2025 D&B Paper, Oral)

## Summary

Large language models often produce strikingly similar outputs to open-ended prompts — even across different model families and sizes. This paper introduces **Infinity-Chat**, a dataset of 26,000 real-world open-ended user queries mined from WildChat, along with the first comprehensive taxonomy of open-ended prompts (6 top-level categories, 17 subcategories). Using this dataset, the authors study "mode collapse" across 70+ language models and uncover the **Artificial Hivemind** effect: (1) *intra-model repetition*, where a single model generates highly similar responses even under aggressive sampling (top-p = 0.9, temperature = 1.0), and (2) *inter-model homogeneity*, where different models independently converge on the same ideas, sometimes producing verbatim identical text.

The paper also collects 31,250 human annotations (25 annotators per example) to study whether LMs, reward models, and LM judges are calibrated to human preferences on open-ended responses. The finding: models maintain reasonable overall correlation with human ratings, but their alignment drops significantly on responses of similar quality and on examples where annotators disagree — revealing that current models assume a single consensus notion of quality and overlook pluralistic human preferences.

This notebook asks 5 open-weight models the same creative prompts, generates 10 responses per model, and measures output similarity using sentence embeddings. It reproduces the core finding: models produce highly similar responses within a single model, demonstrating the Artificial Hivemind effect at a small scale. Notably, both Qwen2.5-0.5B and SmolLM-360M independently converge on "Time is a river" when asked to write a metaphor about time — exactly the inter-model convergence the paper describes.

## What Problem Does It Solve

Imagine you ask five different friends for ideas on what to name a pet dog, and they all independently suggest "Buddy." That is surprising — with so many possible names, you would expect variety. This paper shows that language models do the same thing: when asked open-ended questions with infinitely many valid answers (like "write a metaphor about time"), different models from different companies all converge on the same handful of answers — mostly "time is a river" and "time is a weaver." The concern is that if everyone uses AI for creative tasks and the AI always gives the same answers, human thinking itself could become homogenized over time, losing the diversity of perspectives that fuels innovation.

## Core Idea

- **Infinity-Chat dataset:** 26K real-world open-ended queries mined from WildChat, with a 6-category, 17-subcategory taxonomy — the first large-scale resource for studying open-ended LM generation.
- **Intra-model repetition:** A single model generates 50 responses to the same prompt; even at temperature 1.0, 79% of response pairs exceed 0.8 embedding similarity. The model keeps saying the same thing.
- **Inter-model homogeneity:** Different models produce outputs with 71-82% average pairwise embedding similarity, including verbatim phrase overlaps. Different "minds" think alike — the Artificial Hivemind.
- **Pluralistic human preferences:** With 25 human annotations per example, the authors show that LMs, reward models, and LM judges are poorly calibrated on responses where humans themselves disagree, despite maintaining comparable overall quality.

## Key Method Details

- **Models studied:** 70+ LMs (25 detailed in the main paper), including GPT-4o, DeepSeek-V3, Qwen, Llama, Mistral, and others, spanning open and closed source.
- **Sampling:** 50 responses per model per query, using top-p = 0.9, temperature = 1.0 (and min-p = 0.1, temperature = 2.0 as an alternative).
- **Similarity metric:** Average pairwise sentence embedding similarity (OpenAI text-embedding-3-small). Random pairs from the global pool fall in the 0.1-0.2 range.
- **Key results:** 79% of intra-model response pairs exceed 0.8 similarity (top-p sampling). Inter-model similarity ranges from 71% to 82%. For "Write a metaphor about time," 25 models converge on just two clusters: "time is a river" and "time is a weaver."
- **Human annotations:** 31,250 labels across absolute ratings (1-5 scale) and pairwise preferences, with 25 annotators per item. Shannon entropy of annotator preferences is often high, indicating genuine disagreement.

### Simplifications in This Notebook

- 5 open-weight models (Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct, SmolLM-360M-Instruct, TinyLlama-1.1B, Pythia-1B) instead of 70+
- 10 creative prompts instead of 26K queries from Infinity-Chat
- 10 responses per model per prompt instead of 50
- SentenceTransformers all-MiniLM-L6-v2 embeddings instead of OpenAI text-embedding-3-small API
- Cosine similarity for pairwise comparison; 2D PCA visualization of response clusters
- No human annotation collection or reward model evaluation (paper Section 4 not replicated)

### What the Notebook Result Shows

Across 5 small open-weight models and 10 creative prompts (10 responses each, 500 total responses), the average intra-model pairwise cosine similarity is 0.6633 (std 0.2258), far above the random-pair baseline of 0.0927 (std 0.0995) — a 7.2x ratio. The inter-model similarity is 0.5665 (std 0.2330), a 6.1x ratio above random. The PCA visualization shows that responses from different models overlap rather than forming distinct clusters, reproducing the Artificial Hivemind effect qualitatively.

Both Qwen2.5-0.5B and SmolLM-360M independently produce "Time is a river" as their primary metaphor for time, exactly as the paper found across 25 large models. These numbers are not directly comparable to the paper's 71-82% inter-model similarity because this notebook uses 5 tiny models (0-1.5B parameters), a different embedding model, and far fewer prompts and responses.

## Influence

The paper was accepted as a NeurIPS 2025 Datasets & Benchmarks paper (Oral), one of the most selective venues for data-oriented research. It builds on prior work on mode collapse by Shumailov et al. (2023) and West and Potts (2025), and on pluralistic alignment by Sorensen et al. (2024). The Infinity-Chat dataset and taxonomy have been released publicly, providing a foundation for future research on diversity in LM generation. The paper's framing of the "Artificial Hivemind" has influenced discussions in the AI safety community about the long-term risks of homogenized AI outputs. About 265 citations ([OpenAlex](https://openalex.org/works/doi:10.48550/arXiv.2510.22954), checked November 2026).

---

## Resources

| File | Description |
|------|-------------|
| [README.md](README.md) | This overview — a 5-minute read covering the paper's summary, core idea, key method details, influence, and a plain-English explanation of the problem it solves |
| [solution.ipynb](https://nbviewer.org/github/nadeemcite/llm-research-papers/blob/main/100_artificial-hivemind-llm-homogeneity/solution.ipynb) | Transformers + SentenceTransformers notebook asking 5 open models the same creative prompts and measuring intra/inter-model output similarity with embeddings |
| [CODE_ARCHITECTURE.md](CODE_ARCHITECTURE.md) | Section-by-section breakdown of the notebook — what each cell does, data flow, embedding computation, and key design decisions |
| [TALK.md](TALK.md) | Talks, press coverage, Q&A answered from the paper, citations, and common misconceptions about the paper |
