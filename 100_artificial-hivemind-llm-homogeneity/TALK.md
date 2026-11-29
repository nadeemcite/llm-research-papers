---
title: "Artificial Hivemind: Talk & Q&A"
parent: "100 Artificial Hivemind"
nav_order: 2
---
# TALK — Artificial Hivemind: The Open-Ended Homogeneity of Language Models (and Beyond) (Artificial Hivemind)

## Talks, Slides and Press Coverage

1. **NeurIPS 2025 Datasets & Benchmarks (Oral):** The paper was accepted as an Oral presentation at NeurIPS 2025, one of 14 oral acceptances in the Datasets & Benchmarks track. The oral presentation took place at the NeurIPS 2025 conference. ([NeurIPS 2025 proceedings](https://arxiv.org/abs/2510.22954))

2. **GitHub repository — "artificial-hivemind" (Liwei Jiang):** The authors released code and the Infinity-Chat dataset collection at their GitHub repository. ([github.com/liweijiang/artificial-hivemind](https://github.com/liweijiang/artificial-hivemind))

No additional press coverage or blog posts were found as of November 2026.

## Q&A (answers from the paper)

These answers come from the paper itself, not from an interview. Direct quotes are marked with their section in the [arXiv paper](https://arxiv.org/abs/2510.22954).

**Q1: What exactly is the "Artificial Hivemind" effect?**
A1 (from the paper, Section 3): The Artificial Hivemind effect is characterized by two phenomena: (1) intra-model repetition, where a single model consistently generates similar responses to the same open-ended prompt, and (2) inter-model homogeneity, where different models from different families and sizes produce strikingly similar outputs — sometimes sharing verbatim phrase overlaps.

**Q2: How similar are responses from different models?**
A2 (from the paper, Section 3): "The average pairwise similarity between responses from different models ranges from 71% to 82%." For example, DeepSeek-V3 and qwen-max-2025-01-25 share a similarity of 0.82, while DeepSeek-V3 and gpt-4o-2024-11-20 reach 0.81.

**Q3: Did decoding strategies like min-p help?**
A3 (from the paper, Section 3): Min-p decoding (top-p = 1.0, min-p = 0.1, temperature = 2.0) reduces extreme repetition but "81% of response pairs still exceed 0.7 similarity and 61.2% exceed 0.8, revealing mode collapse even under diversity-oriented decoding."

**Q4: What is Infinity-Chat and where does it come from?**
A4 (from the paper, Section 2): Infinity-Chat is a dataset of 26,070 open-ended user queries mined from WildChat (Zhao et al., 2024). From 37,426 high-quality single-turn GPT-4 queries, GPT-4o classifies each by whether it allows single or multiple valid responses. The dataset includes a taxonomy of 6 top-level categories and 17 subcategories.

**Q5: Are models calibrated to human preferences on open-ended responses?**
A5 (from the paper, Section 4.3): "Correlations between human ratings and those of LMs, reward models, and LM judges drop significantly on similar-quality subsets." The paper finds that models assume a single consensus notion of quality and fail to capture pluralistic human preferences, especially where annotators disagree.

**Q6: What are the AI safety implications?**
A6 (from the paper, Section 1): "This shortfall has sparked growing concerns about the long-term homogenization of human thought, as users are repeatedly exposed to similar outputs." The paper frames the Artificial Hivemind as an AI safety risk and provides Infinity-Chat as a resource for "mitigating long-term AI safety risks posed by the Artificial Hivemind."

## Common Misconceptions

1. **"The Artificial Hivemind effect is just about one model repeating itself."** — While intra-model repetition is one component, the more surprising finding is inter-model homogeneity: *different* models from *different* companies independently converge on the same responses, including verbatim overlaps. This is the novel insight of the paper.

2. **"Higher temperature solves the problem."** — The paper explicitly tests this. Even at temperature = 2.0 with min-p decoding (the most aggressive diversity-oriented setting tested), 81% of response pairs still exceed 0.7 similarity. Inference-time interventions alone are insufficient.

3. **"The models are just memorizing common phrases."** — While memorization may contribute, the paper notes that "possible explanations include shared data pipelines across regions or contamination from synthetic data" but states "the exact causes remain unclear due to proprietary training details." The convergence also happens at the semantic level (e.g., all models converge on "time is a river"), not just surface-level phrases.

## Real Citations

1. Liwei Jiang, Yuanjun Chai, Margaret Li, Mickel Liu, Raymond Fok, Nouha Dziri, Yulia Tsvetkov, Maarten Sap, Alon Albalak, Yejin Choi (2025). "Artificial Hivemind: The Open-Ended Homogeneity of Language Models (and Beyond)." *NeurIPS 2025 Datasets & Benchmarks (Oral).* [arXiv:2510.22954](https://arxiv.org/abs/2510.22954) — the original paper.

2. Jasper Zhang et al. (2024). "Entropy is All You Need: Mode Collapse in Large Language Models and Random Number Generators." [arXiv:2411.17631](https://arxiv.org/abs/2411.17631) — prior work on mode collapse in LLMs, particularly in random number generation.

3. Robert West and Christopher Potts (2025). "The Narrowing of Diversity in Generative AI: Evidence from Model Output Similarity." [arXiv:2503.00082](https://arxiv.org/abs/2503.00082) — related work on decreasing diversity in generative AI outputs.

**Citation count:** about 265 citations on [OpenAlex](https://openalex.org/works/doi:10.48550/arXiv.2510.22954) (checked November 2026).
