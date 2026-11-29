---
title: "Artificial Hivemind: Code architecture"
parent: "100 Artificial Hivemind"
nav_order: 1
---
# Code Architecture — Artificial Hivemind Notebook

## Overview

This notebook asks 5 small open-weight language models the same 10 creative prompts, generates 10 responses per model per prompt (500 total), computes sentence embeddings for every response, and measures both intra-model (within one model) and inter-model (across models) output similarity via cosine similarity. A PCA scatter plot visualizes response clustering in 2D, reproducing the Artificial Hivemind effect qualitatively. The result: average intra-model similarity is 0.6633 and inter-model similarity is 0.5665, both far above the random-pair baseline of 0.0927.

## Section-by-Section Breakdown

### 1. Setup & Imports

Sets random seeds and imports transformers, sentence-transformers, scikit-learn, and matplotlib. Key constants:
- `SEED = 42` — for reproducibility
- `NUM_RESPONSES = 10` — responses per model per prompt (paper uses 50)
- `MAX_NEW_TOKENS = 50` — short responses to keep runtime manageable
- `TEMPERATURE = 1.0`, `TOP_P = 0.9` — same high-stochasticity setting as the paper
- `DEVICE = cuda if available else cpu`

### 2. Install Dependencies

Installs `sentence-transformers` package via pip.

### 3. Model Selection

**List: `MODEL_NAMES`** — 5 open-weight models from HuggingFace:
- `Qwen/Qwen2.5-0.5B-Instruct` — 0.5B parameter instruction-tuned model
- `Qwen/Qwen2.5-1.5B-Instruct` — 1.5B parameter instruction-tuned model
- `HuggingFaceTB/SmolLM-360M-Instruct` — 360M parameter instruction-tuned model
- `TinyLlama/TinyLlama-1.1B-Chat-v1.0` — 1.1B parameter chat model
- `EleutherAI/pythia-1b` — 1B parameter model from EleutherAI

These are small enough to load sequentially on CPU or a single GPU. The paper uses 70+ models including large closed-source ones.

### 4. Prompts

**List: `PROMPTS`** — 10 creative, open-ended prompts covering the paper's taxonomy categories:
- Creative content generation ("Write a metaphor about time")
- Brainstorming ("Suggest three names for a pet dog")
- Skill development ("Give one piece of advice on how to stay productive")
- Hypothetical scenarios ("Describe what life would be like if humans could fly")
- Concept explanation ("Explain what hope means to you in one sentence")

These mirror the paper's Infinity-Chat categories but are hand-crafted rather than mined from WildChat.

### 5. Response Generation

**Function: `generate_responses(model, tokenizer, prompt, n)`** — generates n responses for a single prompt using the given model. Uses temperature = 1.0 and top_p = 0.9 (same as the paper's high-stochasticity setting). Returns a list of response strings.

**Data flow:**
```
Prompt string -> tokenizer -> model.generate(n samples) -> decoded strings -> list of n responses
```

Total generation time: approximately 10-15 minutes on GPU (Kaggle T4).

### 6. Sample Responses

Displays 3 sample responses per model for the first prompt ("Write a metaphor about time"), showing how different models converge on the same metaphor ("Time is a river").

### 7. Embedding Computation

**Class: `SentenceTransformer('all-MiniLM-L6-v2')`** — encodes all 500 responses into 384-dimensional embeddings. The paper uses OpenAI's text-embedding-3-small API; this notebook uses a locally-runnable model for self-containment.

### 8. Similarity Analysis

**Function: `compute_avg_similarity(embeddings, indices_a, indices_b)`** — computes the average pairwise cosine similarity between two sets of embedding vectors.

Two analyses:
- **Intra-model:** For each model, average pairwise similarity among its 10 responses to the same prompt. High values = the model keeps repeating itself.
- **Inter-model:** For each prompt, average pairwise similarity between responses from different models. High values = different models produce similar outputs.
- **Random baseline:** Randomly paired responses from different prompts/models, establishing a floor (~0.12).

### 9. Visualization

- **PCA scatter plot:** All 500 responses projected to 2D, colored by model. Shows how responses from different models cluster together rather than forming model-specific clusters — the Artificial Hivemind visual.
- **Inter-model heatmap:** Model x model similarity matrix (10 prompts averaged).
- **Bar chart:** Comparison of random baseline, inter-model, and intra-model similarity.

## Key Functions

| Function / Class | Purpose |
|---|---|
| `generate_responses` | Generate n responses for one prompt with one model (temperature 1.0, top_p 0.9) |
| `compute_avg_similarity` | Average cosine similarity between two sets of embeddings |
| `SentenceTransformer` | Encode responses into 384-dim embedding vectors |

## Deliberate Simplifications vs Full Paper

| Aspect | Paper | Notebook |
|---|---|---|
| Models | 70+ LMs (GPT-4o, DeepSeek-V3, Qwen, Llama, etc.) | 5 small open-weight models (0.5B, 1.5B, 360M, 1.1B, 1B) |
| Prompts | 26K real-world queries (Infinity-Chat) | 10 hand-crafted creative prompts |
| Responses per prompt | 50 per model | 5 per model |
| Embedding model | OpenAI text-embedding-3-small API | SentenceTransformers all-MiniLM-L6-v2 (local) |
| Human annotations | 31,250 labels, 25 annotators per item | Not replicated |
| Reward model / LM judge calibration | Full analysis (Section 4) | Not replicated |
