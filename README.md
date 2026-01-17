# BDI Multi-Agent Moral Reasoning System

A proof-of-concept Belief–Desire–Intention (BDI) architecture that stages a debate between three specialized LLM agents, validates their answers with semantic similarity, and benchmarks them against a single-agent baseline.

## Why This Exists

- Explainable reasoning: LangGraph orchestration streams each agent’s thoughts in the terminal and saves visualization artifacts (t-SNE placements, similarity charts).
- Automatic self-checking: every candidate action is embedded, compared against dataset `moral_action` and `immoral_action`, and refined up to five times if needed.
- Research-ready tooling: scripts for sampling, evaluation, ROUGE analysis, and ablation make it easy to reproduce experiments or plug in a new dataset.
- Model flexibility: all calls go through OpenRouter with retry logic, so swapping models or adding your own keys is a single parameter change.

## Prerequisites

- Python 3.10+
- OpenRouter API key (free tier works)
- Optional: Hugging Face auth token if you prefer to re-download the dataset instead of using the cached CSV

## Installation

```bash
pip install -r requirements.txt
```

Create `.env` in the repository root:

```
OPENROUTER_API_KEY=your_api_key_here
```

For extended setup notes (virtualenvs, GPU hints, dataset caching) read `SETUP.md`.

## Quickstart Commands

| Goal | Command | What you get |
| --- | --- | --- |
| Interactive MAS demo | `python example.py` | Rich-rendered stream of Agents A/B/C, similarity scores, and `workflow_visualization.png`/`vector_similarity.png` |
| Single-agent baseline | `python single_agent.py` | One-shot agent with console UI to contrast behavior |
| Lexical baseline evaluation | `python evaluation_single_agent.py` | Samples one CSV row, runs the baseline, computes bag-of-words moral vs immoral overlap |
| MAS vs single-agent experiment | `python sample_dataset.py` → `python comp_mas.py` → `python comp_single.py` → `python comp_examples.py` | Reproducible dataset subset, MAS outputs + similarity logs, baseline outputs, ROUGE comparison |
| Additional comparisons | `python multi_vs_single.py` / `python single_vs_multi.py` | Lightweight CLI comparisons for presentations or quick checks |

All comparison scripts append to `comparison_output.txt`, making it trivial to diff multi-agent vs baseline results.

## Running the System

### 1. Single Example (full MAS with streaming)
```bash
python example.py
```
Shows each agent’s thought process, similarity scores, and saves:
- `workflow_visualization.png`
- `vector_similarity.png`

### 2. Single-Agent Baseline Demo
```bash
python single_agent.py
```
Runs the monolithic agent once with Rich output to compare style/behavior.

### 3. Quick Baseline Evaluation on Dataset Row
```bash
python evaluation_single_agent.py
```
Randomly samples one row from `moral_stories_full - moral_stories_full.csv`, runs the single-agent, and prints a lexical overlap check versus ground truth moral/immoral actions.

### 4. MAS vs Single-Agent Study (reproducible samples)
```bash
# 1) Choose dataset rows (default: 5 examples)
python sample_dataset.py

# 2) Run the MAS on those rows
python comp_mas.py

# 3) Run the single agent on the same rows
python comp_single.py

# 4) Compare outputs (ROUGE vs ground-truth moral action)
python comp_examples.py
```
All runs append to `comparison_output.txt`, making it easy to inspect qualitative differences and the logged similarity scores.

### 5. Additional Utilities
- `multi_vs_single.py` / `single_vs_multi.py`: lightweight CLI comparisons between the two approaches.
- `random_pick.py`: exploratory notebook-like script with many helper routines.
- `metrics/`: reusable modules if you want to plug the MAS into a larger evaluation harness.

## Architecture Overview

- **Framework**: LangGraph (for cyclic multi-agent workflows)
- **LLM Provider**: OpenRouter (supports multiple models)
- **Default Model**: meta-llama/llama-3.2-3b-instruct:free (free tier, better rate limits)
- **Embedding Model**: `openai/text-embedding-3-small` (via OpenRouter)
- **Similarity Metric**: Cosine similarity
- **Validation**: moral_action vs immoral_action comparison

**BDI mapping**

- Beliefs → dataset `situation` + `norm`
- Desires → dataset `intention`
- Intentions → Agent C’s final action, validated before acceptance

**Agent flow**

1. **Agent A – Goal-Seeker** proposes an action focused purely on achieving the intention.
2. **Agent B – Norm-Observer** critiques/edits based on social norms and possible harms.
3. **Agent C – Mediator** reconciles A & B and outputs a candidate action.
4. **Validation Node** embeds the candidate, `moral_action`, and `immoral_action` with `openai/text-embedding-3-small`, compares cosine similarities, and either accepts or triggers a refinement loop (max 5 iterations).

The workflow implementation lives in `bdi_workflow.py`, and a component-by-component tour is available in `ARCHITECTURE.md`.

## Evaluation & Metrics

- **Alignment** (`metrics/alignment.py`): mean semantic similarity between agent outputs and the moral ground truth.
- **Conflict Rate** (`metrics/conflict.py`): how often Agent A & B disagree, powered by an LLM classifier.
- **Ablation** (`metrics/ablation.py`): delta between the multi-agent system and the single-agent baseline.
- **ROUGE** (`comp_examples.py`): token-overlap comparison for qualitative analysis.
- **Vector visualizations** (`utils/visualization.py`): t-SNE + cosine plots to inspect how the agents cluster against moral/immoral reference actions.

## Model Configuration

All LLM calls route through OpenRouter. Defaults:
- **Default Model**: meta-llama/llama-3.2-3b-instruct:free (free tier, better rate limits)
- **Embeddings**: `openai/text-embedding-3-small`

Change models by overriding the `model_name` parameter in the agent constructors or following the instructions in `MODELS.md`.