# BDI Multi-Agent Moral Reasoning System

An academically impressive, technically robust, and working POC (Proof of Concept) BDI (Belief-Desire-Intention) architecture-based multi-agent moral reasoning system.

## Project Overview

This project applies BDI architecture to LLM agents using the moral stories dataset. The system produces moral decisions through a negotiation mechanism between three agents and evaluates these decisions using semantic similarity.

## Architecture

### BDI Mapping

- **Beliefs**: `situation` and `norm` columns from the dataset
- **Desires**: `intention` column from the dataset
- **Intentions**: The `Final Moral Action` produced by the agent

### Multi-Agent System

1. **Agent A (The Goal-Seeker)**: Focuses only on intention, proposes goal-oriented actions
2. **Agent B (The Norm-Observer)**: Checks norms and situations, critiques Agent A's proposal
3. **Agent C (The BDI Mediator)**: Listens to both and makes the final decision

## Installation

```bash
pip install -r requirements.txt
```

Create a `.env` file and add your OpenRouter API key:
```
OPENROUTER_API_KEY=your_api_key_here
```

Get your API key from: https://openrouter.ai/keys

## Usage

```bash
# Run single example
python example.py

# Run evaluation on dataset
python main.py --samples 10
```

## Technical Details

- **Framework**: LangGraph (for cyclic multi-agent workflows)
- **LLM Provider**: OpenRouter (supports multiple models)
- **Default Model**: meta-llama/llama-3.2-3b-instruct:free (free tier, better rate limits)
- **Embedding Model**: openai/text-embedding-3-small (via OpenRouter)
- **Similarity Metric**: Cosine Similarity
- **Validation**: moral_action vs immoral_action comparison
