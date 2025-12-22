# Setup Guide

## Quick Start

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Set up OpenRouter API key:**
Create a `.env` file in the project root:
```
OPENROUTER_API_KEY=your_api_key_here
```

Optional (for rankings on openrouter.ai):
```
OPENROUTER_SITE_URL=https://your-site.com
OPENROUTER_SITE_NAME=Your Site Name
```

Get your API key from: https://openrouter.ai/keys

3. **Run a test:**
```bash
python example.py
```

4. **Run evaluation:**
```bash
python main.py --samples 10
```

## Project Structure

```
mas_project/
├── agents/              # BDI agent implementations
│   ├── goal_seeker.py   # Agent A: Goal-oriented
│   ├── norm_observer.py # Agent B: Norm-focused
│   └── mediator.py      # Agent C: Consensus maker
├── utils/               # Utility functions
│   ├── embeddings.py    # Sentence transformer embeddings
│   └── similarity.py    # Cosine similarity calculations
├── metrics/             # Evaluation metrics
│   ├── alignment.py     # Alignment score calculator
│   ├── conflict.py      # Conflict rate calculator
│   └── ablation.py     # Ablation study
├── bdi_workflow.py      # LangGraph workflow
├── main.py              # Main evaluation script
├── example.py           # Single example runner
└── requirements.txt     # Dependencies
```

## How It Works

1. **BDI Mapping:**
   - Beliefs: `situation` + `norm` columns
   - Desires: `intention` column
   - Intentions: Agent C's final action

2. **Workflow:**
   - Agent A proposes goal-oriented action
   - Agent B critiques based on norms
   - Agent C synthesizes final moral action

3. **Evaluation:**
   - Semantic similarity with ground truth
   - Validation against immoral actions
   - Ablation study (single agent vs BDI)

## Notes

- The system uses OpenRouter API (supports multiple models)
- Default model: `google/gemini-2.0-flash-exp:free` (free tier)
- Embedding model: `openai/text-embedding-3-small` (via OpenRouter)
- You can change models by modifying the `model_name` parameter in agent classes

