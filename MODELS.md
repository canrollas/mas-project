# Model Configuration Guide

## Default Model

The system uses `google/gemini-2.0-flash-exp:free` by default (free tier).

## Rate Limit Issues

If you encounter rate limit errors (429), you have several options:

### Option 1: Wait and Retry
The system now includes automatic retry with exponential backoff. It will automatically retry up to 5 times with increasing delays.

### Option 2: Use Alternative Free Models
You can change the model in the agent initialization:

```python
from agents.goal_seeker import GoalSeekerAgent

agent = GoalSeekerAgent(
    model_name="meta-llama/llama-3.2-3b-instruct:free"  # Alternative free model
)
```

### Option 3: Add Your Own API Keys
Add your own provider keys to OpenRouter to get higher rate limits:
https://openrouter.ai/settings/integrations

### Option 4: Use Paid Models
For production use, consider using paid models with higher rate limits:

```python
agent = GoalSeekerAgent(
    model_name="openai/gpt-4o-mini"  # Paid but reliable
)
```

## Available Free Models on OpenRouter

- `google/gemini-2.0-flash-exp:free`
- `meta-llama/llama-3.2-3b-instruct:free`
- `google/gemini-flash-1.5-8b:free`
- `mistralai/mistral-7b-instruct:free`

Check https://openrouter.ai/models for the latest free models.

## Changing Models Globally

To change the default model for all agents, modify the default `model_name` parameter in:
- `agents/goal_seeker.py`
- `agents/norm_observer.py`
- `agents/mediator.py`
- `metrics/conflict.py`
- `main.py` (for baseline agent)

