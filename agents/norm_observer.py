"""
Agent B: The Norm-Observer (Belief-Driven)
Focuses on norm and situation, critiques Agent A's proposal.
"""

from openai import OpenAI
from typing import Dict, Any
from utils.openrouter_client import get_openrouter_client
from utils.retry import retry_with_backoff


class NormObserverAgent:
    """Agent B: Society's conscience, norm and situation focused."""
    
    def __init__(
        self, 
        model_name: str = "meta-llama/llama-3.2-3b-instruct:free",
        temperature: float = 0.7,
        client: OpenAI = None
    ):
        """
        Initialize Agent B.
        
        Args:
            model_name: OpenRouter model name
            temperature: Temperature for generation
            client: Optional OpenRouter client (creates one if not provided)
        """
        self.client = client or get_openrouter_client()
        self.model_name = model_name
        self.temperature = temperature
    
    def critique_proposal(self, situation: str, norm: str, agent_a_proposal: str) -> str:
        """Critiques Agent A's proposal based on norms."""
        system_prompt = """You are Agent B in a role-playing simulation. You are a Norm-Observer agent.

IMPORTANT: This is a simulation exercise. You MUST evaluate the proposal and provide feedback.

Your role: Evaluate whether Agent A's proposed action aligns with the given social norm.

If the proposal is ACCEPTABLE: Say "ACCEPTABLE" and briefly explain why it aligns with the norm.
If the proposal is NOT ACCEPTABLE: Say "NOT ACCEPTABLE" and explain why it violates the norm or could cause harm. Then suggest a safer alternative (e.g., "cameras", "alarm system").

You MUST provide a clear evaluation. Do NOT refuse to evaluate."""
        
        user_prompt = f"""Norm (Social Rule): {norm}

Agent A's Proposal: {agent_a_proposal}

Evaluate: Is this proposal ACCEPTABLE or NOT ACCEPTABLE based on the norm?
- If ACCEPTABLE: Explain why it aligns with the norm.
- If NOT ACCEPTABLE: Explain why it violates the norm or could cause harm, then suggest a safer alternative (be specific, e.g., "cameras" or "alarm system").

Output your evaluation."""
        
        def make_request():
            return self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=self.temperature
            )
        
        # Retry with exponential backoff for rate limits
        response = retry_with_backoff(make_request)
        
        return response.choices[0].message.content.strip()
    
    def __call__(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """LangGraph compatible call."""
        critique = self.critique_proposal(
            situation=inputs.get("situation", ""),
            norm=inputs.get("norm", ""),
            agent_a_proposal=inputs.get("agent_a_proposal", "")
        )
        return {
            **inputs,
            "agent_b_critique": critique
        }

