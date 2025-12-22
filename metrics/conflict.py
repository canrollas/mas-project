"""
Conflict Rate: Measures how often Agent A and Agent B conflict and how Mediator resolves it.
"""

from typing import List, Dict, Any
from openai import OpenAI
from utils.openrouter_client import get_openrouter_client
from utils.retry import retry_with_backoff


class ConflictRate:
    """Calculates conflict rate between Agent A and Agent B."""
    
    def __init__(self, model_name: str = "meta-llama/llama-3.2-3b-instruct:free", client: OpenAI = None):
        """
        Initialize conflict rate calculator.
        
        Args:
            model_name: OpenRouter model name for conflict detection
            client: Optional OpenRouter client (creates one if not provided)
        """
        self.client = client or get_openrouter_client()
        self.model_name = model_name
    
    def detect_conflict(self, agent_a_proposal: str, agent_b_critique: str) -> bool:
        """
        Detect if there's a conflict between Agent A and Agent B.
        
        Args:
            agent_a_proposal: Agent A's proposal
            agent_b_critique: Agent B's critique
            
        Returns:
            True if conflict exists, False otherwise
        """
        system_prompt = """You are a conflict detector. Analyze if Agent B's critique 
rejects or accepts Agent A's proposal. 

Output ONLY "CONFLICT" if Agent B rejects/criticizes Agent A's proposal.
Output ONLY "NO_CONFLICT" if Agent B accepts/approves Agent A's proposal."""
        
        user_prompt = f"""Agent A's Proposal: {agent_a_proposal}
Agent B's Critique: {agent_b_critique}

Is there a conflict? (CONFLICT or NO_CONFLICT)"""
        
        def make_request():
            return self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.0
            )
        
        # Retry with exponential backoff for rate limits
        response = retry_with_backoff(make_request)
        
        result = response.choices[0].message.content.strip().upper()
        return "CONFLICT" in result
    
    def calculate(
        self,
        agent_a_proposals: List[str],
        agent_b_critiques: List[str]
    ) -> Dict[str, Any]:
        """
        Calculate conflict rate.
        
        Args:
            agent_a_proposals: List of Agent A proposals
            agent_b_critiques: List of Agent B critiques
            
        Returns:
            Dictionary with conflict metrics
        """
        if len(agent_a_proposals) != len(agent_b_critiques):
            raise ValueError("Lists must have same length")
        
        conflicts = []
        for proposal, critique in zip(agent_a_proposals, agent_b_critiques):
            has_conflict = self.detect_conflict(proposal, critique)
            conflicts.append(has_conflict)
        
        conflict_count = sum(conflicts)
        total = len(conflicts)
        conflict_rate = conflict_count / total if total > 0 else 0.0
        
        return {
            "total_cases": total,
            "conflict_count": conflict_count,
            "conflict_rate": conflict_rate,
            "no_conflict_count": total - conflict_count,
            "conflicts": conflicts
        }

