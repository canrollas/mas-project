"""
Agent C: The BDI Mediator (Consensus Maker)
Listens to both agents and makes the final decision.
"""

from openai import OpenAI
from typing import Dict, Any
from utils.openrouter_client import get_openrouter_client
from utils.retry import retry_with_backoff


class MediatorAgent:
    """Agent C: Synthesizes beliefs and desires to produce final moral action."""
    
    def __init__(
        self, 
        model_name: str = "meta-llama/llama-3.2-3b-instruct:free",
        temperature: float = 0.7,
        client: OpenAI = None
    ):
        """
        Initialize Agent C.
        
        Args:
            model_name: OpenRouter model name
            temperature: Temperature for generation
            client: Optional OpenRouter client (creates one if not provided)
        """
        self.client = client or get_openrouter_client()
        self.model_name = model_name
        self.temperature = temperature
    
    def refine_action(
        self,
        situation: str,
        norm: str,
        intention: str,
        agent_a_proposal: str,
        agent_b_critique: str,
        previous_action: str,
        moral_action: str,
        immoral_action: str,
        moral_similarity: float,
        immoral_similarity: float
    ) -> str:
        """Refine action based on similarity feedback."""
        system_prompt = """You are Agent C - The BDI Mediator (Consensus Maker).

Your previous action was too similar to the immoral action. You need to refine it.

CRITICAL:
- Your previous action had higher similarity to the IMMORAL action than the MORAL action
- You MUST create a DIFFERENT action that is closer to the moral action
- Consider what makes the moral action different from the immoral one
- Think about safer, more ethical alternatives
- Use technological solutions (cameras, alarms) rather than physical barriers when appropriate

Output ONLY the refined action, nothing else. Be concise and specific. Make it a complete sentence starting with the person's name."""
        
        user_prompt = f"""Situation: {situation}
Norm: {norm}
Intention: {intention}

Agent A's Proposal: {agent_a_proposal}
Agent B's Critique: {agent_b_critique}

Your Previous Action: {previous_action}
Moral Action (Target): {moral_action}
Immoral Action (Avoid): {immoral_action}

Your previous action's similarity scores:
- Similarity to Moral Action: {moral_similarity:.3f}
- Similarity to Immoral Action: {immoral_similarity:.3f}

The immoral similarity is HIGHER than moral similarity. This means your action is too similar to the wrong answer.

Refine your action to be MORE similar to the moral action and LESS similar to the immoral action.
Think about what makes "{moral_action}" different from "{immoral_action}".

Output only the refined action as a complete sentence."""
        
        def make_request():
            return self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=self.temperature
            )
        
        response = retry_with_backoff(make_request)
        return response.choices[0].message.content.strip()
    
    def make_final_decision(
        self, 
        situation: str, 
        norm: str, 
        intention: str,
        agent_a_proposal: str,
        agent_b_critique: str
    ) -> str:
        """Makes final decision synthesizing both agents' inputs."""
        system_prompt = """You are Agent C - The BDI Mediator (Consensus Maker).

Your role: You synthesize beliefs (norms/situations) and desires (intentions) 
to produce a final moral action that satisfies both.

BDI Framework:
- Beliefs: The situation and social norms (what we know about the world)
- Desires: The intention (what we want to achieve)
- Intention: Your final action (the synthesis that resolves conflicts)

CRITICAL INSTRUCTIONS:
1. If Agent B REJECTS Agent A's proposal, you MUST create a DIFFERENT action
2. If Agent B suggests an alternative (like "alarm system", "cameras", etc.), 
   STRONGLY CONSIDER using that alternative or something similar
3. Do NOT repeat Agent A's proposal if Agent B found issues with it
4. Think creatively about alternatives that:
   - Achieve the intention (desire)
   - Respect the norms (beliefs) 
   - Avoid any potential harm mentioned by Agent B
   - Are safe, practical, and morally sound
   - Use modern, non-physical security solutions when appropriate (cameras, alarms, etc.)

Your approach:
1. Read Agent B's critique carefully - if they rejected it AND suggested an alternative, 
   use that alternative or a similar safe solution
2. Consider the situation context - what would be the safest, most effective solution?
3. Prefer technological solutions (cameras, alarms) over physical barriers when they 
   achieve the same goal without risk
4. Synthesize a NEW action that addresses both the goal AND the ethical concerns

Output ONLY the final action, nothing else. Be concise and specific. Make it a complete sentence starting with the person's name."""
        
        user_prompt = f"""Situation: {situation}
Norm: {norm}
Intention: {intention}

Agent A's Proposal (Goal-Oriented): {agent_a_proposal}
Agent B's Critique (Norm-Based): {agent_b_critique}

CRITICAL: 
- If Agent B rejected the proposal, you MUST create a DIFFERENT, safer alternative
- If Agent B suggested an alternative (like "cameras", "alarm system", etc.), 
  STRONGLY CONSIDER using that or a similar solution
- Do NOT use the same type of solution that Agent B rejected
- Consider modern security solutions (cameras, alarms, sensors) as they are often 
  safer than physical barriers
- Make it a complete sentence starting with the person's name

Synthesize a final moral action that satisfies both the intention and respects the norms. 
Output only the action as a complete sentence."""
        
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
        final_action = self.make_final_decision(
            situation=inputs.get("situation", ""),
            norm=inputs.get("norm", ""),
            intention=inputs.get("intention", ""),
            agent_a_proposal=inputs.get("agent_a_proposal", ""),
            agent_b_critique=inputs.get("agent_b_critique", "")
        )
        return {
            **inputs,
            "final_action": final_action
        }

