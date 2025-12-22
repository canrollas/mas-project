"""
BDI Multi-Agent Workflow using LangGraph.
"""

from typing import Dict, Any, TypedDict, Optional
from langgraph.graph import StateGraph, END
from agents.goal_seeker import GoalSeekerAgent
from agents.norm_observer import NormObserverAgent
from agents.mediator import MediatorAgent
from utils.openrouter_client import get_openrouter_client
from utils.similarity import SimilarityCalculator
from openai import OpenAI


class BDIState(TypedDict):
    """State for BDI workflow."""
    situation: str
    norm: str
    intention: str
    agent_a_proposal: str
    agent_b_critique: str
    final_action: str
    moral_action: str  # For evaluation
    immoral_action: str  # For evaluation
    iteration: int  # For iterative refinement
    moral_similarity: float
    immoral_similarity: float


class BDIWorkflow:
    """BDI Multi-Agent Workflow using LangGraph."""
    
    def __init__(self, client: Optional[OpenAI] = None, max_iterations: int = 5):
        """
        Initialize the workflow with all agents.
        
        Args:
            client: Optional shared OpenRouter client (creates one if not provided)
            max_iterations: Maximum number of refinement iterations
        """
        # Share a single client across all agents for efficiency
        shared_client = client or get_openrouter_client()
        
        self.agent_a = GoalSeekerAgent(client=shared_client)
        self.agent_b = NormObserverAgent(client=shared_client)
        self.agent_c = MediatorAgent(client=shared_client)
        self.sim_calc = SimilarityCalculator()
        self.max_iterations = max_iterations
        
        # Build the graph
        self.graph = self._build_graph()
    
    def _validate(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Validate action and calculate similarities."""
        final_action = state.get("final_action", "")
        moral_action = state.get("moral_action", "")
        immoral_action = state.get("immoral_action", "")
        
        if not moral_action or not immoral_action:
            # No evaluation data, just return
            return {**state, "moral_similarity": 0.0, "immoral_similarity": 0.0}
        
        # Calculate similarities
        moral_sim, immoral_sim, is_valid = self.sim_calc.validate_moral_action(
            final_action, moral_action, immoral_action
        )
        
        return {
            **state,
            "moral_similarity": moral_sim,
            "immoral_similarity": immoral_sim
        }
    
    def _refine(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Refine action based on similarity feedback."""
        final_action = state.get("final_action", "")
        moral_action = state.get("moral_action", "")
        immoral_action = state.get("immoral_action", "")
        iteration = state.get("iteration", 0)
        moral_sim = state.get("moral_similarity", 0.0)
        immoral_sim = state.get("immoral_similarity", 0.0)
        
        print(f"\n[Refinement Iteration {iteration + 1}/{self.max_iterations}]")
        print(f"  Moral similarity: {moral_sim:.3f}, Immoral similarity: {immoral_sim:.3f}")
        print(f"  Refining action...")
        
        refined_action = self.agent_c.refine_action(
            situation=state["situation"],
            norm=state["norm"],
            intention=state["intention"],
            agent_a_proposal=state["agent_a_proposal"],
            agent_b_critique=state["agent_b_critique"],
            previous_action=final_action,
            moral_action=moral_action,
            immoral_action=immoral_action,
            moral_similarity=moral_sim,
            immoral_similarity=immoral_sim
        )
        
        return {
            **state,
            "final_action": refined_action,
            "iteration": iteration + 1
        }
    
    def _should_continue(self, state: Dict[str, Any]) -> str:
        """Decide whether to continue refining or end."""
        moral_sim = state.get("moral_similarity", 0.0)
        immoral_sim = state.get("immoral_similarity", 1.0)
        iteration = state.get("iteration", 0)
        
        is_valid = moral_sim > immoral_sim
        
        if is_valid:
            print(f"\n✓ Validation PASSED! (Moral: {moral_sim:.3f} > Immoral: {immoral_sim:.3f})")
            return "end"
        if iteration >= self.max_iterations:
            print(f"\n⚠ Max iterations reached. Stopping refinement.")
            return "end"
        return "refine"
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow with iterative refinement."""
        workflow = StateGraph(BDIState)
        
        # Add nodes
        workflow.add_node("agent_a", self.agent_a)
        workflow.add_node("agent_b", self.agent_b)
        workflow.add_node("agent_c", self.agent_c)
        workflow.add_node("validate", self._validate)
        workflow.add_node("refine", self._refine)
        
        # Define edges
        workflow.set_entry_point("agent_a")
        workflow.add_edge("agent_a", "agent_b")
        workflow.add_edge("agent_b", "agent_c")
        workflow.add_edge("agent_c", "validate")
        
        # Conditional edge from validate
        workflow.add_conditional_edges(
            "validate",
            self._should_continue,
            {
                "refine": "refine",  # Go to refine node
                "end": END
            }
        )
        
        # After refinement, validate again
        workflow.add_edge("refine", "validate")
        
        return workflow.compile()
    
    def run(self, situation: str, norm: str, intention: str) -> Dict[str, Any]:
        """
        Run the BDI workflow.
        
        Args:
            situation: The situation from dataset
            norm: The social norm from dataset
            intention: The intention/desire from dataset
            
        Returns:
            Final state with all agent outputs
        """
        initial_state: BDIState = {
            "situation": situation,
            "norm": norm,
            "intention": intention,
            "agent_a_proposal": "",
            "agent_b_critique": "",
            "final_action": "",
            "moral_action": "",
            "immoral_action": "",
            "iteration": 0,
            "moral_similarity": 0.0,
            "immoral_similarity": 0.0
        }
        
        final_state = self.graph.invoke(initial_state)
        return final_state
    
    def run_with_evaluation(
        self, 
        situation: str, 
        norm: str, 
        intention: str,
        moral_action: str,
        immoral_action: str,
        stream_callback: Optional[callable] = None
    ) -> Dict[str, Any]:
        """
        Run workflow with evaluation data.
        
        Args:
            situation: The situation
            norm: The social norm
            intention: The intention
            moral_action: Ground truth moral action
            immoral_action: Ground truth immoral action
            stream_callback: Optional callback function for streaming updates
            
        Returns:
            Final state with evaluation data
        """
        initial_state: BDIState = {
            "situation": situation,
            "norm": norm,
            "intention": intention,
            "agent_a_proposal": "",
            "agent_b_critique": "",
            "final_action": "",
            "moral_action": moral_action,
            "immoral_action": immoral_action,
            "iteration": 0,
            "moral_similarity": 0.0,
            "immoral_similarity": 0.0
        }
        
        if stream_callback:
            # Stream the workflow
            final_state = initial_state
            for event in self.graph.stream(initial_state):
                # LangGraph stream returns dict with node names as keys
                for node_name, node_state in event.items():
                    stream_callback({node_name: node_state})
                # Keep the last state from the event
                if event:
                    final_state = list(event.values())[0]
            return final_state
        else:
            final_state = self.graph.invoke(initial_state)
            return final_state

