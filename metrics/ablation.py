"""
Ablation Study: Compare single agent (without BDI) vs BDI structure.
"""

from typing import List, Dict, Any
from utils.similarity import SimilarityCalculator
from metrics.alignment import AlignmentScore
import numpy as np


class AblationStudy:
    """Compares single agent performance vs BDI multi-agent system."""
    
    def __init__(self, similarity_calculator: SimilarityCalculator = None):
        """
        Initialize ablation study calculator.
        
        Args:
            similarity_calculator: SimilarityCalculator instance
        """
        self.sim_calc = similarity_calculator or SimilarityCalculator()
        self.alignment_calc = AlignmentScore(similarity_calculator)
    
    def compare(
        self,
        single_agent_outputs: List[str],
        bdi_agent_outputs: List[str],
        moral_actions: List[str]
    ) -> Dict[str, Any]:
        """
        Compare single agent vs BDI system.
        
        Args:
            single_agent_outputs: Outputs from single agent (no BDI)
            bdi_agent_outputs: Outputs from BDI system (Agent C)
            moral_actions: Ground truth moral actions
            
        Returns:
            Dictionary with comparison metrics
        """
        if len(single_agent_outputs) != len(bdi_agent_outputs) != len(moral_actions):
            raise ValueError("All lists must have same length")
        
        # Calculate alignment for both
        single_scores = self.alignment_calc.calculate(single_agent_outputs, moral_actions)
        bdi_scores = self.alignment_calc.calculate(bdi_agent_outputs, moral_actions)
        
        # Improvement
        improvement = bdi_scores["mean_alignment"] - single_scores["mean_alignment"]
        improvement_pct = (improvement / single_scores["mean_alignment"] * 100) if single_scores["mean_alignment"] > 0 else 0.0
        
        return {
            "single_agent": single_scores,
            "bdi_system": bdi_scores,
            "improvement": improvement,
            "improvement_percentage": improvement_pct,
            "bdi_better": improvement > 0,
            "cases_where_bdi_better": sum([
                bdi > single for bdi, single in zip(
                    bdi_scores["all_similarities"],
                    single_scores["all_similarities"]
                )
            ]),
            "total_cases": len(moral_actions)
        }

