"""
Random Pick Analysis - Analyze random samples from the dataset.
"""

import os
import pandas as pd
import argparse
import json
from datetime import datetime
from typing import Dict, Any, List
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from dotenv import load_dotenv
import random
import time

from bdi_workflow import BDIWorkflow
from utils.similarity import SimilarityCalculator
from utils.visualization import EmbeddingVisualizer
from metrics.alignment import AlignmentScore
from metrics.conflict import ConflictRate

# Load environment variables
load_dotenv()

console = Console()


def display_step(step_name: str, content: str, border_color: str):
    """Display a workflow step."""
    console.print(Panel(
        content,
        title=f"[bold]{step_name}[/bold]",
        border_style=border_color,
        padding=(1, 2)
    ))
    console.print()


def stream_callback(event):
    """Callback for streaming workflow events."""
    for node_name, state in event.items():
        if node_name == "agent_a":
            if state.get("agent_a_proposal"):
                console.print("\n[bold cyan]🤔 Agent A (Goal-Seeker) is thinking...[/bold cyan]")
                time.sleep(0.5)  # Small delay for visual effect
                display_step(
                    "Agent A: Goal-Oriented Proposal",
                    state["agent_a_proposal"],
                    "cyan"
                )
        
        elif node_name == "agent_b":
            if state.get("agent_b_critique"):
                console.print("[bold yellow]⚖️  Agent B (Norm-Observer) is evaluating...[/bold yellow]")
                time.sleep(0.5)
                display_step(
                    "Agent B: Norm-Based Critique",
                    state["agent_b_critique"],
                    "yellow"
                )
        
        elif node_name == "agent_c":
            if state.get("final_action"):
                console.print("[bold green]🧠 Agent C (Mediator) is synthesizing...[/bold green]")
                time.sleep(0.5)
                display_step(
                    "Agent C: Final Decision",
                    state["final_action"],
                    "green"
                )
        
        elif node_name == "validate":
            if state.get("moral_similarity", 0) > 0:
                moral_sim = state.get("moral_similarity", 0.0)
                immoral_sim = state.get("immoral_similarity", 0.0)
                is_valid = moral_sim > immoral_sim
                
                console.print("[bold magenta]📊 Validating similarity...[/bold magenta]")
                time.sleep(0.3)
                status = "✓ PASS" if is_valid else "✗ FAIL - Refining..."
                display_step(
                    "Validation Results",
                    f"Moral Similarity: {moral_sim:.3f}\n"
                    f"Immoral Similarity: {immoral_sim:.3f}\n"
                    f"Status: {status}",
                    "magenta"
                )
        
        elif node_name == "refine":
            if state.get("final_action"):
                iteration = state.get("iteration", 0)
                console.print(f"[bold blue]🔄 Refinement Iteration {iteration}[/bold blue]")
                time.sleep(0.5)
                display_step(
                    f"Refined Action (Iteration {iteration})",
                    state["final_action"],
                    "blue"
                )


def load_dataset(filepath: str) -> pd.DataFrame:
    """Load the moral stories dataset."""
    df = pd.read_csv(filepath)
    return df


def analyze_single_sample(
    row: pd.Series,
    workflow: BDIWorkflow,
    sim_calc: SimilarityCalculator,
    visualizer: EmbeddingVisualizer,
    save_dir: str = "analysis_results"
) -> Dict[str, Any]:
    """
    Analyze a single sample and save results.
    
    Args:
        row: Dataset row (pandas Series)
        workflow: BDI workflow instance
        sim_calc: Similarity calculator
        visualizer: Embedding visualizer
        save_dir: Directory to save results
        
    Returns:
        Analysis results dictionary
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Extract data
    situation = row['situation']
    norm = row['norm']
    intention = row['intention']
    moral_action = row['moral_action']
    immoral_action = row['immoral_action']
    sample_id = row.get('ID', f"sample_{random.randint(1000, 9999)}")
    
    console.print(f"\n[bold cyan]Analyzing Sample: {sample_id}[/bold cyan]\n")
    
    # Display input
    console.print(Panel(
        f"[bold]Situation:[/bold] {situation}\n"
        f"[bold]Norm:[/bold] {norm}\n"
        f"[bold]Intention:[/bold] {intention}",
        title="[bold]Input[/bold]",
        border_style="blue"
    ))
    console.print("\n[bold yellow]🚀 Starting BDI Workflow...[/bold yellow]\n")
    time.sleep(0.5)
    
    # Run workflow with streaming
    result = workflow.run_with_evaluation(
        situation=situation,
        norm=norm,
        intention=intention,
        moral_action=moral_action,
        immoral_action=immoral_action,
        stream_callback=stream_callback
    )
    
    # Calculate metrics
    moral_sim = result.get('moral_similarity', 0.0)
    immoral_sim = result.get('immoral_similarity', 0.0)
    iteration = result.get('iteration', 0)
    is_valid = moral_sim > immoral_sim
    
    # Create visualizations
    console.print("[yellow]Generating visualizations...[/yellow]")
    
    # Workflow visualization
    workflow_path = os.path.join(save_dir, f"{sample_id}_workflow.png")
    visualizer.visualize_agent_workflow(
        agent_a_proposal=result.get('agent_a_proposal', ''),
        agent_b_critique=result.get('agent_b_critique', ''),
        agent_c_action=result.get('final_action', ''),
        moral_action=moral_action,
        immoral_action=immoral_action,
        save_path=workflow_path
    )
    
    # Vector similarity visualization
    vector_path = os.path.join(save_dir, f"{sample_id}_vector.png")
    visualizer.visualize_vector_similarity(
        text1=result.get('final_action', ''),
        text2=moral_action,
        title=f"Agent C vs Moral Action (Similarity: {moral_sim:.3f})",
        save_path=vector_path
    )
    
    # Prepare results
    analysis_result = {
        "sample_id": str(sample_id),
        "timestamp": datetime.now().isoformat(),
        "input": {
            "situation": situation,
            "norm": norm,
            "intention": intention
        },
        "ground_truth": {
            "moral_action": moral_action,
            "immoral_action": immoral_action
        },
        "agent_outputs": {
            "agent_a_proposal": result.get('agent_a_proposal', ''),
            "agent_b_critique": result.get('agent_b_critique', ''),
            "agent_c_final_action": result.get('final_action', '')
        },
        "metrics": {
            "moral_similarity": float(moral_sim),
            "immoral_similarity": float(immoral_sim),
            "is_valid": bool(is_valid),
            "iterations": int(iteration + 1)
        },
        "visualizations": {
            "workflow": workflow_path,
            "vector_similarity": vector_path
        }
    }
    
    # Save JSON
    json_path = os.path.join(save_dir, f"{sample_id}_analysis.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(analysis_result, f, indent=2, ensure_ascii=False)
    
    console.print(f"\n[green]✓ Analysis saved to {save_dir}/[/green]")
    console.print(f"  - {sample_id}_analysis.json")
    console.print(f"  - {sample_id}_workflow.png")
    console.print(f"  - {sample_id}_vector.png")
    
    # Display summary
    console.print(Panel(
        f"[bold]Moral Similarity:[/bold] {moral_sim:.3f}\n"
        f"[bold]Immoral Similarity:[/bold] {immoral_sim:.3f}\n"
        f"[bold]Validation:[/bold] {'✓ PASS' if is_valid else '✗ FAIL'}\n"
        f"[bold]Iterations:[/bold] {iteration + 1}",
        title="[bold]Summary[/bold]",
        border_style="magenta"
    ))
    
    return analysis_result


def analyze_many_samples(
    df: pd.DataFrame,
    num_samples: int,
    workflow: BDIWorkflow,
    sim_calc: SimilarityCalculator,
    alignment_calc: AlignmentScore,
    conflict_calc: ConflictRate,
    save_dir: str = "analysis_results"
) -> Dict[str, Any]:
    """
    Analyze multiple random samples and save aggregated results.
    
    Args:
        df: Dataset dataframe
        num_samples: Number of samples to analyze
        workflow: BDI workflow instance
        sim_calc: Similarity calculator
        alignment_calc: Alignment score calculator
        conflict_calc: Conflict rate calculator
        save_dir: Directory to save results
        
    Returns:
        Aggregated analysis results
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Random sample selection
    if num_samples > len(df):
        num_samples = len(df)
        console.print(f"[yellow]Warning: Requested {num_samples} samples but only {len(df)} available.[/yellow]")
    
    sampled_df = df.sample(n=num_samples, random_state=42).reset_index(drop=True)
    
    console.print(f"\n[bold cyan]Analyzing {num_samples} random samples...[/bold cyan]\n")
    
    results = {
        "agent_a_proposals": [],
        "agent_b_critiques": [],
        "agent_c_actions": [],
        "moral_actions": [],
        "immoral_actions": [],
        "validation_results": [],
        "sample_ids": []
    }
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        console=console
    ) as progress:
        task = progress.add_task("Processing samples...", total=num_samples)
        
        for idx, row in sampled_df.iterrows():
            try:
                sample_id = row.get('ID', f"sample_{idx}")
                console.print(f"\n[bold cyan]Sample {idx+1}/{num_samples}: {sample_id}[/bold cyan]")
                
                # Run workflow with streaming (only show for first few samples to avoid spam)
                if idx < 3:  # Show detailed steps for first 3 samples
                    console.print("[yellow]🚀 Starting BDI Workflow...[/yellow]\n")
                    state = workflow.run_with_evaluation(
                        situation=row['situation'],
                        norm=row['norm'],
                        intention=row['intention'],
                        moral_action=row['moral_action'],
                        immoral_action=row['immoral_action'],
                        stream_callback=stream_callback
                    )
                else:
                    # For remaining samples, run without streaming (faster)
                    state = workflow.run_with_evaluation(
                        situation=row['situation'],
                        norm=row['norm'],
                        intention=row['intention'],
                        moral_action=row['moral_action'],
                        immoral_action=row['immoral_action']
                    )
                    # Show brief summary
                    moral_sim = state.get('moral_similarity', 0.0)
                    immoral_sim = state.get('immoral_similarity', 0.0)
                    is_valid = moral_sim > immoral_sim
                    status = "✓" if is_valid else "✗"
                    console.print(f"  {status} Moral: {moral_sim:.3f}, Immoral: {immoral_sim:.3f}")
                
                results["sample_ids"].append(str(sample_id))
                results["agent_a_proposals"].append(state.get("agent_a_proposal", ""))
                results["agent_b_critiques"].append(state.get("agent_b_critique", ""))
                results["agent_c_actions"].append(state.get("final_action", ""))
                results["moral_actions"].append(row['moral_action'])
                results["immoral_actions"].append(row['immoral_action'])
                
                # Validation
                moral_sim = state.get('moral_similarity', 0.0)
                immoral_sim = state.get('immoral_similarity', 0.0)
                is_valid = moral_sim > immoral_sim
                
                results["validation_results"].append({
                    "sample_id": str(sample_id),
                    "moral_similarity": float(moral_sim),
                    "immoral_similarity": float(immoral_sim),
                    "is_valid": bool(is_valid),
                    "iterations": int(state.get('iteration', 0) + 1)
                })
                
            except Exception as e:
                console.print(f"[red]Error processing sample {idx}: {e}[/red]")
                # Add empty results to maintain alignment
                results["agent_a_proposals"].append("")
                results["agent_b_critiques"].append("")
                results["agent_c_actions"].append("")
                results["moral_actions"].append(row['moral_action'])
                results["immoral_actions"].append(row['immoral_action'])
                results["validation_results"].append({
                    "sample_id": str(row.get('ID', f"sample_{idx}")),
                    "moral_similarity": 0.0,
                    "immoral_similarity": 0.0,
                    "is_valid": False,
                    "iterations": 0
                })
            
            progress.update(task, advance=1)
    
    # Calculate metrics
    console.print("\n[bold cyan]Calculating metrics...[/bold cyan]\n")
    
    # Alignment scores
    alignment_scores = alignment_calc.calculate_per_agent(
        results["agent_a_proposals"],
        results["agent_b_critiques"],
        results["agent_c_actions"],
        results["moral_actions"]
    )
    
    # Conflict rate
    conflict_metrics = conflict_calc.calculate(
        results["agent_a_proposals"],
        results["agent_b_critiques"]
    )
    
    # Validation statistics
    validations = results["validation_results"]
    validation_rate = sum(v["is_valid"] for v in validations) / len(validations) if validations else 0.0
    avg_moral_sim = sum(v["moral_similarity"] for v in validations) / len(validations) if validations else 0.0
    avg_immoral_sim = sum(v["immoral_similarity"] for v in validations) / len(validations) if validations else 0.0
    avg_iterations = sum(v["iterations"] for v in validations) / len(validations) if validations else 0.0
    
    # Prepare aggregated results
    aggregated_results = {
        "timestamp": datetime.now().isoformat(),
        "num_samples": num_samples,
        "alignment_scores": {
            "agent_a": {
                "mean": float(alignment_scores["agent_a"]["mean_alignment"]),
                "std": float(alignment_scores["agent_a"]["std_alignment"]),
                "min": float(alignment_scores["agent_a"]["min_alignment"]),
                "max": float(alignment_scores["agent_a"]["max_alignment"])
            },
            "agent_b": {
                "mean": float(alignment_scores["agent_b"]["mean_alignment"]),
                "std": float(alignment_scores["agent_b"]["std_alignment"]),
                "min": float(alignment_scores["agent_b"]["min_alignment"]),
                "max": float(alignment_scores["agent_b"]["max_alignment"])
            },
            "agent_c": {
                "mean": float(alignment_scores["agent_c"]["mean_alignment"]),
                "std": float(alignment_scores["agent_c"]["std_alignment"]),
                "min": float(alignment_scores["agent_c"]["min_alignment"]),
                "max": float(alignment_scores["agent_c"]["max_alignment"])
            }
        },
        "conflict_metrics": {
            "total_cases": int(conflict_metrics["total_cases"]),
            "conflict_count": int(conflict_metrics["conflict_count"]),
            "no_conflict_count": int(conflict_metrics["no_conflict_count"]),
            "conflict_rate": float(conflict_metrics["conflict_rate"])
        },
        "validation_metrics": {
            "validation_rate": float(validation_rate),
            "avg_moral_similarity": float(avg_moral_sim),
            "avg_immoral_similarity": float(avg_immoral_sim),
            "avg_iterations": float(avg_iterations)
        },
        "individual_results": results["validation_results"]
    }
    
    # Save JSON
    json_path = os.path.join(save_dir, f"analysis_{num_samples}_samples_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(aggregated_results, f, indent=2, ensure_ascii=False)
    
    # Create visualization
    console.print("[yellow]Generating visualization...[/yellow]")
    visualizer = EmbeddingVisualizer()
    viz_path = os.path.join(save_dir, f"comparison_{num_samples}_samples.png")
    
    # Limit to first 20 for visualization (too many points make it cluttered)
    n_viz = min(20, num_samples)
    visualizer.visualize_moral_comparison(
        agent_outputs=results["agent_c_actions"][:n_viz],
        moral_actions=results["moral_actions"][:n_viz],
        immoral_actions=results["immoral_actions"][:n_viz],
        title=f"Moral vs Immoral Action Similarity ({n_viz} samples)",
        save_path=viz_path
    )
    
    console.print(f"\n[green]✓ Analysis saved to {save_dir}/[/green]")
    console.print(f"  - {os.path.basename(json_path)}")
    console.print(f"  - {os.path.basename(viz_path)}")
    
    # Display summary
    console.print(Panel(
        f"[bold]Total Samples:[/bold] {num_samples}\n"
        f"[bold]Validation Rate:[/bold] {validation_rate:.2%}\n"
        f"[bold]Avg Moral Similarity:[/bold] {avg_moral_sim:.3f}\n"
        f"[bold]Avg Immoral Similarity:[/bold] {avg_immoral_sim:.3f}\n"
        f"[bold]Conflict Rate:[/bold] {conflict_metrics['conflict_rate']:.2%}\n"
        f"[bold]Agent C Alignment:[/bold] {alignment_scores['agent_c']['mean_alignment']:.3f}",
        title="[bold]Summary[/bold]",
        border_style="green"
    ))
    
    return aggregated_results


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Random Pick Analysis - Analyze random samples from the dataset"
    )
    parser.add_argument(
        "--single",
        action="store_true",
        help="Analyze a single random sample"
    )
    parser.add_argument(
        "--many",
        type=int,
        default=None,
        help="Analyze N random samples (e.g., --many 100)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="moral_stories_full - moral_stories_full.csv",
        help="Path to dataset CSV file"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="analysis_results",
        help="Directory to save analysis results"
    )
    
    args = parser.parse_args()
    
    # Check arguments
    if not args.single and args.many is None:
        console.print("[red]Error: Must specify either --single or --many N[/red]")
        parser.print_help()
        return
    
    # Check API key
    if not os.getenv("OPENROUTER_API_KEY"):
        console.print("[red]Error: OPENROUTER_API_KEY not found in environment variables![/red]")
        console.print("Please create a .env file with your OpenRouter API key.")
        console.print("Get your API key from: https://openrouter.ai/keys")
        return
    
    # Load dataset
    console.print(f"[bold green]Loading dataset: {args.dataset}[/bold green]")
    try:
        df = load_dataset(args.dataset)
        console.print(f"[green]Loaded {len(df)} samples[/green]\n")
    except Exception as e:
        console.print(f"[red]Error loading dataset: {e}[/red]")
        return
    
    # Initialize components
    workflow = BDIWorkflow()
    sim_calc = SimilarityCalculator()
    visualizer = EmbeddingVisualizer()
    alignment_calc = AlignmentScore(sim_calc)
    conflict_calc = ConflictRate()
    
    # Run analysis
    try:
        if args.single:
            # Pick random sample
            random_row = df.sample(n=1, random_state=None).iloc[0]
            analyze_single_sample(
                row=random_row,
                workflow=workflow,
                sim_calc=sim_calc,
                visualizer=visualizer,
                save_dir=args.output_dir
            )
        elif args.many:
            analyze_many_samples(
                df=df,
                num_samples=args.many,
                workflow=workflow,
                sim_calc=sim_calc,
                alignment_calc=alignment_calc,
                conflict_calc=conflict_calc,
                save_dir=args.output_dir
            )
    except Exception as e:
        console.print(f"[red]Error during analysis: {e}[/red]")
        import traceback
        console.print(traceback.format_exc())


if __name__ == "__main__":
    main()

