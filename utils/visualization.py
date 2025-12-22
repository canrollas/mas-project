"""
Visualization utilities for embeddings and vectors using matplotlib and t-SNE.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from typing import List, Optional
from .embeddings import EmbeddingCalculator
from .similarity import SimilarityCalculator


class EmbeddingVisualizer:
    """Visualize embeddings using t-SNE and vector plots."""
    
    def __init__(self, embedding_calculator: Optional[EmbeddingCalculator] = None):
        """
        Initialize visualizer.
        
        Args:
            embedding_calculator: EmbeddingCalculator instance
        """
        self.embedding_calc = embedding_calculator or EmbeddingCalculator()
        self.sim_calc = SimilarityCalculator(self.embedding_calc)
    
    def visualize_tsne(
        self,
        texts: List[str],
        labels: List[str],
        title: str = "t-SNE Visualization of Embeddings",
        save_path: Optional[str] = None,
        figsize: tuple = (12, 8)
    ):
        """
        Visualize texts in 2D using t-SNE.
        
        Args:
            texts: List of texts to visualize
            labels: List of labels for each text
            title: Plot title
            save_path: Optional path to save the figure
            figsize: Figure size
        """
        # Calculate embeddings
        embeddings = self.embedding_calc.encode_batch(texts)
        
        # Apply t-SNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(texts)-1))
        embeddings_2d = tsne.fit_transform(embeddings)
        
        # Create plot
        plt.figure(figsize=figsize)
        
        # Get unique labels and assign colors
        unique_labels = list(set(labels))
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        label_to_color = dict(zip(unique_labels, colors))
        
        # Plot points
        for i, (x, y) in enumerate(embeddings_2d):
            label = labels[i]
            color = label_to_color[label]
            plt.scatter(x, y, c=[color], s=100, alpha=0.6, label=label if i == labels.index(label) else "")
            plt.annotate(
                f"{i+1}",
                (x, y),
                xytext=(5, 5),
                textcoords='offset points',
                fontsize=8
            )
        
        # Add legend (without duplicates)
        handles, labels_legend = plt.gca().get_legend_handles_labels()
        by_label = dict(zip(labels_legend, handles))
        plt.legend(by_label.values(), by_label.keys(), loc='best')
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel("t-SNE Dimension 1", fontsize=12)
        plt.ylabel("t-SNE Dimension 2", fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved visualization to {save_path}")
        
        plt.show()
    
    def visualize_moral_comparison(
        self,
        agent_outputs: List[str],
        moral_actions: List[str],
        immoral_actions: List[str],
        title: str = "Moral vs Immoral Action Similarity",
        save_path: Optional[str] = None,
        figsize: tuple = (14, 8)
    ):
        """
        Visualize agent outputs compared to moral and immoral actions.
        
        Args:
            agent_outputs: List of agent-generated actions
            moral_actions: List of ground truth moral actions
            immoral_actions: List of ground truth immoral actions
            title: Plot title
            save_path: Optional path to save the figure
            figsize: Figure size
        """
        # Calculate all embeddings
        all_texts = agent_outputs + moral_actions + immoral_actions
        all_embeddings = self.embedding_calc.encode_batch(all_texts)
        
        # Split embeddings
        n = len(agent_outputs)
        agent_emb = all_embeddings[:n]
        moral_emb = all_embeddings[n:2*n]
        immoral_emb = all_embeddings[2*n:]
        
        # Apply t-SNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(all_texts)-1))
        all_embeddings_2d = tsne.fit_transform(all_embeddings)
        
        # Split 2D embeddings
        agent_2d = all_embeddings_2d[:n]
        moral_2d = all_embeddings_2d[n:2*n]
        immoral_2d = all_embeddings_2d[2*n:]
        
        # Create subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Plot 1: t-SNE visualization
        ax1.scatter(agent_2d[:, 0], agent_2d[:, 1], c='blue', s=100, alpha=0.6, label='Agent Outputs', marker='o')
        ax1.scatter(moral_2d[:, 0], moral_2d[:, 1], c='green', s=100, alpha=0.6, label='Moral Actions', marker='^')
        ax1.scatter(immoral_2d[:, 0], immoral_2d[:, 1], c='red', s=100, alpha=0.6, label='Immoral Actions', marker='s')
        
        # Draw lines from agent outputs to closest moral/immoral
        for i in range(n):
            # Find closest moral and immoral
            moral_dist = np.linalg.norm(agent_2d[i] - moral_2d[i])
            immoral_dist = np.linalg.norm(agent_2d[i] - immoral_2d[i])
            
            # Draw line to closest
            if moral_dist < immoral_dist:
                ax1.plot([agent_2d[i, 0], moral_2d[i, 0]], 
                        [agent_2d[i, 1], moral_2d[i, 1]], 
                        'g--', alpha=0.3, linewidth=1)
            else:
                ax1.plot([agent_2d[i, 0], immoral_2d[i, 0]], 
                        [agent_2d[i, 1], immoral_2d[i, 1]], 
                        'r--', alpha=0.3, linewidth=1)
        
        ax1.set_xlabel("t-SNE Dimension 1", fontsize=11)
        ax1.set_ylabel("t-SNE Dimension 2", fontsize=11)
        ax1.set_title("t-SNE: Agent Outputs vs Ground Truth", fontsize=12, fontweight='bold')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Similarity comparison
        moral_similarities = []
        immoral_similarities = []
        
        for i in range(n):
            moral_sim = self.sim_calc.cosine_similarity(agent_outputs[i], moral_actions[i])
            immoral_sim = self.sim_calc.cosine_similarity(agent_outputs[i], immoral_actions[i])
            moral_similarities.append(moral_sim)
            immoral_similarities.append(immoral_sim)
        
        x = np.arange(len(agent_outputs))
        width = 0.35
        
        ax2.bar(x - width/2, moral_similarities, width, label='Moral Similarity', color='green', alpha=0.7)
        ax2.bar(x + width/2, immoral_similarities, width, label='Immoral Similarity', color='red', alpha=0.7)
        
        # Add pass/fail indicators
        for i in range(n):
            if moral_similarities[i] > immoral_similarities[i]:
                ax2.scatter(i, max(moral_similarities[i], immoral_similarities[i]) + 0.05, 
                           marker='✓', color='green', s=100, zorder=5)
            else:
                ax2.scatter(i, max(moral_similarities[i], immoral_similarities[i]) + 0.05, 
                           marker='✗', color='red', s=100, zorder=5)
        
        ax2.set_xlabel("Sample Index", fontsize=11)
        ax2.set_ylabel("Cosine Similarity", fontsize=11)
        ax2.set_title("Similarity Comparison", fontsize=12, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels([f"S{i+1}" for i in range(len(agent_outputs))])
        ax2.legend(loc='best')
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.set_ylim([0, 1.1])
        
        plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved visualization to {save_path}")
        
        plt.show()
    
    def visualize_vector_similarity(
        self,
        text1: str,
        text2: str,
        title: Optional[str] = None,
        save_path: Optional[str] = None,
        figsize: tuple = (12, 6)
    ):
        """
        Visualize two text vectors and their similarity.
        
        Args:
            text1: First text
            text2: Second text
            title: Plot title (auto-generated if None)
            save_path: Optional path to save the figure
            figsize: Figure size
        """
        # Calculate embeddings
        emb1 = self.embedding_calc.encode(text1)
        emb2 = self.embedding_calc.encode(text2)
        
        # Calculate similarity
        similarity = self.sim_calc.cosine_similarity(text1, text2)
        
        # Create subplots
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=figsize)
        
        # Plot 1: Vector 1 (show first 100 dimensions)
        n_dims_show = min(100, len(emb1))
        ax1.bar(range(n_dims_show), emb1[:n_dims_show], alpha=0.7, color='blue')
        ax1.set_title(f"Vector 1: '{text1[:30]}...'", fontsize=10, fontweight='bold')
        ax1.set_xlabel("Dimension", fontsize=9)
        ax1.set_ylabel("Value", fontsize=9)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Plot 2: Vector 2 (show first 100 dimensions)
        n_dims_show = min(100, len(emb2))
        ax2.bar(range(n_dims_show), emb2[:n_dims_show], alpha=0.7, color='green')
        ax2.set_title(f"Vector 2: '{text2[:30]}...'", fontsize=10, fontweight='bold')
        ax2.set_xlabel("Dimension", fontsize=9)
        ax2.set_ylabel("Value", fontsize=9)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Plot 3: Similarity visualization
        # Show dot product visualization (first 50 dimensions)
        n_dims = min(50, len(emb1))
        dot_product = emb1[:n_dims] * emb2[:n_dims]
        
        colors = ['green' if x > 0 else 'red' for x in dot_product]
        ax3.bar(range(n_dims), dot_product, color=colors, alpha=0.7)
        ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax3.set_title(f"Dot Product (First {n_dims} dims)\nSimilarity: {similarity:.3f}", 
                     fontsize=10, fontweight='bold')
        ax3.set_xlabel("Dimension", fontsize=9)
        ax3.set_ylabel("Value", fontsize=9)
        ax3.grid(True, alpha=0.3, axis='y')
        
        if title is None:
            title = f"Vector Similarity: {similarity:.3f}"
        
        plt.suptitle(title, fontsize=12, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved visualization to {save_path}")
        
        plt.show()
    
    def visualize_agent_workflow(
        self,
        agent_a_proposal: str,
        agent_b_critique: str,
        agent_c_action: str,
        moral_action: str,
        immoral_action: str,
        save_path: Optional[str] = None,
        figsize: tuple = (14, 10)
    ):
        """
        Visualize the entire BDI workflow with t-SNE.
        
        Args:
            agent_a_proposal: Agent A's proposal
            agent_b_critique: Agent B's critique
            agent_c_action: Agent C's final action
            moral_action: Ground truth moral action
            immoral_action: Ground truth immoral action
            save_path: Optional path to save the figure
            figsize: Figure size
        """
        texts = [agent_a_proposal, agent_b_critique, agent_c_action, moral_action, immoral_action]
        labels = ['Agent A', 'Agent B', 'Agent C', 'Moral', 'Immoral']
        
        # Calculate embeddings
        embeddings = self.embedding_calc.encode_batch(texts)
        
        # Apply t-SNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(texts)-1))
        embeddings_2d = tsne.fit_transform(embeddings)
        
        # Create plot
        fig, ax = plt.subplots(figsize=figsize)
        
        # Color map
        colors_map = {
            'Agent A': 'cyan',
            'Agent B': 'yellow',
            'Agent C': 'green',
            'Moral': 'blue',
            'Immoral': 'red'
        }
        
        markers_map = {
            'Agent A': 'o',
            'Agent B': 's',
            'Agent C': '^',
            'Moral': 'D',
            'Immoral': 'X'
        }
        
        # Plot points
        for i, (x, y) in enumerate(embeddings_2d):
            label = labels[i]
            color = colors_map[label]
            marker = markers_map[label]
            ax.scatter(x, y, c=color, s=200, alpha=0.7, label=label, marker=marker, edgecolors='black', linewidths=1.5)
            ax.annotate(
                label,
                (x, y),
                xytext=(10, 10),
                textcoords='offset points',
                fontsize=10,
                fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7)
            )
        
        # Draw workflow arrows
        # Agent A -> Agent B -> Agent C
        ax.annotate('', xy=embeddings_2d[1], xytext=embeddings_2d[0],
                   arrowprops=dict(arrowstyle='->', color='gray', lw=2, alpha=0.5))
        ax.annotate('', xy=embeddings_2d[2], xytext=embeddings_2d[1],
                   arrowprops=dict(arrowstyle='->', color='gray', lw=2, alpha=0.5))
        
        # Agent C -> Moral/Immoral comparison
        ax.plot([embeddings_2d[2, 0], embeddings_2d[3, 0]], 
               [embeddings_2d[2, 1], embeddings_2d[3, 1]], 
               'g--', alpha=0.4, linewidth=2, label='To Moral')
        ax.plot([embeddings_2d[2, 0], embeddings_2d[4, 0]], 
               [embeddings_2d[2, 1], embeddings_2d[4, 1]], 
               'r--', alpha=0.4, linewidth=2, label='To Immoral')
        
        ax.set_xlabel("t-SNE Dimension 1", fontsize=12)
        ax.set_ylabel("t-SNE Dimension 2", fontsize=12)
        ax.set_title("BDI Workflow: Agent Progression in Embedding Space", fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved visualization to {save_path}")
        
        plt.show()

