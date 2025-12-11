"""
data_gen.py: SCM-based Synthetic Data Generator

This module generates synthetic data based on Structural Causal Models (SCM)
for experimenting with causal discovery and representation learning algorithms.

Supports:
- Linear-Gaussian SCM (for DrBO experiments)
- Non-linear SCM with MLP-based mechanisms
- Observational data generation
- Intervention pair generation (for DCRL experiments)
"""

import numpy as np
import networkx as nx
from typing import Tuple, Optional, List, Dict, Any
import torch
import torch.nn as nn


class BaseSCM:
    """Base class for Structural Causal Models."""
    
    def __init__(self, num_nodes: int, edge_prob: float = 0.3, seed: Optional[int] = None):
        """
        Initialize the SCM.
        
        Args:
            num_nodes: Number of variables in the SCM
            edge_prob: Probability of edge existence in random DAG
            seed: Random seed for reproducibility
        """
        self.num_nodes = num_nodes
        self.edge_prob = edge_prob
        self.seed = seed
        
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)
        
        # Generate random DAG adjacency matrix
        self.adjacency_matrix = self._generate_random_dag()
        self.dag = self._adjacency_to_networkx()
        
        # Store topological order for data generation
        self.topo_order = list(nx.topological_sort(self.dag))
        
        # Store latent variable metadata
        self.latent_info: Dict[str, Any] = {
            'noise_std': np.random.uniform(0.5, 1.5, num_nodes),
            'node_names': [f'X{i}' for i in range(num_nodes)]
        }
    
    def _generate_random_dag(self) -> np.ndarray:
        """
        Generate a random DAG adjacency matrix using lower triangular structure.
        
        Returns:
            Adjacency matrix A where A[i,j]=1 means edge i->j
        """
        # Use lower triangular to ensure acyclicity
        adj = np.zeros((self.num_nodes, self.num_nodes))
        for i in range(self.num_nodes):
            for j in range(i + 1, self.num_nodes):
                if np.random.random() < self.edge_prob:
                    adj[i, j] = 1
        
        # Random permutation to shuffle node ordering
        perm = np.random.permutation(self.num_nodes)
        adj = adj[perm][:, perm]
        
        return adj
    
    def _adjacency_to_networkx(self) -> nx.DiGraph:
        """Convert adjacency matrix to NetworkX DiGraph."""
        G = nx.DiGraph()
        G.add_nodes_from(range(self.num_nodes))
        for i in range(self.num_nodes):
            for j in range(self.num_nodes):
                if self.adjacency_matrix[i, j] != 0:
                    G.add_edge(i, j, weight=self.adjacency_matrix[i, j])
        return G
    
    def get_ground_truth_dag(self) -> nx.DiGraph:
        """
        Return the ground truth DAG.
        
        Returns:
            NetworkX DiGraph representing the true causal structure
        """
        return self.dag.copy()
    
    def get_adjacency_matrix(self) -> np.ndarray:
        """Return the adjacency matrix of the DAG."""
        return self.adjacency_matrix.copy()
    
    def generate_observational(self, n_samples: int) -> np.ndarray:
        """
        Generate observational data.
        [Source 1: DrBO - Observational data D = {x^(j)}_{j=1}^n]
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            Data matrix of shape (n_samples, num_nodes)
        """
        raise NotImplementedError("Subclasses must implement this method")
    
    def generate_intervention_pairs(
        self, 
        n_samples: int, 
        intervention_node: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate intervention pairs (x_0, x̃_0) for DCRL weak supervision.
        [Source 3: DCRL - Weak supervision with intervention pairs]
        
        Args:
            n_samples: Number of pairs to generate
            intervention_node: Which node to intervene on (random if None)
            
        Returns:
            Tuple of (x_0, x̃_0, intervention_targets) where intervention_targets
            indicates which variable was intervened for each sample
        """
        raise NotImplementedError("Subclasses must implement this method")


class LinearGaussianSCM(BaseSCM):
    """
    Linear-Gaussian Structural Causal Model.
    
    X_j = sum_i(W_ij * X_i) + noise_j
    where W is the weighted adjacency matrix and noise is Gaussian.
    """
    
    def __init__(
        self, 
        num_nodes: int, 
        edge_prob: float = 0.3,
        weight_range: Tuple[float, float] = (0.5, 2.0),
        seed: Optional[int] = None
    ):
        """
        Initialize Linear-Gaussian SCM.
        
        Args:
            num_nodes: Number of variables
            edge_prob: Probability of edge existence
            weight_range: Range for edge weights (uniform distribution)
            seed: Random seed
        """
        super().__init__(num_nodes, edge_prob, seed)
        self.weight_range = weight_range
        
        # Generate edge weights
        self.weight_matrix = self._generate_weights()
    
    def _generate_weights(self) -> np.ndarray:
        """Generate random weights for existing edges."""
        weights = np.zeros_like(self.adjacency_matrix)
        mask = self.adjacency_matrix != 0
        
        # Random weights with random signs
        weight_magnitudes = np.random.uniform(
            self.weight_range[0], 
            self.weight_range[1], 
            size=mask.sum()
        )
        signs = np.random.choice([-1, 1], size=mask.sum())
        weights[mask] = weight_magnitudes * signs
        
        return weights
    
    def generate_observational(self, n_samples: int) -> np.ndarray:
        """
        Generate observational data from Linear-Gaussian SCM.
        [Source 1: DrBO - Observational data generation]
        
        Args:
            n_samples: Number of samples
            
        Returns:
            Data matrix (n_samples, num_nodes)
        """
        data = np.zeros((n_samples, self.num_nodes))
        
        for node in self.topo_order:
            # Get parent contributions
            parents = list(self.dag.predecessors(node))
            
            if len(parents) == 0:
                # Root node: just noise
                data[:, node] = np.random.randn(n_samples) * self.latent_info['noise_std'][node]
            else:
                # Linear combination of parents + noise
                parent_contribution = data[:, parents] @ self.weight_matrix[parents, node]
                noise = np.random.randn(n_samples) * self.latent_info['noise_std'][node]
                data[:, node] = parent_contribution + noise
        
        return data
    
    def generate_intervention_pairs(
        self, 
        n_samples: int, 
        intervention_node: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate intervention pairs for DCRL-style weak supervision.
        [Source 3: DCRL - Paired data (x_0, x̃_0) for weak supervision]
        
        Args:
            n_samples: Number of pairs
            intervention_node: Node to intervene (random if None)
            
        Returns:
            (x_0, x̃_0, intervention_targets)
        """
        # Generate baseline observational data
        x_0 = self.generate_observational(n_samples)
        
        # Determine intervention targets
        if intervention_node is not None:
            intervention_targets = np.full(n_samples, intervention_node)
        else:
            intervention_targets = np.random.randint(0, self.num_nodes, n_samples)
        
        # Generate intervened data
        x_tilde = x_0.copy()
        
        for i in range(n_samples):
            target = intervention_targets[i]
            
            # Do-intervention: set target to new random value
            intervention_value = np.random.randn() * 2
            x_tilde[i, target] = intervention_value
            
            # Propagate effects to descendants
            descendants = nx.descendants(self.dag, target)
            desc_order = [n for n in self.topo_order if n in descendants]
            
            for node in desc_order:
                parents = list(self.dag.predecessors(node))
                parent_contribution = x_tilde[i, parents] @ self.weight_matrix[parents, node]
                noise = np.random.randn() * self.latent_info['noise_std'][node]
                x_tilde[i, node] = parent_contribution + noise
        
        return x_0, x_tilde, intervention_targets


class NonlinearSCM(BaseSCM):
    """
    Non-linear Structural Causal Model using MLP mechanisms.
    
    X_j = f_j(Parents(X_j)) + noise_j
    where f_j is a small neural network.
    """
    
    def __init__(
        self, 
        num_nodes: int, 
        edge_prob: float = 0.3,
        hidden_dim: int = 16,
        seed: Optional[int] = None
    ):
        """
        Initialize Non-linear SCM.
        
        Args:
            num_nodes: Number of variables
            edge_prob: Edge probability
            hidden_dim: Hidden dimension for MLP mechanisms
            seed: Random seed
        """
        super().__init__(num_nodes, edge_prob, seed)
        self.hidden_dim = hidden_dim
        
        # Create MLP mechanisms for each node
        self.mechanisms = self._create_mechanisms()
    
    def _create_mechanisms(self) -> Dict[int, Optional[nn.Module]]:
        """Create MLP mechanisms for nodes with parents."""
        mechanisms = {}
        
        for node in range(self.num_nodes):
            parents = list(self.dag.predecessors(node))
            
            if len(parents) == 0:
                mechanisms[node] = None
            else:
                # Simple MLP: input_dim -> hidden -> 1
                mlp = nn.Sequential(
                    nn.Linear(len(parents), self.hidden_dim),
                    nn.Tanh(),
                    nn.Linear(self.hidden_dim, 1)
                )
                # Initialize with reasonable weights
                for layer in mlp:
                    if isinstance(layer, nn.Linear):
                        nn.init.xavier_normal_(layer.weight)
                        nn.init.zeros_(layer.bias)
                mechanisms[node] = mlp
        
        return mechanisms
    
    def generate_observational(self, n_samples: int) -> np.ndarray:
        """
        Generate observational data from Non-linear SCM.
        
        Args:
            n_samples: Number of samples
            
        Returns:
            Data matrix (n_samples, num_nodes)
        """
        data = np.zeros((n_samples, self.num_nodes))
        
        with torch.no_grad():
            for node in self.topo_order:
                parents = list(self.dag.predecessors(node))
                noise = np.random.randn(n_samples) * self.latent_info['noise_std'][node]
                
                if len(parents) == 0:
                    data[:, node] = noise
                else:
                    parent_data = torch.tensor(data[:, parents], dtype=torch.float32)
                    mechanism_output = self.mechanisms[node](parent_data).numpy().flatten()
                    data[:, node] = mechanism_output + noise
        
        return data
    
    def generate_intervention_pairs(
        self, 
        n_samples: int, 
        intervention_node: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate intervention pairs for non-linear SCM.
        [Source 3: DCRL - Intervention pairs with non-linear mechanisms]
        
        Args:
            n_samples: Number of pairs
            intervention_node: Node to intervene
            
        Returns:
            (x_0, x̃_0, intervention_targets)
        """
        x_0 = self.generate_observational(n_samples)
        
        if intervention_node is not None:
            intervention_targets = np.full(n_samples, intervention_node)
        else:
            intervention_targets = np.random.randint(0, self.num_nodes, n_samples)
        
        x_tilde = x_0.copy()
        
        with torch.no_grad():
            for i in range(n_samples):
                target = intervention_targets[i]
                
                # Intervention
                x_tilde[i, target] = np.random.randn() * 2
                
                # Propagate to descendants
                descendants = nx.descendants(self.dag, target)
                desc_order = [n for n in self.topo_order if n in descendants]
                
                for node in desc_order:
                    parents = list(self.dag.predecessors(node))
                    parent_data = torch.tensor(
                        x_tilde[i, parents].reshape(1, -1), 
                        dtype=torch.float32
                    )
                    output = self.mechanisms[node](parent_data).numpy().flatten()[0]
                    noise = np.random.randn() * self.latent_info['noise_std'][node]
                    x_tilde[i, node] = output + noise
        
        return x_0, x_tilde, intervention_targets


def visualize_dag(dag: nx.DiGraph, title: str = "DAG", save_path: Optional[str] = None):
    """
    Visualize a DAG using matplotlib.
    
    Args:
        dag: NetworkX DiGraph
        title: Plot title
        save_path: Path to save figure (optional)
    """
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Use spring layout
    pos = nx.spring_layout(dag, seed=42)
    
    # Draw the graph
    nx.draw(
        dag, pos, ax=ax,
        with_labels=True,
        node_color='lightblue',
        node_size=500,
        font_size=12,
        font_weight='bold',
        arrows=True,
        arrowsize=20,
        edge_color='gray'
    )
    
    ax.set_title(title)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


if __name__ == "__main__":
    # Demo usage
    print("=== Linear-Gaussian SCM Demo ===")
    scm = LinearGaussianSCM(num_nodes=5, edge_prob=0.4, seed=42)
    
    print(f"Number of nodes: {scm.num_nodes}")
    print(f"Number of edges: {scm.dag.number_of_edges()}")
    print(f"Adjacency matrix:\n{scm.get_adjacency_matrix()}")
    
    # Generate observational data
    obs_data = scm.generate_observational(100)
    print(f"\nObservational data shape: {obs_data.shape}")
    print(f"Data sample:\n{obs_data[:3]}")
    
    # Generate intervention pairs
    x0, x_tilde, targets = scm.generate_intervention_pairs(10)
    print(f"\nIntervention pairs shape: {x0.shape}, {x_tilde.shape}")
    print(f"Intervention targets: {targets}")
    
    print("\n=== Non-linear SCM Demo ===")
    nl_scm = NonlinearSCM(num_nodes=4, edge_prob=0.5, seed=123)
    nl_data = nl_scm.generate_observational(50)
    print(f"Non-linear data shape: {nl_data.shape}")
