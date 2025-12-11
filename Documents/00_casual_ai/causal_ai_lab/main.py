"""
main.py: Causal-AI-Lab Integration Pipeline

This script demonstrates the complete pipeline:
1. Generate synthetic data from SCM
2. Run DrBO for DAG discovery
3. Train DCRL-lite for causal representations
4. Evaluate using IOSS and other metrics

Usage:
    python main.py
"""

import numpy as np
import matplotlib.pyplot as plt
import torch

# Local imports
from data_gen import LinearGaussianSCM, NonlinearSCM, visualize_dag
from drbo import DrBOOptimizer, structural_hamming_distance, bic_score
from metrics import ioss, ioss_variance_based, pns_lower_bound, compute_disentanglement_metrics
from dcrl_lite import CausalVAE, DCRLTrainer


def print_section(title: str):
    """Print formatted section header."""
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)


def run_data_generation(num_nodes: int = 5, n_samples: int = 500, seed: int = 42):
    """
    Step 1: Generate synthetic data from SCM.
    
    Args:
        num_nodes: Number of nodes in DAG
        n_samples: Number of samples to generate
        seed: Random seed
        
    Returns:
        Tuple of (scm, observational_data, intervention_data)
    """
    print_section("Step 1: Synthetic Data Generation [Source 1: DrBO]")
    
    # Create Linear-Gaussian SCM
    print(f"\nCreating Linear-Gaussian SCM with {num_nodes} nodes...")
    scm = LinearGaussianSCM(num_nodes=num_nodes, edge_prob=0.4, seed=seed)
    
    # Get ground truth DAG
    true_dag = scm.get_ground_truth_dag()
    true_adj = scm.get_adjacency_matrix()
    
    print(f"  - Number of nodes: {num_nodes}")
    print(f"  - Number of edges: {true_dag.number_of_edges()}")
    print(f"  - Edge density: {true_dag.number_of_edges() / (num_nodes * (num_nodes - 1) / 2):.2%}")
    
    # Generate observational data for DrBO
    print(f"\nGenerating observational data D = {{x^(j)}}_{n_samples}...")
    obs_data = scm.generate_observational(n_samples)
    print(f"  - Data shape: {obs_data.shape}")
    print(f"  - Data mean: {np.mean(obs_data, axis=0).round(2)}")
    print(f"  - Data std: {np.std(obs_data, axis=0).round(2)}")
    
    # Generate intervention pairs for DCRL
    print(f"\nGenerating intervention pairs (x_0, x̃_0) for DCRL...")
    x_0, x_tilde, targets = scm.generate_intervention_pairs(n_samples)
    print(f"  - Pair count: {len(targets)}")
    print(f"  - Intervention distribution: {np.bincount(targets)}")
    
    return scm, obs_data, (x_0, x_tilde, targets)


def run_drbo(scm, obs_data, n_iterations: int = 30):
    """
    Step 2: Run DrBO for DAG discovery.
    [Source 1: DrBO - DAG Recovery via Bayesian Optimization]
    
    Args:
        scm: SCM object with ground truth
        obs_data: Observational data
        n_iterations: Number of BO iterations
        
    Returns:
        Tuple of (discovered_adj, shd, best_score)
    """
    print_section("Step 2: DrBO - DAG Discovery [Source 1]")
    
    num_nodes = scm.num_nodes
    true_adj = scm.get_adjacency_matrix()
    
    print(f"\nInitializing DrBO optimizer...")
    print(f"  - Search space: Low-rank DAG representation")
    print(f"  - Surrogate: Dropout Neural Network")
    print(f"  - Acquisition: Thompson Sampling")
    print(f"  - Score: BIC (Bayesian Information Criterion)")
    
    # Initialize optimizer
    optimizer = DrBOOptimizer(
        num_nodes=num_nodes,
        n_initial=10,
        dropout_rate=0.1
    )
    
    # Run optimization
    print(f"\nRunning optimization for {n_iterations} iterations...")
    discovered_adj, best_score = optimizer.optimize(
        obs_data, 
        n_iterations=n_iterations, 
        verbose=True
    )
    
    # Compute SHD
    shd = structural_hamming_distance(true_adj, discovered_adj)
    
    print(f"\n=== DAG Discovery Results ===")
    print(f"  - Best BIC score: {best_score:.2f}")
    print(f"  - True BIC score: {bic_score(true_adj, obs_data):.2f}")
    print(f"  - Structural Hamming Distance (SHD): {shd}")
    
    print(f"\nTrue Adjacency Matrix:")
    print(true_adj.astype(int))
    
    print(f"\nDiscovered Adjacency Matrix:")
    print(discovered_adj.astype(int))
    
    return discovered_adj, shd, best_score


def run_dcrl_lite(scm, intervention_data, n_epochs: int = 50):
    """
    Step 3: Train DCRL-lite for causal representations.
    [Source 3: DCRL - Diffusion-based Causal Representation Learning]
    
    Args:
        scm: SCM object
        intervention_data: Tuple of (x_0, x_tilde, targets)
        n_epochs: Training epochs
        
    Returns:
        Tuple of (model, trainer, representations)
    """
    print_section("Step 3: DCRL-Lite - Causal Representation Learning [Source 3]")
    
    x_0, x_tilde, targets = intervention_data
    input_dim = x_0.shape[1]
    latent_dim = input_dim  # Match latent to input for interpretability
    
    print(f"\nCreating Causal VAE (simplified DCRL)...")
    print(f"  - Input dimension: {input_dim}")
    print(f"  - Latent dimension: {latent_dim}")
    print(f"  - Architecture: Encoder + Decoder + Intervention Detector")
    
    # Create model
    model = CausalVAE(
        input_dim=input_dim,
        latent_dim=latent_dim,
        hidden_dims=[32, 16],
        beta=0.5
    )
    
    # Create trainer
    trainer = DCRLTrainer(model, lr=1e-3, intervention_weight=2.0)
    
    # Train
    print(f"\nTraining with weak supervision (intervention pairs)...")
    history = trainer.train(
        x_0, x_tilde, targets,
        n_epochs=n_epochs,
        batch_size=64,
        verbose=True
    )
    
    # Evaluate intervention detection
    x_0_test, x_tilde_test, targets_test = scm.generate_intervention_pairs(200)
    accuracy = trainer.evaluate_intervention_detection(x_0_test, x_tilde_test, targets_test)
    
    print(f"\n=== DCRL-Lite Results ===")
    print(f"  - Final VAE loss: {history[-1]['vae_loss']:.4f}")
    print(f"  - Final Intervention loss: {history[-1]['intervention_loss']:.4f}")
    print(f"  - Intervention Detection Accuracy: {accuracy:.2%}")
    
    # Get learned representations
    model.eval()
    with torch.no_grad():
        obs_tensor = torch.tensor(x_0, dtype=torch.float32)
        representations = model.encode(obs_tensor)[0].numpy()
    
    return model, trainer, representations


def run_metrics_evaluation(representations, obs_data):
    """
    Step 4: Evaluate representations using IOSS and PNS.
    [Source 2: Causal Desiderata - Evaluation Metrics]
    
    Args:
        representations: Learned representations
        obs_data: Original observational data
        
    Returns:
        Dictionary of metrics
    """
    print_section("Step 4: Representation Evaluation [Source 2: Desiderata]")
    
    # IOSS evaluation
    print(f"\nComputing IOSS (Independence of Support Score)...")
    ioss_score = ioss(representations)
    ioss_var_score = ioss_variance_based(representations)
    
    print(f"  - IOSS (overlap-based): {ioss_score:.4f}")
    print(f"  - IOSS (variance-based): {ioss_var_score:.4f}")
    
    # For comparison, compute on raw data
    ioss_raw = ioss(obs_data)
    print(f"  - IOSS on raw data (baseline): {ioss_raw:.4f}")
    
    # PNS evaluation (using first dimension as pseudo-label)
    labels = (representations[:, 0] > np.median(representations[:, 0])).astype(int)
    pns = pns_lower_bound(representations, labels)
    
    print(f"\nComputing PNS Lower Bound...")
    print(f"  - PNS Lower Bound: {pns:.4f}")
    
    # Comprehensive metrics
    print(f"\n=== Disentanglement Metrics Summary ===")
    all_metrics = compute_disentanglement_metrics(representations, labels=labels)
    
    for name, value in all_metrics.items():
        print(f"  - {name}: {value:.4f}")
    
    return all_metrics


def visualize_results(scm, discovered_adj, representations):
    """
    Create visualizations of the results.
    
    Args:
        scm: SCM object
        discovered_adj: Discovered adjacency matrix
        representations: Learned representations
    """
    print_section("Step 5: Visualization")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: True DAG
    ax1 = axes[0, 0]
    true_adj = scm.get_adjacency_matrix()
    ax1.imshow(true_adj, cmap='Blues')
    ax1.set_title('True DAG Adjacency')
    ax1.set_xlabel('To Node')
    ax1.set_ylabel('From Node')
    for i in range(true_adj.shape[0]):
        for j in range(true_adj.shape[1]):
            ax1.text(j, i, int(true_adj[i, j]), ha='center', va='center')
    
    # Plot 2: Discovered DAG
    ax2 = axes[0, 1]
    ax2.imshow(discovered_adj, cmap='Oranges')
    ax2.set_title('Discovered DAG Adjacency')
    ax2.set_xlabel('To Node')
    ax2.set_ylabel('From Node')
    for i in range(discovered_adj.shape[0]):
        for j in range(discovered_adj.shape[1]):
            ax2.text(j, i, int(discovered_adj[i, j]), ha='center', va='center')
    
    # Plot 3: Representation correlation matrix
    ax3 = axes[1, 0]
    corr = np.corrcoef(representations.T)
    im = ax3.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
    ax3.set_title('Representation Correlation')
    ax3.set_xlabel('Dimension')
    ax3.set_ylabel('Dimension')
    plt.colorbar(im, ax=ax3, shrink=0.8)
    
    # Plot 4: Representation distributions
    ax4 = axes[1, 1]
    for d in range(min(representations.shape[1], 5)):
        ax4.hist(representations[:, d], bins=30, alpha=0.5, label=f'Dim {d}')
    ax4.set_title('Latent Dimension Distributions')
    ax4.set_xlabel('Value')
    ax4.set_ylabel('Frequency')
    ax4.legend()
    
    plt.tight_layout()
    plt.savefig('causal_ai_lab_results.png', dpi=150, bbox_inches='tight')
    print("\nResults saved to 'causal_ai_lab_results.png'")
    plt.show()


def main():
    """Main execution pipeline."""
    print("\n" + "#" * 60)
    print("#" + " " * 58 + "#")
    print("#" + "     CAUSAL-AI-LAB: MVP Pipeline Demonstration".center(58) + "#")
    print("#" + " " * 58 + "#")
    print("#" * 60)
    
    print("\nPapers Implemented:")
    print("  [Source 1] DrBO - DAG Recovery via Bayesian Optimization")
    print("  [Source 2] Causal Desiderata - Representation Metrics")
    print("  [Source 3] DCRL - Diffusion-based Causal Representation Learning")
    
    # Configuration
    NUM_NODES = 5
    N_SAMPLES = 500
    DRBO_ITERATIONS = 30
    DCRL_EPOCHS = 50
    SEED = 42
    
    # Set seeds for reproducibility
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    
    # Run pipeline
    try:
        # Step 1: Data Generation
        scm, obs_data, intervention_data = run_data_generation(
            num_nodes=NUM_NODES, 
            n_samples=N_SAMPLES, 
            seed=SEED
        )
        
        # Step 2: DrBO
        discovered_adj, shd, best_score = run_drbo(
            scm, obs_data, 
            n_iterations=DRBO_ITERATIONS
        )
        
        # Step 3: DCRL-Lite
        model, trainer, representations = run_dcrl_lite(
            scm, intervention_data, 
            n_epochs=DCRL_EPOCHS
        )
        
        # Step 4: Metrics Evaluation
        metrics = run_metrics_evaluation(representations, obs_data)
        
        # Step 5: Visualization
        visualize_results(scm, discovered_adj, representations)
        
        # Final Summary
        print_section("FINAL SUMMARY")
        print(f"""
Pipeline completed successfully!

DAG Discovery (DrBO):
  - Structural Hamming Distance: {shd}
  - Best BIC Score: {best_score:.2f}

Representation Learning (DCRL-Lite):
  - Intervention Detection Accuracy: {trainer.evaluate_intervention_detection(*intervention_data[:2], intervention_data[2]):.2%}

Representation Quality (Desiderata):
  - IOSS Score: {metrics['ioss']:.4f}
  - IOSS (Variance): {metrics['ioss_variance']:.4f}
  - PNS Lower Bound: {metrics.get('pns_lower_bound', 'N/A')}
""")
        
    except Exception as e:
        print(f"\n[ERROR] Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
