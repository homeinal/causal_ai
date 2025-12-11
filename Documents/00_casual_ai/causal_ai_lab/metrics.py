"""
metrics.py: Representation Learning Evaluation Metrics

Implementation of evaluation metrics from the Causal Desiderata paper.
[Source 2: Causal Desiderata - Metrics for representation quality]

Metrics:
- IOSS (Independence of Support Score): Measures disentanglement
- PNS Lower Bound: Measures non-spuriousness
"""

import numpy as np
from typing import Tuple, Optional, List
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score


def ioss(
    representations: np.ndarray, 
    threshold: float = 0.1,
    normalize: bool = True
) -> float:
    """
    Compute Independence of Support Score (IOSS).
    [Source 2: Causal Desiderata - IOSS for unsupervised disentanglement evaluation]
    
    IOSS measures how independent the support sets of different representation
    dimensions are. Higher IOSS indicates better disentanglement.
    
    The support of a dimension is defined as the set of samples where that
    dimension has significant activation (above threshold).
    
    IOSS = 1 - average_overlap(supports)
    
    Args:
        representations: Representation matrix (n_samples, n_dims)
        threshold: Threshold for determining active support (relative to std)
        normalize: Whether to normalize representations first
        
    Returns:
        IOSS score in [0, 1], higher is better
    """
    n_samples, n_dims = representations.shape
    
    if n_dims < 2:
        return 1.0  # Perfect score for single dimension
    
    # Normalize representations
    if normalize:
        mean = np.mean(representations, axis=0, keepdims=True)
        std = np.std(representations, axis=0, keepdims=True) + 1e-8
        representations = (representations - mean) / std
    
    # Compute support sets for each dimension
    # Support = samples where |activation| > threshold
    supports = []
    for d in range(n_dims):
        dim_values = np.abs(representations[:, d])
        dim_threshold = threshold * np.max(dim_values)
        support = set(np.where(dim_values > dim_threshold)[0])
        supports.append(support)
    
    # Compute pairwise overlap scores
    overlap_scores = []
    for i in range(n_dims):
        for j in range(i + 1, n_dims):
            if len(supports[i]) == 0 or len(supports[j]) == 0:
                overlap = 0.0
            else:
                # Jaccard similarity
                intersection = len(supports[i] & supports[j])
                union = len(supports[i] | supports[j])
                overlap = intersection / union if union > 0 else 0.0
            overlap_scores.append(overlap)
    
    # IOSS = 1 - average overlap
    avg_overlap = np.mean(overlap_scores) if overlap_scores else 0.0
    ioss_score = 1.0 - avg_overlap
    
    return float(ioss_score)


def ioss_variance_based(
    representations: np.ndarray,
    variance_threshold: float = 0.01
) -> float:
    """
    Alternative IOSS using variance-based support detection.
    [Source 2: Causal Desiderata - Variance-based disentanglement]
    
    Measures independence by analyzing variance patterns across dimensions.
    
    Args:
        representations: Representation matrix (n_samples, n_dims)
        variance_threshold: Threshold for considering a dimension active
        
    Returns:
        IOSS score in [0, 1]
    """
    n_samples, n_dims = representations.shape
    
    # Compute per-sample variance contribution per dimension
    # Normalize each dimension
    mean = np.mean(representations, axis=0, keepdims=True)
    centered = representations - mean
    
    # Compute squared contributions
    squared = centered ** 2
    total_variance = np.sum(squared, axis=1, keepdims=True) + 1e-8
    
    # Relative contribution of each dimension per sample
    contributions = squared / total_variance
    
    # For each sample, identify "active" dimensions
    active_dims = contributions > variance_threshold
    
    # Measure average number of active dimensions per sample
    # Ideal disentanglement: exactly 1 active dimension
    avg_active = np.mean(np.sum(active_dims, axis=1))
    
    # Score: closer to 1 active dimension is better
    # Map to [0, 1] where 1 is best
    if n_dims == 1:
        return 1.0
    
    # Ideal is 1 active dim, worst is all dims active
    score = 1.0 - (avg_active - 1) / (n_dims - 1)
    score = np.clip(score, 0.0, 1.0)
    
    return float(score)


def pns_lower_bound(
    representations: np.ndarray,
    labels: np.ndarray,
    n_folds: int = 5
) -> float:
    """
    Compute lower bound of PNS (Probability of Necessity and Sufficiency).
    [Source 2: Causal Desiderata - PNS for supervised non-spuriousness evaluation]
    
    PNS measures whether learned representations capture necessary and sufficient
    features for the task. This computes a tractable lower bound.
    
    PNS lower bound ≈ P(Y=1|do(Z=z_high)) - P(Y=1|do(Z=z_low))
    
    We approximate this using:
    - Predictive accuracy from representations to labels
    - Variability analysis across representation dimensions
    
    Args:
        representations: Representation matrix (n_samples, n_dims)
        labels: Binary labels (n_samples,)
        n_folds: Number of cross-validation folds
        
    Returns:
        PNS lower bound in [0, 1], higher indicates less spuriousness
    """
    n_samples, n_dims = representations.shape
    
    # Ensure binary labels
    labels = (labels > np.median(labels)).astype(int)
    
    # Step 1: Compute predictive accuracy using logistic regression
    clf = LogisticRegression(max_iter=1000, random_state=42)
    
    try:
        cv_scores = cross_val_score(clf, representations, labels, cv=n_folds)
        base_accuracy = np.mean(cv_scores)
    except:
        base_accuracy = 0.5
    
    # Step 2: Compute importance of each dimension by ablation
    dim_importances = []
    
    for d in range(n_dims):
        # Ablate dimension d (set to mean)
        ablated = representations.copy()
        ablated[:, d] = np.mean(representations[:, d])
        
        try:
            cv_scores = cross_val_score(clf, ablated, labels, cv=n_folds)
            ablated_accuracy = np.mean(cv_scores)
        except:
            ablated_accuracy = 0.5
        
        # Importance = accuracy drop when ablating
        importance = max(0, base_accuracy - ablated_accuracy)
        dim_importances.append(importance)
    
    dim_importances = np.array(dim_importances)
    
    # Step 3: PNS lower bound based on importance concentration
    # High PNS = important features are concentrated (not spread out)
    if np.sum(dim_importances) > 0:
        # Normalize importances
        norm_importances = dim_importances / np.sum(dim_importances)
        
        # Compute entropy (lower entropy = more concentrated)
        entropy = -np.sum(norm_importances * np.log(norm_importances + 1e-10))
        max_entropy = np.log(n_dims)
        
        # PNS lower bound: higher when importance is concentrated
        pns_lb = 1.0 - (entropy / max_entropy) if max_entropy > 0 else 1.0
    else:
        pns_lb = 0.0
    
    # Combine with predictive accuracy
    # Final score accounts for both predictability and concentration
    final_score = pns_lb * (2 * base_accuracy - 1)  # Scale by accuracy above chance
    final_score = np.clip(final_score, 0.0, 1.0)
    
    return float(final_score)


def compute_disentanglement_metrics(
    representations: np.ndarray,
    labels: Optional[np.ndarray] = None,
    ground_truth_factors: Optional[np.ndarray] = None
) -> dict:
    """
    Compute comprehensive disentanglement metrics.
    [Source 2: Causal Desiderata - Complete evaluation suite]
    
    Args:
        representations: Learned representations (n_samples, n_dims)
        labels: Optional labels for supervised metrics
        ground_truth_factors: Optional ground truth generative factors
        
    Returns:
        Dictionary of metric scores
    """
    metrics = {}
    
    # IOSS (unsupervised)
    metrics['ioss'] = ioss(representations)
    metrics['ioss_variance'] = ioss_variance_based(representations)
    
    # PNS (if labels available)
    if labels is not None:
        metrics['pns_lower_bound'] = pns_lower_bound(representations, labels)
    
    # Additional metrics if ground truth available
    if ground_truth_factors is not None:
        # Correlation-based metric
        n_factors = ground_truth_factors.shape[1]
        n_dims = representations.shape[1]
        
        # Compute correlation matrix
        correlations = np.zeros((n_factors, n_dims))
        for i in range(n_factors):
            for j in range(n_dims):
                corr = np.corrcoef(ground_truth_factors[:, i], representations[:, j])[0, 1]
                correlations[i, j] = abs(corr) if not np.isnan(corr) else 0
        
        # Modularity: each factor should map to exactly one dimension
        max_corr_per_factor = np.max(correlations, axis=1)
        metrics['modularity'] = float(np.mean(max_corr_per_factor))
        
        # Compactness: each dimension should encode at most one factor
        max_corr_per_dim = np.max(correlations, axis=0)
        metrics['compactness'] = float(np.mean(max_corr_per_dim))
    
    return metrics


def interventional_consistency(
    encoder_fn,
    x_original: np.ndarray,
    x_intervened: np.ndarray,
    intervention_targets: np.ndarray
) -> float:
    """
    Measure consistency of intervention detection.
    [Source 2 & 3: Intervention-based evaluation]
    
    For each intervention pair, check if the encoder correctly identifies
    which latent dimension corresponds to the intervened variable.
    
    Args:
        encoder_fn: Function that maps x -> latent z
        x_original: Original observations
        x_intervened: Intervened observations
        intervention_targets: True intervention targets
        
    Returns:
        Intervention detection accuracy
    """
    z_original = encoder_fn(x_original)
    z_intervened = encoder_fn(x_intervened)
    
    # Difference in latent space
    diff = np.abs(z_intervened - z_original)
    
    # Predicted intervention = dimension with largest change
    predicted_targets = np.argmax(diff, axis=1)
    
    # Accuracy
    accuracy = np.mean(predicted_targets == intervention_targets)
    
    return float(accuracy)


if __name__ == "__main__":
    # Demo usage
    print("=== Metrics Demo ===\n")
    
    # Create synthetic representations
    np.random.seed(42)
    n_samples = 500
    n_dims = 5
    
    # Well-disentangled representations (sparse activation)
    good_repr = np.zeros((n_samples, n_dims))
    for i in range(n_samples):
        active_dim = i % n_dims
        good_repr[i, active_dim] = np.random.randn() * 2
        good_repr[i] += np.random.randn(n_dims) * 0.1  # Small noise
    
    # Poorly disentangled representations (correlated)
    bad_repr = np.random.randn(n_samples, n_dims)
    bad_repr = bad_repr @ np.random.randn(n_dims, n_dims)  # Mix dimensions
    
    print("Well-disentangled representations:")
    print(f"  IOSS: {ioss(good_repr):.4f}")
    print(f"  IOSS (variance): {ioss_variance_based(good_repr):.4f}")
    
    print("\nPoorly disentangled representations:")
    print(f"  IOSS: {ioss(bad_repr):.4f}")
    print(f"  IOSS (variance): {ioss_variance_based(bad_repr):.4f}")
    
    # Test PNS with synthetic labels
    labels = (good_repr[:, 0] > 0).astype(int)
    
    print("\nPNS Lower Bound (good repr):", pns_lower_bound(good_repr, labels))
    print("PNS Lower Bound (bad repr):", pns_lower_bound(bad_repr, labels))
    
    # Comprehensive metrics
    print("\n=== Comprehensive Metrics ===")
    ground_truth = np.random.randn(n_samples, n_dims)
    metrics = compute_disentanglement_metrics(
        good_repr, 
        labels=labels,
        ground_truth_factors=ground_truth
    )
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")
