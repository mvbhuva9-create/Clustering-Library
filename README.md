# COL2010: Data Science — Homework 3 (Module 3: Clustering)

This repository contains from-scratch NumPy implementations of foundational clustering primitives, validation metrics, dimensionality reduction, and complete clustering algorithms for **Homework 3** of **COL2010 (Data Science)**[cite: 1, 3].

---

## Repository Structure

- `solutions.py` — Complete implementations of Tasks 1–24[cite: 2, 3, 15].
- `setup.py` — Generates the local test dataset (`module3_data.npz`) and visualization utilities (`visualization.py`)[cite: 1].
- `skeleton-solutions.py` — Reference template providing task signatures and `get_taskN_inputs()` test-input helpers[cite: 2].

---

## Constraints & Dependencies

- **Python**: Python 3.10+
- **Allowed Libraries**: Python standard library and **NumPy** only (`scikit-learn` is strictly prohibited across all tasks; `matplotlib` is used solely inside the generated `visualization.py` helper)[cite: 1].
- **Input Immutability**: All functions preserve input arrays without in-place mutation and return exact types/shapes matching the specification[cite: 1, 9, 10, 11, 12].

---

## Implemented Tasks

### Part I: Foundational Components (Tasks 1–17)
1. **`calculate_squared_euclidean_distance(x_q, x_r)`** — Squared $L_2$ distance between two vectors[cite: 3, 4].
2. **`build_assignment_indicator_matrix(X, C)`** — One-hot cluster assignment matrix $R \in \{0,1\}^{N \times K}$[cite: 4].
3. **`update_cluster_centroids(X, assignments, K)`** — Cluster mean updates with global-mean fallback for empty clusters[cite: 4, 5].
4. **`compute_kmeans_distortion(X, C, labels)`** — K-means sum-of-squared-errors objective $J$[cite: 5].
5. **`initialize_kmeans_plus_plus(X, K, seed=42)`** — Reproducible $D^2$-weighted K-means++ centroid initialization[cite: 5].
6. **`mini_batch_centroid_update(X, C, batch_indices, counts)`** — Sequential streaming centroid updates using per-cluster counts[cite: 6].
7. **`compute_single_linkage_distance(X, labels, a, b)`** — Minimum pairwise Euclidean distance between clusters[cite: 6].
8. **`compute_complete_linkage_distance(X, labels, a, b)`** — Maximum pairwise Euclidean distance between clusters[cite: 7].
9. **`compute_average_linkage_distance(X, labels, a, b)`** — Mean pairwise Euclidean distance between clusters[cite: 7].
10. **`lance_williams_update(d_ac, d_bc, d_ab, n_a, n_b, n_c, linkage)`** — Lance-Williams proximity recurrence supporting `single`, `complete`, `average`, and `ward` linkages[cite: 7, 8].
11. **`count_clusters_at_dendrogram_cut(merge_distances, cut_height)`** — Cluster count from sorted agglomerative merge heights at a given cut threshold[cite: 8].
12. **`compute_mean_silhouette_score(X, labels)`** — Mean Euclidean silhouette coefficient across clusters[cite: 9].
13. **`compute_cluster_purity(contingency)`** — External cluster purity from a contingency matrix[cite: 9, 10].
14. **`compute_normalized_mutual_information(contingency)`** — Normalized Mutual Information (NMI) using natural logarithms[cite: 10].
15. **`compute_rand_index(labels_true, labels_pred)`** — Pairwise Rand Index across all unordered observation pairs[cite: 10, 11].
16. **`classify_dbscan_points(X, eps, min_pts)`** — Core (`2`), border (`1`), and noise (`0`) classification under $\epsilon$-neighborhoods[cite: 11].
17. **`compute_pca_projection(X, n_components=2)`** — Centered Principal Component Analysis projection via reduced SVD[cite: 11, 12].

### Part II: Complete Algorithms & Wrapper (Tasks 18–24)
18. **`compute_birch_cf_statistics(X)`** — BIRCH Clustering Feature tuple $(N, LS, SS)$, centroid, and RMS radius[cite: 12, 13].
19. **`custom_kmeans_clustering(X, K, max_iters=100, seed=42, init='kmeans++')`** — Full Lloyd's K-means engine supporting `kmeans++` and `random` initialization[cite: 13].
20. **`custom_minibatch_kmeans(X, K, batch_size, max_iters=200, seed=42)`** — Stochastic mini-batch K-means solver[cite: 13].
21. **`custom_agglomerative_clustering(X, K, linkage='average')`** — Bottom-up hierarchical clustering with merge history tracking[cite: 14].
22. **`custom_dbscan(X, eps, min_pts)`** — Density-based clustering with breadth-first neighborhood expansion and `-1` noise labeling[cite: 14].
23. **`custom_birch_clustering(X, K, threshold, seed=42)`** — Single-pass leaf CF summarization followed by global K-means clustering[cite: 14, 15].
24. **`run_clustering_laboratory(...)`** — Unified wrapper executing K-means, mini-batch K-means, average-linkage agglomerative clustering, DBSCAN, and BIRCH with silhouette, NMI, and Rand index diagnostics[cite: 15].

---

## Setup & Local Verification

1. Generate the test data archive (`module3_data.npz`):
   ```bash
   python setup.py
2. Verify any task with the following code:
    ``` bash
    import solutions as sol
    from skeleton_solutions import get_task19_inputs

    X, K = get_task19_inputs()
    labels, centroids, history = sol.custom_kmeans_clustering(X, K)
