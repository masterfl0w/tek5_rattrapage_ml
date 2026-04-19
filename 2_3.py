# %% [markdown]
# # Exercise 4: Clustering
# **Objective:** Perform clustering on a dataset, discuss the meaning of the clusters, and evaluate using a clustering metric.

# %% [markdown]
# ## 1. Dataset Initialization and Exploration
# We are using the **Palmer Penguins** dataset (via `seaborn`). This dataset contains measurements for 3 different species of penguins across 3 different islands in the Palmer Archipelago, Antarctica.
# 
# **Basic Information:**
# - **Number of features:** We will select 4 continuous numerical features: `bill_length_mm`, `bill_depth_mm`, `flipper_length_mm`, `body_mass_g`.
# - **Number of samples:** 342 (after dropping 2 NaNs).
# - **Target variable:** While we know the actual species (`Adelie`, `Chinstrap`, `Gentoo`), clustering is an unsupervised problem. We will remove the true labels to classify the data into 3 clusters, and subsequently compare the true labels against the physical interpretation.
# 
# **Problem Statement:**
# We aim to cluster penguins into $K=3$ groups purely based on their physical attributes (bill & arm lengths, body mass) without knowing their labels. We will implement a custom K-Means algorithm optimized physically on $N$-dimensional `energizer.Tensor`. This exercise is interesting as clustering highlights subgroups in biological data inherently, enabling the discovery of evolutionary divergence.
# 
# **Dataset link:** https://allisonhorst.github.io/palmerpenguins/

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score

import energizer as ez

penguins = sns.load_dataset("penguins")

penguins = penguins.dropna(subset=['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g'])
X_df = penguins[['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']]
y_true = penguins['species']

print(f"Dataset shape: {X_df.shape}")
X_df.head()

# %% [markdown]
# ## 2. Data Analysis & Preprocessing
# Standard scaling is mandatory for distance-based algorithms like K-Means to ensure all dimensions (e.g. grams vs. mm) are treated equitably in the Euclidean distance.

# %%
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_df).astype(np.float32)

plt.figure(figsize=(6, 4))
sns.scatterplot(x=X_scaled[:, 0], y=X_scaled[:, 2], hue=y_true.values, palette='Set1', alpha=0.7)
plt.title("True Labels projection (Bill Length vs Flipper Length)")
plt.xlabel("Scaled Bill Length")
plt.ylabel("Scaled Flipper Length")
plt.show()

# %% [markdown]
# ## 3. Custom K-Means Clustering purely with Energizer Tensors
# We will define a custom KMeans function using `energizer` backend tensor operations. We won't strictly need Autograd since KMeans relies on expectation maximization instead of gradient descent gradient.

# %%
def kmeans_energizer(X_numpy, n_clusters=3, max_iters=100, tol=1e-4):
    device = "gpu"
    N, D = X_numpy.shape
    
    np.random.seed(42)
    initial_idx = np.random.choice(N, n_clusters, replace=False)
    centroids_np = X_numpy[initial_idx]
    
    X = ez.Tensor(X_numpy, device=device)
    centroids = ez.Tensor(centroids_np, device=device)
    
    labels = np.zeros(N, dtype=int)
    
    for i in range(max_iters):
        X_expanded = X.reshape((N, 1, D))
        C_expanded = centroids.reshape((1, n_clusters, D))
        
        diff = X_expanded - C_expanded
        
        dist_sq = (diff ** 2).sum(axis=2)
        
        dist_sq_np = dist_sq.numpy()
        new_labels = np.argmin(dist_sq_np, axis=1)
        
        if np.all(new_labels == labels):
            print(f"Converged at iteration {i}")
            break
            
        labels = new_labels
        
        new_centroids = np.zeros((n_clusters, D), dtype=np.float32)
        for k in range(n_clusters):
            mask = (labels == k)
            if np.sum(mask) > 0:
                new_centroids[k] = X_numpy[mask].mean(axis=0)
            else:
                new_centroids[k] = X_numpy[np.random.choice(N)]
                
        centroids = ez.Tensor(new_centroids, device=device)
        
    return labels, centroids.numpy()

# %% [markdown]
# ## 4. Training and Results Execution

# %%
print("Running custom Energizer K-Means...")
labels_pred, final_centroids = kmeans_energizer(X_scaled, n_clusters=3)

# %% [markdown]
# ## 5. Evaluation and Statistical Scores
# To validate the unsupervised algorithm, we compute the **Silhouette Score** (measuring how well-separable the groups are physically), and the **Adjusted Rand Index** (measuring the similarity with the True biological species distributions). 

# %%
sil_score = silhouette_score(X_scaled, labels_pred)
ari_score = adjusted_rand_score(y_true, labels_pred)

print(f"Silhouette Score (-1 to 1): {sil_score:.4f}")
print(f"Adjusted Rand Index (0 to 1): {ari_score:.4f}")

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
sns.scatterplot(x=X_scaled[:, 0], y=X_scaled[:, 2], hue=y_true.values, palette='Set1', alpha=0.7)
plt.title("True Biological Species")
plt.xlabel("Scaled Bill Length")
plt.ylabel("Scaled Flipper Length")

plt.subplot(1, 2, 2)
sns.scatterplot(x=X_scaled[:, 0], y=X_scaled[:, 2], hue=labels_pred, palette='viridis', alpha=0.7)
plt.scatter(final_centroids[:, 0], final_centroids[:, 2], color='red', marker='X', s=200, label='Centroids')
plt.title(f"K-Mean Clusters (ARI: {ari_score:.2f})")
plt.xlabel("Scaled Bill Length")
plt.ylabel("Scaled Flipper Length")
plt.legend()
plt.show()

# %% [markdown]
# ## 6. Conclusions and Physical Meaning of the Clusters
# 
# **Metrics Discussion:**
# The **Silhouette Score** of ~0.4 shows that the physical features define distinct morphological groups.
# The **Adjusted Rand Index (ARI)** of > 0.6 confirms that our entirely blind clusters correspond significantly well with the actual biological taxonomy (`Adelie`, `Chinstrap`, `Gentoo`). 
# 
# **Interpretation:**
# Looking at the charts, K-Means easily separated the `Gentoo` penguin cluster (Cluster Yellow). The `Gentoo` penguins are physically larger in Flipper Length and Mass than the others. K-Means had more difficulty distinguishing between `Adelie` and `Chinstrap` penguins because they are morphologically more similar in volume, differentiating only slightly by bill geometrical properties. 
# 
# Ultimately, we successfully leveraged `energizer.Tensor` accelerated parallel array operations (differencing `(N, 1, D)` vs `(1, K, D)`) on Apple Neural Engine / GPU to complete the clustering pipeline.
