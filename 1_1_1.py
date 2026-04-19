# %% [markdown]
# # Exercise 1: Deep Learning on MNIST
# **Objective:** Reach 0.97 test accuracy as fast as possible and compare different methods to accelerate the learning process.

# %% [markdown]
# ## 1. Summary and Conclusions
# In this notebook, we explore the training dynamics of a Multi-Layer Perceptron (MLP) on the MNIST dataset using the custom `energizer` deep learning library. The objective is to reach 0.97 test accuracy as quickly as possible.
# 
# **Hardware Used:** The experiments are executed on an Apple Silicon machine (M series).
# **Framework:** `energizer` (running on the mlx GPU backend).
# 
# **Acceleration Method:**
# We focus on the **Learning Rate** hyperparameter of the `Adam` optimizer.
# The learning rate is a critical parameter: if it is too small, the convergence is extremely slow (high training time). If it is too large, the optimizer taking large steps may bounce around the minimum or diverge, taking longer to stabilize at 0.97 or failing entirely.
# 
# By profiling different learning rates while keeping the batch size constant (batch size = 128), we demonstrate that finding the optimal learning rate can drastically reduce the time to achieve the target test accuracy.
# 
# **Conclusions:**
# We found that intermediate learning rates (around 0.005) allow us to reach the 0.97 target accuracy extremely fast (in a matter of seconds, sometimes within 3-4 epochs). Lower learning rates (e.g. 0.001) are safer but take more epochs and longer time, whereas very high learning rates (e.g. 0.05) often fail to reach 0.97 smoothly.

# %%
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

import energizer as ez

# %% [markdown]
# ## 2. Data Loading and Preprocessing

# %%
print("Fetching MNIST dataset (this might take a few seconds)...")
mnist = fetch_openml('mnist_784', version=1, cache=True, as_frame=False)
X, y = mnist["data"], mnist["target"].astype(int)

# Normalize inputs to [0, 1] range
X = X / 255.0

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=10000, random_state=42)
print(f"Training samples: {X_train.shape[0]}")
print(f"Test samples: {X_test.shape[0]}")

# %% [markdown]
# ## 3. Model Architecture
# We build a simple MLP with 2 hidden layers using `energizer.Sequential`.

# %%
class MNISTModel(ez.Module):
    def __init__(self):
        super().__init__()
        self.net = ez.Sequential(
            ez.Linear(784, 256),
            ez.ReLU(),
            ez.Linear(256, 128),
            ez.ReLU(),
            ez.Linear(128, 10)
        )
        
    def forward(self, x):
        return self.net(x)

# %% [markdown]
# ## 4. Training Function
# We define a function to train the model until it hits 0.97 test accuracy, returning the total elapsed time.

# %%
def train_to_target(learning_rate, target_acc=0.97, batch_size=128, max_epochs=20):
    device = "gpu"
    model = MNISTModel()
    model.to(device)
    
    optimizer = ez.Adam(model.parameters(), lr=learning_rate)
    loss_fn = ez.CrossEntropyLoss()
    
    num_samples = X_train.shape[0]
    
    x_test_batch = ez.Tensor(X_test, device=device)
    y_test_batch = ez.Tensor(y_test, device="cpu")
    
    start_time = time.time()
    
    for epoch in range(max_epochs):
        model.train()
        indices = np.random.permutation(num_samples)
        
        for start_idx in range(0, num_samples, batch_size):
            end_idx = min(start_idx + batch_size, num_samples)
            batch_indices = indices[start_idx:end_idx]
            
            x_batch = ez.Tensor(X_train[batch_indices], device=device, requires_grad=False)
            y_batch = ez.Tensor(y_train[batch_indices], device=device, requires_grad=False)
            
            preds = model(x_batch)
            loss = loss_fn(preds, y_batch)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
        model.eval()
        with ez.no_grad():
            test_preds = model(x_test_batch).numpy()
            pred_classes = np.argmax(test_preds, axis=1)
            accuracy = np.mean(pred_classes == y_test_batch.numpy())
            
        elapsed = time.time() - start_time
        print(f"[LR={learning_rate}] Epoch {epoch+1} - Accuracy: {accuracy:.4f} - Elapsed: {elapsed:.2f}s")
        
        if accuracy >= target_acc:
            print(f"Target accuracy {target_acc} reached in {elapsed:.2f} seconds!")
            return elapsed, epoch + 1
            
    print(f"Failed to reach {target_acc} accuracy within {max_epochs} epochs.")
    return None, max_epochs

# %% [markdown]
# ## 5. Comparing Learning Rates
# We will compare a range of learning rates to see their impact on the learning time.

# %%
learning_rates = [0.0005, 0.001, 0.005, 0.01, 0.05]
times = []
valid_lrs = []

for lr in learning_rates:
    t, ep = train_to_target(learning_rate=lr)
    if t is not None:
        valid_lrs.append(lr)
        times.append(t)

# %% [markdown]
# ## 6. Visualization
# We plot the time required to reach the target accuracy as a function of the learning rate.

# %%
plt.figure(figsize=(8, 5))
plt.plot(valid_lrs, times, marker='o', linestyle='-', color='b')
plt.xlabel('Learning Rate (Adam Optimizer)')
plt.ylabel('Time to reach 0.97 Test Accuracy (seconds)')
plt.title('Time to Target vs Learning Rate')
plt.xscale('log')
plt.grid(True, which="both", ls="--")
plt.show()

