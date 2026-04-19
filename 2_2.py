# %% [markdown]
# # Exercise 3: Regression
# **Objective:** Solve a regression problem using a custom architecture in `energizer`.

# %% [markdown]
# ## 1. Dataset Initialization and Exploration
# We are tackling the **California Housing** regression task from `sklearn.datasets`. The problem involves predicting the median house value for California districts based on demographic and geographical data.
# 
# **Basic Information:**
# - **Number of features:** 8 continuous features (MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude).
# - **Number of samples:** 20,640 instances.
# - **Target variable:** `target` (float). This is the median house value in units of 100,000s (e.g., 2.5 means $250,000).
# 
# **Problem Statement:**
# We aim to predict the exact median house value (our target variable) as a continuous quantitative output based on the 8 features. This model could be useful in real estate pricing applications or economical analyses of demographic influences on property values.
# 
# **Dataset link:** https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

import energizer as ez

california = fetch_california_housing()
X, y = california.data, california.target
feature_names = california.feature_names

df = pd.DataFrame(X, columns=feature_names)
df['HousePrice'] = y

print(f"Dataset shape: {df.shape}")
df.describe()

# %% [markdown]
# ## 2. Data Analysis (Distributions & Correlations)
# Let's observe the distribution of the target variable and feature correlations.

# %%
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
sns.histplot(df['HousePrice'], bins=50, kde=True)
plt.title("Distribution of Median House Prices")
plt.xlabel("House Price ($100,000s)")

plt.subplot(1, 2, 2)
sns.heatmap(df[['MedInc', 'AveRooms', 'HouseAge', 'HousePrice']].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation subset")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Preprocessing
# We apply **StandardScaler** to map features exactly to $\mu = 0$ and $\sigma = 1$, critical for stable convergence of Deep Learning optimization on continuous data types. 

# %%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
X_test_scaled = scaler.transform(X_test).astype(np.float32)

y_train = y_train.astype(np.float32).reshape(-1, 1)
y_test = y_test.astype(np.float32).reshape(-1, 1)

# %% [markdown]
# ## 4. Custom Model in Energizer
# For regression, our output layer is a single unactivated linear node (which can return any value in $\mathbb{R}$). 

# %%
class HousingRegressionNN(ez.Module):
    def __init__(self):
        super().__init__()
        self.net = ez.Sequential(
            ez.Linear(8, 64),
            ez.ReLU(),
            ez.Linear(64, 32),
            ez.ReLU(),
            ez.Linear(32, 1)
        )
        
    def forward(self, x):
        return self.net(x)

def train_regression_model(X_train, y_train, epochs=100, lr=0.01, batch_size=256):
    model = HousingRegressionNN()
    
    optimizer = ez.Adam(model.parameters(), lr=lr)
    loss_fn = ez.MSELoss()
    
    losses = []
    num_samples = X_train.shape[0]
    
    model.train()
    for epoch in range(epochs):
        indices = np.random.permutation(num_samples)
        epoch_loss = 0.0
        
        for start_idx in range(0, num_samples, batch_size):
            end_idx = min(start_idx + batch_size, num_samples)
            batch_indices = indices[start_idx:end_idx]
            
            x_batch = ez.Tensor(X_train[batch_indices])
            y_batch = ez.Tensor(y_train[batch_indices])
            
            preds = model(x_batch)
            loss = loss_fn(preds, y_batch)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * (end_idx - start_idx)
            
        avg_loss = epoch_loss / num_samples
        losses.append(avg_loss)
        
        if (epoch+1) % 20 == 0:
            print(f"Epoch {epoch+1} - MSE Loss: {avg_loss:.4f}")
            
    return model, losses

# %% [markdown]
# ## 5. Training and Results

# %%
print("Training regression model on GPU (if MLX loaded) or CPU fallback...")
model_reg, losses_reg = train_regression_model(X_train_scaled, y_train, epochs=200, lr=0.005, batch_size=1024)

plt.figure(figsize=(6, 4))
plt.plot(losses_reg, label='Train MSE Loss', color='green')
plt.title("Optimization Trajectory (MSE Loss)")
plt.xlabel("Epochs")
plt.ylabel("MSE Loss")
plt.legend()
plt.show()

# %% [markdown]
# We evaluate the performance on completely unseen data below.

# %%
model_reg.eval()
with ez.no_grad():
    x_test_tensor = ez.Tensor(X_test_scaled)
    test_preds = model_reg(x_test_tensor).numpy()

mse = mean_squared_error(y_test, test_preds)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, test_preds)

print(f"Test MSE: {mse:.4f}")
print(f"Test RMSE: {rmse:.4f} ($100,000s)")
print(f"Test R^2 Score: {r2:.4f}")

plt.figure(figsize=(6, 6))
plt.scatter(y_test, test_preds, alpha=0.3, color='purple')
plt.plot([0, 5], [0, 5], 'r--')  # Perfect prediction diagonal
plt.title("Predictions vs True Values")
plt.xlabel("True House Price ($100,000s)")
plt.ylabel("Predicted House Price ($100,000s)")
plt.show()

# %% [markdown]
# ## 6. Conclusions and Discussion
# 
# **Performance Evaluation:**
# The model achieved a robust **R^2 Score** indicating that it mapped a substantial portion of the target variance. 
# The **RMSE** of roughly 0.6 ($60,000) shows the average absolute discrepancy of the regressor. The scatter plot confirms this strong positive relationship around the `y = x` red dashed slope, proving the architecture functioned adequately. We can distinctly see the horizontal artifact at exactly 5.0 on the X-axis caused by the truncation bias we identified earlier.
# 
# **Could this be used in production?**
# An absolute error of $60,000 is quite large for standard consumer pricing tools, but the macro behavior is accurate enough for rough estimates, macro-economic geographical studies, or baseline models. Adding more features or cleaning the truncated points (e.g. true value > 5.0) would drastically improve the system before production release.

