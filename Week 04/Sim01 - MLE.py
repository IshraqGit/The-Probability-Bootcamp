import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Simulation settings
# -----------------------------
np.random.seed(42)

mu = 1450          # population mean
sigma = 180        # population standard deviation
n = 25             # sample size
Nsim = 50000       # number of simulations


# ======================================================
# 1. SIMULATION: SAMPLING DISTRIBUTION OF THE MEAN
# ======================================================
sample_means = np.mean(np.random.normal(mu, sigma, (Nsim, n)), axis=1)


# ======================================================
# 2. SIMULATION: SAMPLING DISTRIBUTION OF THE VARIANCE
# ======================================================
sample_vars = np.var(np.random.normal(mu, sigma, (Nsim, n)), 
                     axis=1, ddof=1)


# ======================================================
# 3. SIMULATION: MLE FOR θ FROM PDF f(x|θ) = θ²/x³ e^{-θ/x}
# ======================================================

# True θ for simulation
theta_true = 5

# Generate X using inverse transform: X = θ / U, U ~ Uniform(0,1)
U = np.random.uniform(0, 1, (Nsim, n))
X = theta_true / U

# MLE formula:
# θ_hat = min( 2n / sum(1/x_i),  min(x_i) )
def mle_theta(x):
    return min( 2*len(x) / np.sum(1/x), np.min(x) )

mle_vals = np.array([mle_theta(X[i]) for i in range(Nsim)])


# ======================================================
# PLOTTING SECTION
# ======================================================

plt.figure(figsize=(12, 10))

# Plot 1: Mean distribution
plt.subplot(3,1,1)
plt.hist(sample_means, bins=60)
plt.title("Sampling Distribution of the Mean")

# Plot 2: Variance distribution
plt.subplot(3,1,2)
plt.hist(sample_vars, bins=60)
plt.title("Sampling Distribution of the Variance")

# Plot 3: MLE distribution
plt.subplot(3,1,3)
plt.hist(mle_vals, bins=60)
plt.title("Sampling Distribution of the MLE of θ")

plt.tight_layout()
plt.show()
