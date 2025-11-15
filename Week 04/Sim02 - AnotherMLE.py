import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize

# --- 1. Define True Parameters and Generate Data ---
# These are the true, unknown parameters we want to estimate
TRUE_MU = 10.0
TRUE_SIGMA = 2.0
N_SAMPLES = 1000

# Set a seed for reproducibility
np.random.seed(42)

# Generate synthetic data from a Normal Distribution
data = np.random.normal(loc=TRUE_MU, scale=TRUE_SIGMA, size=N_SAMPLES)
print(f"True Mean (μ): {TRUE_MU}, True Sigma (σ): {TRUE_SIGMA}\n")

# --- 2. Define the Negative Log-Likelihood (NLL) Function ---
# MLE involves maximizing the likelihood L, which is equivalent to 
# minimizing the Negative Log-Likelihood (NLL).

def negative_log_likelihood(params, data):
    """
    Calculates the negative log-likelihood for a Normal distribution.
    
    Parameters:
    - params (array): [mu, sigma] - the parameters to be estimated.
    - data (array): The observed data points.
    
    Returns:
    - float: The value of the negative log-likelihood.
    """
    mu, sigma = params
    
    # Check for invalid parameter values (sigma must be > 0)
    if sigma <= 0:
        return np.inf  # Return infinity if sigma is not valid

    # Calculate the log-likelihood for each data point
    # We use scipy.stats.norm.logpdf for convenience
    log_likelihood = norm.logpdf(data, loc=mu, scale=sigma)
    
    # Sum the log-likelihoods for all independent data points
    sum_log_likelihood = np.sum(log_likelihood)
    
    # Return the Negative Log-Likelihood (NLL)
    return -sum_log_likelihood

# --- 3. Perform MLE using Numerical Optimization ---
# We use an initial guess for the parameters to start the optimization.

# Initial guess for [mu, sigma]
initial_guess = np.array([np.mean(data) + 1, np.std(data, ddof=1) + 1])
print(f"Initial Guess (μ, σ): {initial_guess}")

# The optimization function finds the parameters that minimize the NLL
# method='L-BFGS-B' is a good choice for bounded optimization
# bounds ensure that sigma (index 1) remains positive
bounds = ((-np.inf, np.inf), (1e-6, np.inf)) # (mu_min, mu_max), (sigma_min, sigma_max)

mle_results = minimize(
    fun=negative_log_likelihood,  # The function to minimize (NLL)
    x0=initial_guess,             # Initial guess
    args=(data,),                 # Additional fixed arguments passed to the function
    method='L-BFGS-B',            # Optimization method
    bounds=bounds                 # Constraints for the parameters
)

# Extract the estimated parameters
mu_mle, sigma_mle = mle_results.x

# --- 4. Display Results ---
print("\n" + "="*40)
print("✨ MLE Estimation Results ✨")
print("="*40)
print(f"Data Set Size: {N_SAMPLES}")
print(f"True Mean (μ): {TRUE_MU:.4f}")
print(f"True Sigma (σ): {TRUE_SIGMA:.4f}")
print("-" * 40)
print(f"MLE Estimated Mean (μ̂): {mu_mle:.4f}")
print(f"MLE Estimated Sigma (σ̂): {sigma_mle:.4f}")
print("Optimization Success:", mle_results.success)
print(f"Final NLL value: {-mle_results.fun:.4f}")
print("="*40)