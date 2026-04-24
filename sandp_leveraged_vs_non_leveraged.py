import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# --- Parameters ---
np.random.seed(10)
n_days = 252                           # trading days in a year
mean_daily_return = 0.000327           # 0.0327%
std_daily_return = 0.00975             # 0.975%
df = 6                                 # degrees of freedom (controls tail heaviness)
initial_price = 100.0                  # starting index level

# --- Generate leptokurtic daily returns (Student's t) ---
# Theoretical variance of t(df) is df/(df-2); adjust scale accordingly
scale = std_daily_return / np.sqrt(df / (df - 2))
daily_returns = stats.t.rvs(df, loc=mean_daily_return, scale=scale, size=n_days)
# print(daily_returns)
my_list = []
for i in range(1000):
    np.random.seed(i)

    daily_returns = stats.t.rvs(df, loc=mean_daily_return, scale=scale, size=n_days)

    # --- Compute price path ---
    price_path = initial_price * np.cumprod(1 + 3*daily_returns)

    # --- Summary statistics ---
    mean_sim = np.mean(daily_returns)
    std_sim = np.std(daily_returns, ddof=1)
    kurt_sim = stats.kurtosis(daily_returns, fisher=False)
    annual_return = price_path[-1] / price_path[0] - 1
    my_list.append(annual_return)
print(sum(my_list)/1000)
std_dev = np.std(my_list)
print(std_dev)
print(f"Sample mean daily return: {mean_sim*100:.4f}%")
print(f"Sample std dev: {std_sim*100:.4f}%")
print(f"Sample Pearson kurtosis: {kurt_sim:.3f}")
print(f"Total annual return: {annual_return*100:.2f}%")

# --- Plot results ---
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.hist(daily_returns, bins=50, density=True, alpha=0.7)
plt.title("Simulated Daily Returns")
plt.xlabel("Daily return")
plt.ylabel("Density")
plt.grid(alpha=0.3)

plt.subplot(1,2,2)
plt.plot(price_path)
plt.title("Simulated S&P-like Index Path (1 Year)")
plt.xlabel("Day")
plt.ylabel("Index level")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()
