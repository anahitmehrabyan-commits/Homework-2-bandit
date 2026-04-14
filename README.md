
# Multi-Armed Bandit: A/B Testing with Epsilon-Greedy and Thompson Sampling

## Overview

This project implements and compares two reinforcement learning algorithms for the Multi-Armed Bandit problem:

- Epsilon-Greedy (with decaying exploration)
- Thompson Sampling (Bayesian approach)

The goal is to determine the best-performing advertisement among four options by maximizing cumulative reward over time.

---

## Problem Setup

We consider a set of 4 advertisement options (arms):

- Bandit rewards: [1, 2, 3, 4]
- Number of trials: 20,000

Each arm returns a stochastic reward modeled using a normal distribution around its true mean.

The objective is to maximize total reward while minimizing regret.

---

## Bandit Framework

The system is built using an abstract `Bandit` class which defines the structure of all algorithms.

It includes the following abstract methods:

- `pull(arm)`: Simulates selecting an arm and receiving a reward
- `update(arm, reward)`: Updates the internal estimates
- `experiment()`: Runs the full simulation over time
- `report()`: Returns results and evaluation metrics

This ensures that all algorithms follow the same structure and are comparable.

---

## Epsilon-Greedy Algorithm

The Epsilon-Greedy algorithm balances exploration and exploitation.

### Key idea:

At each time step `t`:

- With probability **ε = 1/t**, choose a random arm (exploration)
- Otherwise, choose the arm with the highest estimated reward (exploitation)

### Learning process:

- Each arm stores:
  - Estimated mean reward
  - Number of times selected
- Rewards are generated using a normal distribution around the true mean
- Estimates are updated incrementally without storing full history

This allows the algorithm to gradually shift from exploration to exploitation.

---

## Thompson Sampling Algorithm

Thompson Sampling is a Bayesian approach to decision-making.

### Key idea:

Each arm maintains a probability distribution over its expected reward.

At each step:

- A random sample is drawn from each arm’s posterior distribution
- The arm with the highest sampled value is selected

### Learning process:

- Each arm maintains:
  - Mean estimate
  - Precision (confidence level)
- After each reward, the posterior is updated
- More uncertainty leads to higher exploration automatically

This method naturally balances exploration and exploitation.

---

## Experiment Procedure

For both algorithms:

1. Initialize all arms with unknown values
2. Run 20,000 trials
3. In each trial:
   - Select an arm using the algorithm rule
   - Receive reward
   - Update estimates
4. Store:
   - Reward per trial
   - Chosen arm
   - Cumulative performance

All results are saved into a structured CSV file for analysis.

---

## Visualization

The following plots are generated:

- Learning curves (cumulative reward over time)
- Comparison of cumulative rewards between algorithms
- Convergence behavior of both methods

These visualizations help illustrate how quickly each algorithm learns the optimal arm.

---

## Results

Both algorithms were tested on 4 advertisement options with rewards:

> [1, 2, 3, 4]

### Observations:

- Both algorithms quickly identified **Ad 4** as the optimal choice
- Within a few hundred trials, selection stabilized toward the best arm

### Performance:

- Epsilon-Greedy cumulative reward: ~79,734
- Thompson Sampling cumulative reward: ~79,369
- Maximum possible reward: 80,000

### Regret:

- Epsilon-Greedy regret: ~265
- Thompson Sampling regret: ~631

### Interpretation:

Epsilon-Greedy performed slightly better in this setting because:

- ε decays very quickly (1/t)
- The algorithm commits early to the best arm

Thompson Sampling explores more consistently, which leads to slightly higher regret here, but improves robustness in dynamic environments.

---

## Limitations and Future Improvements

The current implementation assumes static reward distributions, but real-world advertising systems are more complex.

### Possible improvements:

1. **Non-stationary environment**
   - In reality, ad performance changes over time (time of day, user behavior, seasons)
   - Future models should allow rewards to vary dynamically

2. **Better prior knowledge**
   - In real applications, historical ad performance is available
   - Thompson Sampling can be initialized with informative priors instead of starting from zero

3. **Cost-aware optimization**
   - Current model only maximizes reward
   - Real systems must consider cost per impression or click
   - A cost-adjusted reward function would make the model more realistic

---


```bash
pip install -r requirements.txt
python main.py
