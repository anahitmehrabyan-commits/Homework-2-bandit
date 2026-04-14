
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from loguru import logger


class Bandit(ABC):
    """Abstract class for Multi-Armed Bandit algorithms."""

    @abstractmethod
    def __init__(self, p, trials=20000):
        pass

    @abstractmethod
    def __repr__(self):
        pass

    @abstractmethod
    def pull(self, arm):
        """

        Args:
          arm: 

        Returns:

        """
        pass

    @abstractmethod
    def update(self, arm, reward):
        """

        Args:
          arm: 
          reward: 

        Returns:

        """
        pass

    @abstractmethod
    def experiment(self):
        """ """
        pass

    @abstractmethod
    def report(self):
        """ """
        pass


# --------------------------------------------------
# EPSILON GREEDY
# --------------------------------------------------

class EpsilonGreedy(Bandit):
    """ """

    def __init__(self, p, trials=20000):

        self.p = np.array(p)
        self.trials = trials
        self.k = len(p)

        self.counts = np.zeros(self.k)
        self.values = np.zeros(self.k)

        self.rewards = []
        self.bandits = []

    def __repr__(self):
        return "EpsilonGreedy"

    def pull(self, arm):
        """

        Args:
          arm: 

        Returns:

        """

        return self.p[arm]

    def update(self, arm, reward):
        """

        Args:
          arm: 
          reward: 

        Returns:

        """

        self.counts[arm] += 1
        n = self.counts[arm]

        old_value = self.values[arm]
        new_value = old_value + (reward - old_value) / n

        self.values[arm] = new_value

    def experiment(self):
        """ """

        logger.info("Running Epsilon Greedy experiment")

        for t in range(1, self.trials + 1):

            epsilon = 1 / t

            if np.random.random() < epsilon:
                arm = np.random.randint(self.k)
            else:
                arm = np.argmax(self.values)

            reward = self.pull(arm)

            self.update(arm, reward)

            self.rewards.append(reward)
            self.bandits.append(arm)

    def report(self):
        """ """

        df = pd.DataFrame({
            "Bandit": self.bandits,
            "Reward": self.rewards,
            "Algorithm": "EpsilonGreedy"
        })

        cumulative_reward = np.sum(self.rewards)
        optimal_reward = max(self.p) * self.trials
        regret = optimal_reward - cumulative_reward

        logger.info(f"Cumulative Reward: {cumulative_reward}")
        logger.info(f"Cumulative Regret: {regret}")

        return df, cumulative_reward, regret


# --------------------------------------------------
# THOMPSON SAMPLING
# --------------------------------------------------

class ThompsonSampling(Bandit):
    """ """

    def __init__(self, p, trials=20000, precision=1):

        self.p = np.array(p)
        self.trials = trials
        self.k = len(p)

        self.precision = precision

        self.mu = np.zeros(self.k)
        self.lambda_ = np.ones(self.k)

        self.rewards = []
        self.bandits = []

    def __repr__(self):
        return "ThompsonSampling"

    def pull(self, arm):
        """

        Args:
          arm: 

        Returns:

        """

        return self.p[arm]

    def update(self, arm, reward):
        """

        Args:
          arm: 
          reward: 

        Returns:

        """

        self.lambda_[arm] += self.precision
        self.mu[arm] = ((self.lambda_[arm] - self.precision) * self.mu[arm] + self.precision * reward) / self.lambda_[arm]

    def experiment(self):
        """ """

        logger.info("Running Thompson Sampling experiment")

        for _ in range(self.trials):

            samples = np.random.normal(
                self.mu,
                1 / np.sqrt(self.lambda_)
            )

            arm = np.argmax(samples)

            reward = self.pull(arm)

            self.update(arm, reward)

            self.rewards.append(reward)
            self.bandits.append(arm)

    def report(self):
        """ """

        df = pd.DataFrame({
            "Bandit": self.bandits,
            "Reward": self.rewards,
            "Algorithm": "ThompsonSampling"
        })

        cumulative_reward = np.sum(self.rewards)
        optimal_reward = max(self.p) * self.trials
        regret = optimal_reward - cumulative_reward

        logger.info(f"Cumulative Reward: {cumulative_reward}")
        logger.info(f"Cumulative Regret: {regret}")

        return df, cumulative_reward, regret
