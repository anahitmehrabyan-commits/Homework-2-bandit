
import numpy as np
import matplotlib.pyplot as plt


class Visualization:
    """ """

    def plot_learning(self, rewards, name):
        """

        Args:
          rewards: 
          name: 

        Returns:

        """

        cumulative = np.cumsum(rewards)

        plt.figure()
        plt.plot(cumulative)
        plt.title(f"Learning Process - {name}")
        plt.xlabel("Trials")
        plt.ylabel("Cumulative Reward")

        plt.savefig(f"plots/{name}_learning.png")
        plt.show()

    def plot_comparison(self, rewards1, rewards2):
        """

        Args:
          rewards1: 
          rewards2: 

        Returns:

        """

        cum1 = np.cumsum(rewards1)
        cum2 = np.cumsum(rewards2)

        plt.figure()

        plt.plot(cum1, label="EpsilonGreedy")
        plt.plot(cum2, label="ThompsonSampling")

        plt.legend()
        plt.title("Algorithm Comparison")

        plt.xlabel("Trials")
        plt.ylabel("Cumulative Reward")

        plt.savefig("plots/comparison.png")
        plt.show()
