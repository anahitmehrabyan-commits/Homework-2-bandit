
import pandas as pd
from bandit import EpsilonGreedy, ThompsonSampling
from visualization import Visualization
import os

Bandit_Reward = [1,2,3,4]


def main():
    """ """

    # Create the 'plots' directory if it doesn't exist
    os.makedirs('plots', exist_ok=True)

    eg = EpsilonGreedy(Bandit_Reward)
    ts = ThompsonSampling(Bandit_Reward)

    eg.experiment()
    df1, r1, reg1 = eg.report()

    ts.experiment()
    df2, r2, reg2 = ts.report()

    df = pd.concat([df1, df2])

    df.to_csv("rewards.csv", index=False)

    viz = Visualization()

    viz.plot_learning(eg.rewards, "EpsilonGreedy")
    viz.plot_learning(ts.rewards, "ThompsonSampling")

    viz.plot_comparison(eg.rewards, ts.rewards)

    print("\nFINAL RESULTS")
    print("--------------")

    print(f"EpsilonGreedy Reward: {r1}")
    print(f"EpsilonGreedy Regret: {reg1}")

    print(f"Thompson Sampling Reward: {r2}")
    print(f"Thompson Sampling Regret: {reg2}")


if __name__ == "__main__":
    main()
