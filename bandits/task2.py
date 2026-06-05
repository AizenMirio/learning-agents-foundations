"""Simulation harness and plotting utilities for the bandit experiments."""

import argparse
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
from multiprocessing import Pool

from task1 import Eps_Greedy, KL_UCB, UCB


RESULTS_DIR = Path(__file__).resolve().parent / "results"


class BernoulliArmTask2:
    def __init__(self, p):
        self.p = p

    def pull(self, num_pulls=None):
        return np.random.binomial(1, self.p, num_pulls)


class BernoulliBanditTask2:
    def __init__(self, probs=None):
        if probs is None:
            probs = [0.3, 0.5, 0.7]
        self.__arms = [BernoulliArmTask2(p) for p in probs]
        self.__max_p = max(probs)
        self.__regret = 0

    def pull(self, index):
        reward = self.__arms[index].pull()
        self.__regret += self.__max_p - reward
        return reward

    def regret(self):
        return self.__regret

    def num_arms(self):
        return len(self.__arms)


def single_sim_task2(seed=0, algo_class=Eps_Greedy, probs=None, horizon=1000):
    if probs is None:
        probs = [0.3, 0.5, 0.7]
    probs = list(probs)
    np.random.seed(seed)
    np.random.shuffle(probs)
    bandit = BernoulliBanditTask2(probs=probs)
    algo_inst = algo_class(num_arms=len(probs), horizon=horizon)
    for _ in range(horizon):
        arm_to_be_pulled = algo_inst.give_pull()
        reward = bandit.pull(arm_to_be_pulled)
        algo_inst.get_reward(arm_index=arm_to_be_pulled, reward=reward)
    return bandit.regret()


def simulate_task2(algorithm, probs, horizon, num_sims=50):
    """Estimate mean regret for a Bernoulli bandit at a given horizon."""

    def multiple_sims(num_sims=50):
        num_workers = min(10, num_sims)
        sim_args = [(i, algorithm, probs, horizon) for i in range(num_sims)]
        if num_workers <= 1:
            return [single_sim_task2(*args) for args in sim_args]

        try:
            with Pool(num_workers) as pool:
                sim_out = pool.starmap(single_sim_task2, sim_args)
        except PermissionError:
            sim_out = [single_sim_task2(*args) for args in sim_args]
        return sim_out

    sim_out = multiple_sims(num_sims)
    regrets = np.mean(sim_out)

    return regrets

def task2_part_a(algorithm, horizon, fixed_p1, p2s, num_sims=50):
    """Measure regret while varying the gap between a fixed best arm and p2."""
    regrets = []
    for p2 in p2s:
        probs = [fixed_p1, p2]
        regret = simulate_task2(algorithm, probs, horizon, num_sims)
        regrets.append(regret)
    return regrets


def task2_part_b(algorithm, horizon, p2s, num_sims=50):
    """Measure regret while keeping the gap between p1 and p2 fixed at 0.1."""
    regrets = []
    for p2 in p2s:
        p1 = p2 + 0.1
        probs = [p1, p2]
        regret = simulate_task2(algorithm, probs, horizon, num_sims)
        regrets.append(regret)
    return regrets


def build_parser():
    parser = argparse.ArgumentParser(description="Run bandit regret experiments and save plots.")
    parser.add_argument("--horizon", type=int, default=30000)
    parser.add_argument("--num-sims", type=int, default=50)
    parser.add_argument("--p1", type=float, default=0.9)
    parser.add_argument("--p2-step", type=float, default=0.05)
    return parser


def save_plot(filename, p2s, regrets, label, title):
    RESULTS_DIR.mkdir(exist_ok=True)
    plt.plot(p2s, regrets, label=label)
    plt.xlabel("p2")
    plt.ylabel("Average regret")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename)
    plt.clf()


if __name__ == '__main__':
    args = build_parser().parse_args()
    p2s = np.arange(0, args.p1 + 0.0001, args.p2_step)
    timestamp = time.strftime("%Y%m%d-%H%M%S")

    task2a_regrets = task2_part_a(UCB, args.horizon, args.p1, p2s, args.num_sims)
    ucb_regrets = task2_part_b(UCB, args.horizon, p2s, args.num_sims)
    kl_ucb_regrets = task2_part_b(KL_UCB, args.horizon, p2s, args.num_sims)

    save_plot(
        f"task2A_ucb_{timestamp}.png",
        p2s,
        task2a_regrets,
        "UCB",
        "Task 2A: regret vs p2 with fixed p1",
    )
    save_plot(
        f"task2B_ucb_{timestamp}.png",
        p2s,
        ucb_regrets,
        "UCB",
        "Task 2B: regret vs p2 with fixed arm gap",
    )
    save_plot(
        f"task2B_klucb_{timestamp}.png",
        p2s,
        kl_ucb_regrets,
        "KL-UCB",
        "Task 2B: regret vs p2 with fixed arm gap",
    )

    print(f"Saved plots to {RESULTS_DIR}")
 
