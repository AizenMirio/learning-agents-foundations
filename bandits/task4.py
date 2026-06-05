"""Bandit algorithm variant for a two-source multi-bandit setting."""

import numpy as np


class MultiBanditsAlgo:
    def __init__(self, num_arms, horizon):
        self.num_arms = num_arms
        self.horizon = horizon
        self.successes1 = np.zeros(num_arms)
        self.failures1 = np.zeros(num_arms)
        self.samples = np.zeros(num_arms)
        self.successes2 = np.zeros(num_arms)
        self.failures2 = np.zeros(num_arms)
    
    def give_pull(self):
        for i in range(self.num_arms):
            self.samples[i] = np.random.beta(self.successes1[i] + 1, self.failures1[i] + 1)
            self.samples[i] += np.random.beta(self.successes2[i] + 1, self.failures2[i] + 1)
        arm_index = np.argmax(self.samples)    
        return arm_index 
    
    def get_reward(self, arm_index, set_pulled, reward):
        if set_pulled == 0:
            if reward == 1:
                self.successes1[arm_index] += 1
            else:
                self.failures1[arm_index] += 1
        else:
            if reward == 1:
                self.successes2[arm_index] += 1
            else:
                self.failures2[arm_index] += 1
