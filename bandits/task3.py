"""Bandit algorithm variant for a faulty-feedback setting."""

import numpy as np

class FaultyBanditsAlgo:
    def __init__(self, num_arms, horizon, fault):
        self.num_arms = num_arms
        self.horizon = horizon
        self.fault = fault # probability that the bandit returns a faulty pull
        self.successes = np.zeros(num_arms)
        self.failures = np.zeros(num_arms)
        self.samples = np.zeros(num_arms)
    
    def give_pull(self):
        for i in range(self.num_arms):
            self.samples[i] = np.random.beta(self.successes[i] + 1, self.failures[i] + 1)
        arm_index = np.argmax(self.samples)    
        return arm_index 
    
    def get_reward(self, arm_index, reward):
        if np.random.random() < 1 - self.fault:
            if reward == 1:
                self.successes[arm_index] += 1
            else:
                self.failures[arm_index] += 1
