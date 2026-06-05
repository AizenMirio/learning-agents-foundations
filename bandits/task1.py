"""Bandit algorithms used in the learning-agents coursework."""

import math
import numpy as np

# Hint: math.log is much faster than np.log for scalars

class Algorithm:
    def __init__(self, num_arms, horizon):
        self.num_arms = num_arms
        self.horizon = horizon
    
    def give_pull(self):
        
        raise NotImplementedError
    
    def get_reward(self, arm_index, reward):
        raise NotImplementedError

# Example implementation of Epsilon Greedy algorithm
class Eps_Greedy(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # Extra member variables to keep track of the state
        self.eps = 0.1
        self.counts = np.zeros(num_arms)
        self.values = np.zeros(num_arms)
    
    def give_pull(self):
        if np.random.random() < self.eps:
            return np.random.randint(self.num_arms)
        else:
            return np.argmax(self.values)
    
    def get_reward(self, arm_index, reward):
        self.counts[arm_index] += 1
        n = self.counts[arm_index]
        value = self.values[arm_index]
        new_value = ((n - 1) / n) * value + (1 / n) * reward
        self.values[arm_index] = new_value

class UCB(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        self.counts = np.zeros(num_arms)
        self.means = np.zeros(num_arms)
    
    def give_pull(self):
        for arm_index in range(self.num_arms):
            if self.counts[arm_index] == 0:
                return arm_index  # Choose any arm with zero pulls

        t = np.sum(self.counts) + 1
        ucb_values = self.means + np.sqrt(2 * math.log(t) / (self.counts + 1e-6))
        return np.argmax(ucb_values)
        
    
    def get_reward(self, arm_index, reward):
        self.counts[arm_index] += 1
        n = self.counts[arm_index]
        value = self.means[arm_index]
        new_value = value + (reward - value) / n
        self.means[arm_index] = new_value


class KL_UCB(Algorithm):

    me = 1e-10
    log = math.log10

    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        self.counts = np.zeros(num_arms)
        self.means = np.zeros(num_arms)

    def divergence(self, p, q):
        # KL divergence between two Bernoulli distributions
        p = p - self.me * (2 * p - 1)
        q = q - self.me * (2 * q - 1)
        return p * self.log(p / q) + (1 - p) * self.log((1 - p) / (1 - q))

    def give_pull(self):
        for arm_index in range(self.num_arms):
            if self.counts[arm_index] == 0:
                return arm_index  # Choose any arm with zero pulls

        t = np.sum(self.counts) + 1
        q_precision = 10
        ucb_values = np.zeros(self.num_arms)
        for i in range(self.num_arms):
            p = self.means[i]
            q = p
            for precision in range(1, q_precision + 1):
                q1 = q + (1 - p) / 2**precision
                if self.divergence(p, q) * self.counts[i] < self.log(t):
                    q = q1
            ucb_values[i] = q
        
        return np.argmax(ucb_values)
    
    def get_reward(self, arm_index, reward):
        self.counts[arm_index] += 1
        n = self.counts[arm_index]
        value = self.means[arm_index]
        new_value = value + (reward - value) / n
        self.means[arm_index] = new_value

class Thompson_Sampling(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        self.successes = np.zeros(num_arms)
        self.failures = np.zeros(num_arms)
        self.samples = np.zeros(num_arms)
    
    def give_pull(self):
        for i in range(self.num_arms):
            self.samples[i] = np.random.beta(self.successes[i] + 1, self.failures[i] + 1)
        arm_index = np.argmax(self.samples)    
        return arm_index
    
    def get_reward(self, arm_index, reward):
        if reward == 1:
            self.successes[arm_index] += 1
        else:
            self.failures[arm_index] += 1
