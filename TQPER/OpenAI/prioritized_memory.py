import random
import numpy as np
from OpenAI.SumTree import SumTree

class Memory:
    e = 0.01
    a = 0.0
    beta = 0.0
    beta_increment_per_sampling = 0.001

    def __init__(self, capacity, alpha=None):
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = self.a if alpha is None else alpha

    def _get_priority(self, error):
        return (np.abs(error) + self.e) ** self.alpha

    def add(self, error, sample):
        p = self._get_priority(error)
        self.tree.add(p, sample)

    def sample(self, n):
        batch = []
        idxs = []
        segment = self.tree.total() / n
        priorities = []

        self.beta = 0

        for i in range(n):
            a = segment * i
            b = segment * (i + 1)

            s = random.uniform(a, b)
            (idx, p, data) = self.tree.get(s)
            priorities.append(p)
            batch.append(data)
            idxs.append(idx)

        sampling_probabilities = np.asarray(priorities) / self.tree.total()
        is_weight = (self.tree.n_entries * sampling_probabilities + 1e-6) ** (-self.beta)
        is_weight /= is_weight.max()

        return batch, idxs, is_weight
    
    def update(self, idx, error):
        p = self._get_priority(error)
        self.tree.update(idx, p)

    def memory_length(self):
        return self.tree.n_entries
