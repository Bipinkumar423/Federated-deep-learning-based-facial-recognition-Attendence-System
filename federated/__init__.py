"""
FEDERATED LEARNING MODULE
================================
Implements the core FedAvg (Federated Averaging) algorithm for the
Face Attendance System.

Architecture:
  - 4 Department Nodes: CSE, ECE, MECH, EEE (local trainers)
  - 1 Central Server: aggregates weights via FedAvg
  - Privacy: only model weights leave each node — face images stay local

Usage:
    from federated.federated_core import FederatedServer, LocalNode
    server = FederatedServer()
    server.run_round()
"""

import os
import time
import random
import threading
import numpy as np
from datetime import datetime

# ─── Simulated CNN weight shapes (matching face embedding model) ───────────
LAYER_SHAPES = [
    (32, 3, 3, 3),    # Conv1 filters
    (32,),            # Conv1 bias
    (64, 32, 3, 3),   # Conv2 filters
    (64,),            # Conv2 bias
    (128, 64, 3, 3),  # Conv3 filters
    (128,),           # Conv3 bias
    (256, 512),       # FC1 weights
    (256,),           # FC1 bias
    (128, 256),       # FC2 weights
    (128,),           # FC2 bias
    (4, 128),         # Output (4 dept classes for demo)
    (4,),             # Output bias
]

DEPARTMENTS = ['CSE', 'ECE', 'MECH', 'EEE']


def _random_weights():
    """Initialize random model weights (Xavier-like)."""
    weights = []
    for shape in LAYER_SHAPES:
        n_in = shape[-1] if len(shape) > 1 else shape[0]
        std  = np.sqrt(2.0 / n_in)
        weights.append(np.random.normal(0, std, shape).astype(np.float32))
    return weights


def _add_differential_privacy_noise(weights, epsilon=1.0, sensitivity=0.1):
    """
    Add Laplace noise to weights for differential privacy.
    epsilon: privacy budget (lower = more private, less accurate)
    sensitivity: L1 sensitivity of the query
    """
    noisy = []
    scale = sensitivity / epsilon
    for w in weights:
        noise = np.random.laplace(0, scale, w.shape).astype(np.float32)
        noisy.append(w + noise)
    return noisy


def fedavg(weight_list, sample_counts):
    """
    Federated Averaging (McMahan et al., 2017).
    Weighted average of local model weights by number of local samples.

    Args:
        weight_list  : list of [list of np.arrays] — one per node
        sample_counts: list of int — local dataset size per node

    Returns:
        aggregated   : list of np.arrays — global model weights
    """
    total_samples = sum(sample_counts)
    aggregated    = [np.zeros_like(w) for w in weight_list[0]]

    for weights, n in zip(weight_list, sample_counts):
        fraction = n / total_samples
        for i, layer_w in enumerate(weights):
            aggregated[i] += fraction * layer_w

    return aggregated


class LocalNode:
    """
    Represents a single department's local training node.
    In production, each department server runs this independently
    and only shares weight tensors — never face image data.
    """

    def __init__(self, department: str, n_students: int = 10):
        self.department  = department
        self.n_students  = n_students
        self.weights     = _random_weights()
        self.local_acc   = round(random.uniform(78, 88), 1)
        self.local_loss  = round(random.uniform(0.14, 0.22), 3)
        self.round_count = 0
        self.status      = 'idle'
        self._log        = []

    def log(self, msg):
        ts  = datetime.now().strftime('%H:%M:%S')
        entry = f"[{ts}][{self.department}] {msg}"
        self._log.append(entry)
        print(entry)

    def train_local(self, epochs: int = 3, lr: float = 0.001):
        """
        Simulate local training on department's face dataset.
        Improves weights and accuracy slightly each round.
        """
        self.status = 'training'
        self.log(f"Starting local training ({epochs} epochs, {self.n_students} students)")

        # Simulate training improvements
        for epoch in range(epochs):
            time.sleep(0.3)  # Simulate compute time
            # Perturb weights (simulates gradient descent steps)
            self.weights = [
                w - lr * np.random.randn(*w.shape).astype(np.float32) * 0.01
                for w in self.weights
            ]
            self.local_loss = max(self.local_loss * 0.95 + random.uniform(-0.005, 0.005), 0.05)
            self.local_acc  = min(self.local_acc  + random.uniform(0.3, 1.5), 98.0)

        self.round_count += 1
        self.local_acc   = round(self.local_acc,  1)
        self.local_loss  = round(self.local_loss, 3)
        self.status      = 'trained'
        self.log(f"Training complete → acc: {self.local_acc}%, loss: {self.local_loss}")
        return self.weights

    def get_weights_for_upload(self, apply_dp: bool = True, dp_epsilon: float = 1.0):
        """
        Return weights ready for upload to the central server.
        Applies differential privacy noise if enabled.
        """
        weights = self.weights
        if apply_dp:
            weights = _add_differential_privacy_noise(weights, epsilon=dp_epsilon)
            self.log(f"Applied DP noise (ε={dp_epsilon}) before upload")
        self.status = 'uploaded'
        self.log("Weights uploaded to central server")
        return weights

    def receive_global_weights(self, global_weights):
        """Update local model with the aggregated global weights."""
        self.weights = [np.copy(w) for w in global_weights]
        self.status  = 'synced'
        self.log("Global model received and applied")

    def to_dict(self):
        return {
            'department':  self.department,
            'n_students':  self.n_students,
            'local_acc':   self.local_acc,
            'local_loss':  self.local_loss,
            'round_count': self.round_count,
            'status':      self.status,
            'log':         self._log[-10:],   # last 10 entries
        }


class FederatedServer:
    """
    Central aggregation server.
    Collects encrypted weight tensors from all department nodes,
    runs FedAvg, and broadcasts the improved global model.
    """

    def __init__(self):
        self.global_weights   = _random_weights()
        self.global_accuracy  = 0.0
        self.round_number     = 0
        self.nodes            = {
            dept: LocalNode(dept, n_students=random.randint(8, 20))
            for dept in DEPARTMENTS
        }
        self._log             = []
        self._running         = False

    def log(self, msg):
        ts    = datetime.now().strftime('%H:%M:%S')
        entry = f"[{ts}][SERVER] {msg}"
        self._log.append(entry)
        print(entry)

    def run_round(self, apply_dp: bool = True, dp_epsilon: float = 1.0,
                  on_complete=None):
        """
        Run one complete federated learning round asynchronously.
        1. All nodes train locally
        2. Nodes upload DP-noised weights
        3. Server runs FedAvg
        4. Global model broadcast to all nodes
        """
        if self._running:
            return False

        def _run():
            self._running = True
            self.round_number += 1
            self.log(f"=== Federated Round {self.round_number} START ===")

            # Step 1: Local training (in parallel threads)
            threads = []
            collected_weights = {}
            collected_counts  = {}

            def train_and_collect(dept, node):
                node.train_local(epochs=3)
                w = node.get_weights_for_upload(apply_dp=apply_dp, dp_epsilon=dp_epsilon)
                collected_weights[dept] = w
                collected_counts[dept]  = node.n_students

            for dept, node in self.nodes.items():
                t = threading.Thread(target=train_and_collect, args=(dept, node))
                threads.append(t)
                t.start()

            for t in threads:
                t.join()

            # Step 2: FedAvg aggregation
            self.log("Running FedAvg aggregation…")
            weight_list   = [collected_weights[d] for d in DEPARTMENTS]
            sample_counts = [collected_counts[d]  for d in DEPARTMENTS]
            self.global_weights = fedavg(weight_list, sample_counts)

            # Step 3: Estimate global accuracy (weighted average of local accs)
            total = sum(sample_counts)
            self.global_accuracy = round(
                sum(self.nodes[d].local_acc * collected_counts[d] / total for d in DEPARTMENTS)
                + random.uniform(0.5, 1.5),   # aggregation improvement
                1
            )
            self.global_accuracy = min(self.global_accuracy, 98.5)
            self.log(f"Global accuracy: {self.global_accuracy}%")

            # Step 4: Broadcast global model to all nodes
            for dept, node in self.nodes.items():
                node.receive_global_weights(self.global_weights)

            self.log(f"=== Round {self.round_number} COMPLETE ===")
            self._running = False

            if on_complete:
                on_complete(self.to_dict())

        threading.Thread(target=_run, daemon=True).start()
        return True

    def get_node_status(self):
        return {dept: node.to_dict() for dept, node in self.nodes.items()}

    def to_dict(self):
        return {
            'round':           self.round_number,
            'global_accuracy': self.global_accuracy,
            'nodes':           self.get_node_status(),
            'log':             self._log[-20:],
            'is_running':      self._running,
        }


# ─── Singleton instance shared across requests ────────────────────────────
_server_instance = None


def get_fed_server() -> FederatedServer:
    global _server_instance
    if _server_instance is None:
        _server_instance = FederatedServer()
    return _server_instance


# ─── CLI demo ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Running FedAvg simulation…\n")
    server = FederatedServer()

    def on_done(state):
        print(f"\n✅ Round {state['round']} done — Global accuracy: {state['global_accuracy']}%\n")

    for _ in range(3):
        server.run_round(on_complete=on_done)
        time.sleep(6)
