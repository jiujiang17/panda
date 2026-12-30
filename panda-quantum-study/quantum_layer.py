"""B 组观测的量子价值分支。电路本体见 third_party/cleanqrl/circuit.py。"""
import math

import pennylane as qml
import torch
from torch import nn

from third_party.cleanqrl.circuit import parameterized_quantum_circuit


class QuantumCritic(nn.Module):
    def __init__(self, features=13, qubits=4, layers=2):
        super().__init__()
        self.qubits, self.layers = qubits, layers
        self.encoder = nn.Linear(features, qubits)
        self.input_scaling = nn.Parameter(torch.ones(layers, 2 * qubits))
        self.weights = nn.Parameter(torch.empty(layers, 2 * qubits).uniform_(-math.pi, math.pi))
        self.circuit = qml.QNode(
            parameterized_quantum_circuit, qml.device("default.qubit", wires=qubits),
            interface="torch", diff_method="backprop",
        )

    def forward(self, observations):
        angles = torch.atan(self.encoder(observations))
        # 上游 critic 分支只测第 0 个比特，不使用 num_actions。
        result = self.circuit(angles, self.input_scaling, self.weights,
                              self.qubits, self.layers, 7, self.qubits, "critic")
        return torch.stack(result, dim=1).to(observations.dtype)
