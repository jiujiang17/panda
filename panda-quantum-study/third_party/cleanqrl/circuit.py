"""Unmodified circuit from FhG-IISB/cleanqrl at 9140efb2fa5813f057e40a0c0f2481f3152ac528.
Copyright (c) 2025 CleanQRL developers. See LICENSE and LICENSE.md.
Adaptation: extracted only this function and its PennyLane import.
"""
import pennylane as qml


def parameterized_quantum_circuit(
    x,
    input_scaling,
    weights,
    num_qubits,
    num_layers,
    num_actions,
    observation_size,
    agent_type,
):
    for layer in range(num_layers):
        for i in range(observation_size):
            qml.RY(input_scaling[layer, i] * x[:, i], wires=[i])
            qml.RZ(input_scaling[layer, i + observation_size] * x[:, i], wires=[i])

        for i in range(num_qubits):
            qml.RZ(weights[layer, i], wires=[i])

        for i in range(num_qubits):
            qml.RY(weights[layer, i + num_qubits], wires=[i])

        if num_qubits == 2:
            qml.CNOT(wires=[0, 1])
        else:
            for i in range(num_qubits):
                qml.CNOT(wires=[i, (i + 1) % num_qubits])

    if agent_type == "actor":
        return [qml.expval(qml.PauliZ(wires=i)) for i in range(num_actions)]
    elif agent_type == "critic":
        return [qml.expval(qml.PauliZ(0))]
