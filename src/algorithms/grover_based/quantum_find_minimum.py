import math
import random
from typing import List

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import grover_operator
from qiskit_aer import AerSimulator

from src.utils.comparsion_oracle import create_comparison_oracle


def quantum_find_minimum(arr: List[int], shots: int = 1024) -> int:
    n = len(arr)
    if n == 0:
        raise ValueError("Input array cannot be empty.")

    simulator = AerSimulator()
    num_qubits = (n - 1).bit_length()

    # Choose initial random pivot
    best_idx = random.randint(0, n - 1)
    sqrt = math.sqrt(n)
    max_total_iterations = math.ceil(22.5 * math.ceil(sqrt) + 1.4 * (math.ceil(math.log2(n)) ** 2))
    total_iterations = 0
    m = 1.0
    while total_iterations < max_total_iterations:
        current_threshold = arr[best_idx]

        oracle = create_comparison_oracle(arr, current_threshold, num_qubits)

        if oracle is None:
            break

        grover_op = grover_operator(oracle)

        found = False

        # The BBHT Inner Loop
        while not found and total_iterations < max_total_iterations:
            k = random.randint(1, math.floor(m))

            total_iterations += k

            if total_iterations >= max_total_iterations:
                break

            qc = QuantumCircuit(num_qubits)
            qc.h(range(num_qubits))

            if k > 0:
                for _ in range(k):
                    qc.append(grover_op, range(num_qubits))

            qc.measure_all()

            compiled_circuit = transpile(qc, simulator)
            result = simulator.run(compiled_circuit, shots=shots).result()
            counts = result.get_counts()

            if not counts:
                m = min(1.2 * m, sqrt)
                continue

            best_bitstring = max(counts, key=counts.get)
            found_idx = int(best_bitstring, 2)

            if found_idx < len(arr) and arr[found_idx] < current_threshold:
                best_idx = found_idx
                found = True
            else:
                m = min(1.2 * m, sqrt)

    return arr[best_idx]