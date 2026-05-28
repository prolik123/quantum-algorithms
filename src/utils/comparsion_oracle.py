from typing import List, Optional

from qiskit.circuit.library import PhaseOracleGate


def create_comparison_oracle(
    arr: List[int],
    value: int,
    num_qubits: int
) -> Optional[PhaseOracleGate]:

    clauses = []
    search_space = 2 ** num_qubits

    for i in range(search_space):
        if i >= len(arr):
            continue

        if arr[i] < value:
            binary_string = format(i, f'0{num_qubits}b')
            terms = [f'x{num_qubits - 1 - j}' if bit == '1' else f'~x{num_qubits - 1 - j}' for j, bit in enumerate(binary_string)]
            clauses.append(f"({' & '.join(terms)})")

    if not clauses:
        return None

    return PhaseOracleGate(' | '.join(clauses))