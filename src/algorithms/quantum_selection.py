import math
import random
from typing import List, Tuple, Literal, Dict

from qiskit import transpile, QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit_aer import AerSimulator
from qiskit.circuit.library import PhaseOracleGate, QFTGate, PhaseOracle, GroverOperator

from src.algorithms.grover.grover_optimized import GroverAlgorithmOptimized

def _create_comparison_oracle_string(
    arr: List[int],
    value: int,
    num_qubits: int,
    operator: Literal['<', '==', '>']
) -> Tuple[str, int]:

    clauses = []
    search_space = 2 ** num_qubits

    for i in range(search_space):
        if i >= len(arr):
            continue

        condition_met = False
        if operator == '<' and arr[i] < value:
            condition_met = True
        elif operator == '==' and arr[i] == value:
            condition_met = True
        elif operator == '>' and arr[i] > value:
            condition_met = True

        if condition_met:
            binary_string = format(i, f'0{num_qubits}b')
            terms = [f'x{num_qubits - 1 - j}' if bit == '1' else f'~x{num_qubits - 1 - j}' for j, bit in enumerate(binary_string)]
            clauses.append(f"({' & '.join(terms)})")

    if not clauses:
        return "", 0

    return ' | '.join(clauses), len(clauses)

def _run_grover_search(
    logic_string: str,
    simulator: AerSimulator,
    shots: int = 1024,
    num_solutions: int = None
) -> Dict[int, int]:

    if not logic_string:
        return {}

    oracle = PhaseOracleGate(logic_string)

    grover = GroverAlgorithmOptimized(oracle)

    raw_results = grover.run_simulation(simulator, shots=shots, number_of_solutions=num_solutions)

    counts = {}
    for bitstring, count in raw_results.items():
        integer_key = int(bitstring, 2)
        counts[integer_key] = count

    return counts

# NOT WORKING YET!
def _run_quantum_counting(
        logic_string: str,
        num_qubits: int,
        simulator: AerSimulator,
        num_counting_qubits: int = None
) -> int:
    if num_counting_qubits is None:
        num_counting_qubits = num_qubits + 3

    m = num_counting_qubits
    N = 2 ** num_qubits

    oracle = PhaseOracle(logic_string)

    if oracle.num_qubits < num_qubits:
        padded_oracle = QuantumCircuit(num_qubits)
        padded_oracle.append(oracle.to_instruction(), list(range(oracle.num_qubits)))
        oracle_gate = padded_oracle
    else:
        oracle_gate = oracle

    grover_op = GroverOperator(oracle_gate)

    qr_count = QuantumRegister(m, 'count')
    qr_state = QuantumRegister(num_qubits, 'state')
    cr_count = ClassicalRegister(m, 'c')
    qc = QuantumCircuit(qr_count, qr_state, cr_count)

    qc.h(qr_count)
    qc.h(qr_state)

    for j in range(m):
        iterations = 2 ** j
        c_grover_pow = grover_op.power(iterations).control(1)

        qc.append(c_grover_pow, [qr_count[j]] + qr_state[:])

    qc.append(QFTGate(m).inverse().to_instruction(), qr_count)

    qc.measure(qr_count, cr_count)
    compiled_qc = transpile(qc, simulator, optimization_level=2)

    job = simulator.run(compiled_qc, shots=1024)
    counts = job.result().get_counts()

    most_frequent_bitstring = max(counts, key=counts.get)

    if ' ' in most_frequent_bitstring:
        most_frequent_bitstring = most_frequent_bitstring.split()[0]

    decimal_value = int(most_frequent_bitstring, 2)

    phase = decimal_value / (2 ** m)

    M_float = N * (math.sin(math.pi * phase) ** 2)

    return round(M_float)

def quantum_find_minimum(arr: List[int], simulator: AerSimulator, shots: int = 2048) -> int:
    n = len(arr)
    if n == 0:
        raise ValueError("Input array cannot be empty.")

    num_qubits = (n - 1).bit_length()
    best_idx = random.randint(0, n - 1)

    for _ in range(int(2 * math.log2(n) + 5)):
        current_threshold = arr[best_idx]
        logic_string, num_solutions = _create_comparison_oracle_string(arr, current_threshold, num_qubits, '<')

        if num_solutions == 0:
            return arr[best_idx]

        counts = _run_grover_search(logic_string, simulator, shots, num_solutions=num_solutions)

        if not counts:
            break

        found_idx = max(counts, key=counts.get)

        if found_idx < len(arr) and arr[found_idx] < arr[best_idx]:
            best_idx = found_idx

    return arr[best_idx]

def quantum_find_kth_element(arr: List[int], k: int, simulator: AerSimulator, shots: int = 2048) -> int:
    n = len(arr)
    if not 0 <= k < n:
        raise ValueError("k is out of bounds for the given array.")

    num_qubits = (n - 1).bit_length()

    low = min(arr)
    high = max(arr)
    ans = high

    while low <= high:
        mid = (low + high) // 2

        logic_string, _ = _create_comparison_oracle_string(arr, mid + 1, num_qubits, '<')
        count_le_mid = _run_quantum_counting(logic_string, num_qubits, simulator)

        if count_le_mid >= k + 1:
            ans = mid
            high = mid - 1
        else:
            low = mid + 1
            
    return ans


def quantum_approximate_kth_element(
    arr: List[int],
    k: int,
    epsilon: float,
    simulator: AerSimulator
) -> int:
    n = len(arr)
    if not 0 <= k < n:
        raise ValueError("k is out of bounds.")

    num_qubits = (n - 1).bit_length()
    tolerance = int(epsilon * n)

    low = min(arr)
    high = max(arr)
    
    while low <= high:
        mid = (low + high) // 2

        logic_string, _ = _create_comparison_oracle_string(arr, mid + 1, num_qubits, '<')
        count = _run_quantum_counting(logic_string, num_qubits, simulator)

        if abs(count - k) <= tolerance:
            return mid

        if count < k:
            low = mid + 1
        else:
            high = mid - 1
            
    return low