import math

from qiskit import transpile, QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit.library import QFTGate, PhaseOracleGate, grover_operator
from qiskit_aer import AerSimulator


def quantum_counting(oracle: PhaseOracleGate, num_qubits: int, shots: int) -> int:

    if oracle is None:
        return 0

    num_counting_qubits = num_qubits + 3
    simulator = AerSimulator()
    m = num_counting_qubits
    N = 2 ** num_qubits

    if oracle.num_qubits < num_qubits:
        padded_oracle = QuantumCircuit(num_qubits)
        padded_oracle.append(oracle, list(range(oracle.num_qubits)))
        oracle_gate = padded_oracle
    else:
        oracle_gate = oracle

    grover_op = grover_operator(oracle_gate)

    qr_count = QuantumRegister(m, 'count')
    qr_state = QuantumRegister(num_qubits, 'state')
    cr_count = ClassicalRegister(m, 'c')
    qc = QuantumCircuit(qr_count, qr_state, cr_count)

    qc.h(qr_count)
    qc.h(qr_state)

    for j in range(m):
        iterations = 2 ** j
        c_grover_pow = grover_op.power(iterations).control(1, annotated=False)
        qc.append(c_grover_pow, [qr_count[j]] + qr_state[:])

    qc.append(QFTGate(m).inverse(), qr_count)
    qc.measure(qr_count, cr_count)

    compiled_qc = transpile(qc, simulator)
    job = simulator.run(compiled_qc, shots=shots)
    counts = job.result().get_counts()

    most_frequent_bitstring = max(counts, key=counts.get)
    if ' ' in most_frequent_bitstring:
        most_frequent_bitstring = most_frequent_bitstring.split()[0]

    decimal_value = int(most_frequent_bitstring, 2)
    phase = decimal_value / (2 ** m)

    # Calculate M using the phase estimation formula
    M_float = N * (math.sin(math.pi * phase) ** 2)

    return round(M_float)