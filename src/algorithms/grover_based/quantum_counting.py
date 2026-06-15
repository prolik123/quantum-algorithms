import math
from qiskit import transpile, QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit.library import QFTGate, PhaseOracleGate, grover_operator
from qiskit_aer import AerSimulator

def _quantum_counting_core(oracle: PhaseOracleGate, num_qubits: int, m: int, shots: int) -> float:
    N = 2 ** num_qubits
    simulator = AerSimulator()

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

    return N * (math.sin(math.pi * phase) ** 2)


def quantum_counting(oracle: PhaseOracleGate, num_qubits: int, shots: int = 1024) -> int:
    if oracle is None:
        return 0

    N = 2 ** num_qubits
    m_estimate = math.ceil(num_qubits / 2) + 1
    M_rough = _quantum_counting_core(oracle, num_qubits, m_estimate, shots)

    if M_rough <= 0.5:
        return 0
    if M_rough >= N - 0.5:
        return N

    required_precision = 4 * math.pi * math.sqrt(M_rough * (N - M_rough))
    m_exact = math.ceil(math.log2(required_precision))

    if m_exact <= m_estimate:
        return round(M_rough)

    M_exact = _quantum_counting_core(oracle, num_qubits, m_exact, shots)

    return round(M_exact)