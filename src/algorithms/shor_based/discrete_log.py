import math
import time
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit.library import QFTGate

from src.algorithms.mod_mult_utils.mod_mult_builder import ModMultBuilder
from src.algorithms.mod_mult_utils.n3_mod_mult_builder import N3ModMultBuilder
from src.algorithms.mod_mult_utils.n4_mod_mult_builder import N4ModMultBuilder
from src.algorithms.mod_mult_utils.unitary_mod_mult import UnitaryModMultBuilder


class DiscreteLogAlgorithm:

    def __init__(self, g: int, y: int, p: int, mult_builder: ModMultBuilder):
        self.g = g
        self.y = y
        self.p = p
        self.mult_builder = mult_builder

        self.r = p - 1

        self.n_target = math.ceil(math.log2(self.p))
        self.n_control = math.ceil(math.log2(self.r)) + 2

        self.reg_a = QuantumRegister(self.n_control, 'a')
        self.reg_b = QuantumRegister(self.n_control, 'b')
        self.reg_x = QuantumRegister(self.n_target, 'x')

        self.cr_a = ClassicalRegister(self.n_control, 'meas_a')
        self.cr_b = ClassicalRegister(self.n_control, 'meas_b')

    def build_circuit(self) -> QuantumCircuit:
        extra_regs = self.mult_builder.get_extra_registers(self.n_target)

        qc = QuantumCircuit(self.reg_a, self.reg_b, self.reg_x, *extra_regs, self.cr_a, self.cr_b)

        qc.h(self.reg_a)
        qc.h(self.reg_b)
        qc.x(self.reg_x[0])

        for i in range(self.n_control):
            power = 2 ** i
            mult_gate = self.mult_builder.build_controlled_gate(self.g, self.p, power, self.n_target)

            qubits_to_attach = [self.reg_a[i]] + self.reg_x[:]
            for reg in extra_regs:
                qubits_to_attach += reg[:]

            qc.append(mult_gate, qubits_to_attach)

        y_inv = pow(self.y, -1, self.p)
        for i in range(self.n_control):
            power = 2 ** i
            mult_gate = self.mult_builder.build_controlled_gate(y_inv, self.p, power, self.n_target)

            qubits_to_attach = [self.reg_b[i]] + self.reg_x[:]
            for reg in extra_regs:
                qubits_to_attach += reg[:]

            qc.append(mult_gate, qubits_to_attach)

        qc.append(QFTGate(self.n_control).inverse(), self.reg_a)
        qc.append(QFTGate(self.n_control).inverse(), self.reg_b)

        qc.measure(self.reg_a, self.cr_a)
        qc.measure(self.reg_b, self.cr_b)

        return qc


def solve_discrete_log(g: int, y: int, p: int, mode="unitary",
                       shots: int = 1024, max_attempts: int = 5, is_debug: bool = False) -> int:
    def _debug(msg):
        if is_debug: print(msg)

    _debug(f"\n=== Solving Discrete Log: {g}^x = {y} (mod {p}) ===")

    if mode == "unitary":
        mod_builder = UnitaryModMultBuilder()
    elif mode == "n4":
        mod_builder = N4ModMultBuilder()
    elif mode == "n3":
        mod_builder = N3ModMultBuilder()
    else:
        raise ValueError("Mode must be 'unitary', 'n4' or 'n3'")

    for _ in range(max_attempts):
        start_time = time.time()
        algorithm = DiscreteLogAlgorithm(g, y, p, mod_builder)
        qc = algorithm.build_circuit()
        _debug(f"Circuit built in {time.time() - start_time:.2f}s (Raw Depth: {qc.depth()})")

        simulator = AerSimulator()
        start_time = time.time()

        compiled_qc = transpile(qc, simulator)
        _debug(f"Transpilation done in {time.time() - start_time:.2f}s (Optimized Depth: {compiled_qc.depth()})")

        job = simulator.run(compiled_qc, shots=shots)
        counts = job.result().get_counts()

        r = p - 1
        n_control = algorithm.n_control
        N_pow = 2 ** n_control
        meas_b_str, meas_a_str = (max(counts, key=counts.get)).split()

        c2 = int(meas_b_str, 2)
        c1 = int(meas_a_str, 2)

        k2 = round((c2 * r) / N_pow) % r
        k1 = round((c1 * r) / N_pow) % r

        if k1 == 0:
            continue

        target = (-k2) % r
        g_gcd = math.gcd(k1, r)
        max_allowed_gcd = 2 * math.ceil(math.log2(p)) + 1

        if g_gcd > max_allowed_gcd:
            _debug(
                f"  > Discarding measurement: g_gcd ({g_gcd}) exceeds dynamic threshold ({max_allowed_gcd}). Retrying...")
            continue

        if target % g_gcd != 0:
            continue

        k1_prime = k1 // g_gcd
        target_prime = target // g_gcd
        r_prime = r // g_gcd

        try:
            k1_inv = pow(k1_prime, -1, r_prime)
        except ValueError:
            continue

        base_x = (target_prime * k1_inv) % r_prime

        for i in range(g_gcd):
            x_candidate = base_x + i * r_prime

            if pow(g, x_candidate, p) == y:
                _debug(f"  > SUCCESS: Found x = {x_candidate} (c1={c1}, c2={c2} -> mapped to k1={k1}, k2={k2})")
                return x_candidate

    _debug("  > FAILED: Could not find a valid order 'x' for the provided measurements.")
    return None