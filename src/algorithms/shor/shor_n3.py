from qiskit import QuantumCircuit, QuantumRegister
from src.algorithms.shor.shor_base import ShorsQuantumAlgorithmBase


class ShorN3Algorithm(ShorsQuantumAlgorithmBase):
    def __init__(self, a, N):
        super().__init__(a, N)
        self.accum_reg = QuantumRegister(self.n_target + 1, 'accum')
        self.carry_reg = QuantumRegister(self.n_target + 1, 'carry')
        self.aux_reg = QuantumRegister(1, 'aux')

    def _get_extra_registers(self):
        return [self.accum_reg, self.carry_reg, self.aux_reg]

    @classmethod
    def _rca_add_constant(cls, num_qubits, constant):
        if constant < 0:
            constant = (2 ** num_qubits) + constant

        target = QuantumRegister(num_qubits, 'target')
        carry = QuantumRegister(num_qubits, 'carry')
        qc = QuantumCircuit(target, carry, name=f"+{constant}_RCA")
        return qc.to_gate()

    @classmethod
    def _rca_mod_add(cls, num_qubits, a, N):
        ctrl = QuantumRegister(1, 'ctrl')
        target = QuantumRegister(num_qubits, 'target')
        carry = QuantumRegister(num_qubits, 'carry')
        aux = QuantumRegister(1, 'aux')

        qc = QuantumCircuit(ctrl, target, carry, aux, name=f"+{a} mod {N}")

        add_a = cls._rca_add_constant(num_qubits, a).control(1)
        sub_N = cls._rca_add_constant(num_qubits, -N)
        add_N = cls._rca_add_constant(num_qubits, N).control(1)
        sub_a = cls._rca_add_constant(num_qubits, -a).control(1)

        qc.append(add_a, [ctrl[0]] + target[:] + carry[:])

        qc.append(sub_N, target[:] + carry[:])

        qc.cx(target[-1], aux[0])

        qc.append(add_N, [aux[0]] + target[:] + carry[:])

        qc.append(sub_a, [ctrl[0]] + target[:] + carry[:])
        qc.x(target[-1])
        qc.cx(target[-1], aux[0])
        qc.x(target[-1])
        qc.append(add_a, [ctrl[0]] + target[:] + carry[:])

        return qc.to_gate()

    @classmethod
    def _c_mod_mult(cls, num_qubits, a, N):
        ctrl = QuantumRegister(1, 'ctrl')
        x_reg = QuantumRegister(num_qubits, 'x')

        accum = QuantumRegister(num_qubits + 1, 'accum')
        carry = QuantumRegister(num_qubits + 1, 'carry')
        aux = QuantumRegister(1, 'aux')

        qc = QuantumCircuit(ctrl, x_reg, accum, carry, aux, name=f"*{a} mod {N}")

        for i in range(num_qubits):
            shifted_a = (a * (2 ** i)) % N
            mod_adder = cls._rca_mod_add(num_qubits + 1, shifted_a, N).control(1)
            qc.append(mod_adder, [ctrl[0], x_reg[i]] + accum[:] + carry[:] + [aux[0]])

        return qc.to_gate()

    def _apply_controlled_mod_mult(self, qc, i):
        a_pow_mod = pow(self.a, 2 ** i, self.N)

        multiplier = self._c_mod_mult(self.n_target, a_pow_mod, self.N)
        qc.append(multiplier,
                  [self.count_reg[i]] + self.x_reg[:] + self.accum_reg[:] + self.carry_reg[:] + [self.aux_reg[0]])

        for j in range(self.n_target):
            qc.cswap(self.count_reg[i], self.x_reg[j], self.accum_reg[j])

        a_inv = pow(a_pow_mod, -1, self.N)
        inv_multiplier = self._c_mod_mult(self.n_target, a_inv, self.N).inverse()
        qc.append(inv_multiplier,
                  [self.count_reg[i]] + self.x_reg[:] + self.accum_reg[:] + self.carry_reg[:] + [self.aux_reg[0]])