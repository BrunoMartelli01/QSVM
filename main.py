from qiskit.circuit.library import  pauli_feature_map
from qiskit.circuit.library import zz_feature_map, z_feature_map
from qiskit_aer.primitives import SamplerV2
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.state_fidelities import ComputeUncompute
from enum import Enum
from qiskit_aer import AerSimulator
from datasetWine import get_dataset_wine
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report

from dataset import get_dataset

from qsvm import QASVM

class FeatureMapKind(Enum):
    PAULI_X_Y_Z = 4
    ZMAP = 0
    ZZMAP = 1
    SU2RR = 2
    SU2HR = 3
def su2_feature_map_hr(feature_dimension, reps, entanglement):
    x = ParameterVector('x', feature_dimension)
    qc = QuantumCircuit(feature_dimension)
    for _ in range(reps):
        for i in range(feature_dimension):
            qc.h(i)
            qc.rz(x[i], i)
            qc.ry(x[i], i)
        qc = entangle(qc, entanglement)
        for i in range(feature_dimension):
            qc.rz(x[i], i)
    return qc


def su2_feature_map_rr(feature_dimension, reps, entanglement):
    x = ParameterVector('x', feature_dimension)
    qc = QuantumCircuit(feature_dimension)
    for _ in range(reps):
        for i in range(feature_dimension):
            qc.ry(x[i], i)
            qc.rz(x[i], i)
        qc = entangle(qc, entanglement)
        for i in range(feature_dimension):
            qc.ry(x[i], i)
            qc.rz(x[i], i)
    return qc


def entangle(qc, entanglement):
    if entanglement == "linear":
        for i in range(qc.num_qubits - 1):
            qc.cx(i, i + 1)
    elif entanglement == "circular":
        qc.cx(qc.num_qubits - 1, 0)
        for i in range(qc.num_qubits - 1):
            qc.cx(i, i + 1)
    elif entanglement == "full":
        for i in range(qc.num_qubits):
            for j in range(i + 1, qc.num_qubits):
                qc.cx(i, j)
    return qc



def get_quantum_kernel(f_map_name, num_qubits, reps, entanglement='linear', shots=1024):
    assert entanglement in ['linear', 'circular', 'full'], 'Invalid entanglement'
    assert f_map_name in FeatureMapKind, 'Invalid feature map name'

    if f_map_name == FeatureMapKind.ZMAP:
        feature_map = z_feature_map(feature_dimension=num_qubits, reps=reps, entanglement=entanglement)
    elif f_map_name == FeatureMapKind.ZZMAP:
        feature_map = zz_feature_map(feature_dimension=num_qubits, reps=reps, entanglement=entanglement)
    elif f_map_name == FeatureMapKind.SU2RR:
        feature_map = su2_feature_map_rr(feature_dimension=num_qubits, reps=reps, entanglement=entanglement)
    elif f_map_name == FeatureMapKind.SU2HR:
        feature_map = su2_feature_map_hr(feature_dimension=num_qubits, reps=reps, entanglement=entanglement)
    else:  # f_map_name == FeatureMapKind.PAULI_X_Y_Z
        feature_map = pauli_feature_map(feature_dimension=num_qubits, reps=reps, paulis=["X", "Y", "Z"], entanglement=entanglement)

    if num_qubits>=30:
        backend = AerSimulator(method='matrix_product_state', device='CPU')
    else:
        backend = AerSimulator(method ='statevector', device='GPU', cuStateVec_enable=True)
    sampler = SamplerV2.from_backend(backend,default_shots=shots )
    fidelity = ComputeUncompute(sampler=sampler)
    return FidelityQuantumKernel(fidelity=fidelity, feature_map=feature_map)



def main(dataset_func=get_dataset):
    train_features, test_features, train_labels, test_labels = dataset_func()

    kernel_params = [
        {'num_qubits': 13, 'f_map_name': FeatureMapKind.ZMAP, 'reps':2 , 'entanglement': 'linear'},
        {'num_qubits': 13, 'f_map_name': FeatureMapKind.ZMAP, 'reps': 1, 'entanglement': 'linear'},
        {'num_qubits': 13, 'f_map_name': FeatureMapKind.SU2RR, 'reps': 1, 'entanglement': 'linear'},
        {'num_qubits': 8, 'f_map_name': FeatureMapKind.SU2RR, 'reps': 1, 'entanglement': 'linear'},
        {'num_qubits': 13, 'f_map_name': FeatureMapKind.SU2HR, 'reps': 1, 'entanglement': 'linear'},
        {'num_qubits': 13, 'f_map_name': FeatureMapKind.SU2HR, 'reps': 2, 'entanglement': 'linear'},
        {'num_qubits': 13, 'f_map_name': FeatureMapKind.PAULI_X_Y_Z, 'reps': 1, 'entanglement': 'linear'},

        # {'num_qubits': 16, 'f_map_name': FeatureMapKind.PAULI_X_Y_Z, 'reps': 1, 'entanglement': 'linear'},
        # {'num_qubits': 30, 'f_map_name': FeatureMapKind.PAULI_X_Y_Z, 'reps': 2, 'entanglement': 'linear'},
        # {'num_qubits': 8, 'f_map_name': FeatureMapKind.PAULI_X_Y_Z, 'reps': 2, 'entanglement': 'linear'},
        # {'num_qubits': 30, 'f_map_name': FeatureMapKind.PAULI_X_Y_Z, 'reps': 1, 'entanglement': 'linear'},
        # {'num_qubits': 8, 'f_map_name': FeatureMapKind.PAULI_X_Y_Z, 'reps': 1, 'entanglement': 'linear'},
        # # nuovi: Pauli maps (varia sia termini che entanglement)

        # {'num_qubits': 8, 'f_map_name': FeatureMapKind.ZZMAP, 'reps': 1, 'entanglement': 'linear'},



    ]

    svm_params = [3, 15, 63, 255, 2047]

    for k in kernel_params:
        if k['num_qubits'] != train_features.shape[1]:
            pca = PCA(n_components=k['num_qubits'])
            fix_train = pca.fit_transform(train_features)
            fix_test = pca.transform(test_features)
        else:
            fix_train = train_features
            fix_test = test_features

        qkernel = get_quantum_kernel(**k)

        for big_c in svm_params:
            svm = QASVM(big_c=big_c, kernel_func=lambda x, y: qkernel.evaluate(x, y))
            svm.fit(fix_train, train_labels)
            predictions = svm.predict(fix_test)

            print(
                'num_qubits:', k['num_qubits'],
                '- f_map:', k['f_map_name'].name,
                '- reps:', k['reps'],
                '- ent:', k.get('entanglement', 'linear'),
                '- C:', big_c
            )
            print(classification_report(test_labels, predictions))


if __name__ == "__main__":

    main(dataset_func=get_dataset_wine)
