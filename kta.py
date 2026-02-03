from tqdm import tqdm
from dataset import get_dataset
from datasetWine import get_dataset_wine
from main import get_quantum_kernel, FeatureMapKind
import numpy as np
import time
from sklearn.decomposition import PCA
from itertools import product

def search_seed(daataset_func=get_dataset):
    primes = [i + 1 for i in range(10_000)]
    curr_diff, selected_prime = 9999, None
    for p in tqdm(primes):
        new_diff = daataset_func(seed=p, get_deviation=True)
        if new_diff < curr_diff:
            curr_diff, selected_prime = new_diff, p

    print(f'LOG: best seed: {selected_prime} with max error: {curr_diff}')

def evaluate_kernel(entanglement, num_qubits, reps, f_map,dataset_func=get_dataset):
    train_features, _, train_labels, _ = dataset_func()
    if num_qubits != train_features.shape[1]:
        pca = PCA(n_components=num_qubits)
        fix_train = pca.fit_transform(train_features)
    else:
        fix_train = train_features

    start = time.perf_counter()
    qkernel = get_quantum_kernel(f_map_name=f_map, num_qubits=num_qubits, reps=reps, entanglement=entanglement)

    K = qkernel.evaluate(x_vec=fix_train)
    alignment = kta(K, train_labels)
    duration = time.perf_counter() - start

    return alignment, duration


def qkernel_study(get_dataset_func=get_dataset):


    ent_list = ["linear"]
    reps_list = [1,2]
    num_qubits_list = [13,10,8]

    for f_map, reps, ent, nq in list(product (FeatureMapKind , reps_list, ent_list, num_qubits_list)):
        try:
            al, dur = evaluate_kernel(
                num_qubits=nq,
                reps=reps,
                entanglement=ent,
                f_map=f_map,
                dataset_func=get_dataset_func

            )
            print(f'LOG: nq={nq} - reps={reps} - ent={ent} - paulis={f_map} - '
                  f'Alignment={al:.4f} - Duration={dur:.2f}s')
        except Exception as e:
            print(f'SKIP: nq={nq} reps={reps} ent={ent} paulis={f_map} | Error: {e}')



def kta(K: np.ndarray, y_pm1: np.ndarray, eps: float = 1e-12) -> float:
    K = np.asarray(K, dtype=float)
    y = np.asarray(y_pm1, dtype=float).reshape(-1)
    y = 2 * y - 1
    n = K.shape[0]
    if y.shape[0] != n:
        raise ValueError("Dimension mismatch")

    num = float(y.T @ K @ y)
    den = (np.linalg.norm(K, 'fro') * n) + eps
    return num / den

if __name__ == '__main__':
    print("=== Dataset Seed Search ===")
    #search_seed(get_dataset_wine)
    print("\n=== Pauli Kernel Study ===")
    qkernel_study(get_dataset_wine)

