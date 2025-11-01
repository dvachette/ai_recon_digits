from recon import evaluate_precision
from prepare_data import create_weighted_data
import multiprocessing as mp
from tqdm import tqdm
import time


def train_for_activation(activation: int):
    """Exécute un cycle complet (train + test) pour une activation donnée."""
    start = time.time()
    create_weighted_data(samples=24000, activation=activation)
    precision = evaluate_precision(activation=activation)
    end = time.time()
    return activation, precision, end - start


def train_for_best_activation():
    activations = list(range(256))
    num_cores = mp.cpu_count()

    print(f"→ Utilisation de {num_cores} cœurs pour la recherche des activations...")
    main_start = time.time()

    results = []
    with mp.Pool(processes=num_cores) as pool:
        # lancement asynchrone
        tasks = [pool.apply_async(train_for_activation, (activation,)) for activation in activations]

        # suivi de progression
        for task in tqdm(tasks, desc="Calcul des activations", unit="activation"):
            results.append(task.get())

    # tri par activation pour affichage clair
    results.sort(key=lambda x: x[0])

    # meilleure configuration
    best_activation, best_precision, best_time = max(results, key=lambda x: x[1])
    main_end = time.time()

    print("\n=== Résultats détaillés ===")
    for activation, precision, elapsed in results:
        print(f"Activation {activation:3d} → {precision:.2%} ({elapsed:.1f}s)")

    print(f"\nMeilleure activation : {best_activation} ({best_precision:.2%})")
    print(f"Temps total : {main_end - main_start:.1f}s")


if __name__ == "__main__":
    mp.set_start_method("spawn")  # plus sûr sur Linux et Windows
    train_for_best_activation()
