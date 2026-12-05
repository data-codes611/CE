"""Check threshold and orientation-mask sensitivity on the same synthetic panels."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import argparse

import numpy as np

from panel import fit
from simulate import MASTER_SEED, SCENARIOS, fit_details, generate, save_rows, score


def study(task):
    scenario, repetition = task
    seed = np.random.SeedSequence([MASTER_SEED, list(SCENARIOS).index(scenario), repetition])
    x, truth, _, _ = generate(scenario, np.random.default_rng(seed))
    configurations = [(0.01, False), (0.03, False), (0.001, True)]
    rows = []
    for threshold, restricted in configurations:
        fitted = fit(x, threshold=threshold, restricted=restricted)
        rows.append({'scenario': scenario, 'replication': repetition, 'threshold': threshold,
                     'restricted': int(restricted), **score(fitted, truth), **fit_details(fitted)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    tasks = list(product(('baseline', 'factor'), range(60)))
    if args.workers == 1:
        results = map(study, tasks)
        rows = [row for result in results for row in result]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = [row for result in pool.map(study, tasks) for row in result]
    save_rows(Path(__file__).parent / 'results/simulation_sensitivity.csv', rows)
    print(f'Completed {len(rows)} sensitivity refits.')


if __name__ == '__main__':
    main()

