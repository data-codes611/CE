"""Fixed-seed Monte Carlo, including ablation and end-to-end bootstrap coverage."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np

from panel import PAIRS, allocate, companion_radius, fit, resamples, to_input_units

SCENARIOS = {
    'baseline': 'Baseline',
    'short': 'Short panel',
    'long': 'Long panel',
    'weak': 'Weak cross-variable links',
    'dense': 'Denser graph',
    'factor': 'Strong common factor',
    'heavy': 'Heavy-tailed errors',
    'nonlinear': 'Nonlinear and zero-inflated',
    'groups': 'Group heterogeneity',
    'break': 'Structural break',
}
CORE_PATHS = (((0, 4, 0), (0, 8, 4)), ((0, 7, 1), (0, 9, 7)), ((0, 5, 0), (0, 11, 5)))
COVERAGE_SCENARIOS = ('baseline', 'factor')
MASTER_SEED = 28112026


def design_weights():
    w = np.zeros((3, 12, 12))
    contemporaneous = [
        (4, 0, -.55), (4, 2, -.45), (5, 0, .50), (7, 1, .60), (7, 3, .36),
        (6, 0, -.30), (6, 4, .35), (8, 4, -.50), (8, 6, -.25), (11, 5, -.48),
        (9, 7, .52), (10, 4, -.33), (8, 7, .28),
    ]
    delayed = [(4, 0, -.27), (8, 4, -.29), (8, 2, .25), (7, 1, .25), (9, 7, .28)]
    for lag, entries in enumerate((contemporaneous, delayed)):
        for target, source, value in entries:
            w[lag, target, source] = value
    w[1, range(12), range(12)] = np.linspace(.20, .42, 12)
    w[1, 1, 1] = 0
    w[2, [0, 4, 8, 9], [0, 4, 8, 9]] = [.16, .18, .15, .17]
    return w


def generate(scenario, rng):
    n, d, burn = 30, 12, 100
    t = {'short': 32, 'long': 88}.get(scenario, 56)
    w = design_weights()
    if scenario == 'weak':
        w *= np.where(np.eye(d), 1., .45)
    if scenario == 'dense':
        additions = [(5, 2, .28), (6, 3, -.29), (7, 5, .26), (8, 5, .25),
                     (9, 4, -.31), (10, 7, .27), (10, 8, .28), (11, 9, -.30)]
        for target, source, value in additions:
            w[0, target, source] = value
        w[1, 10, 5], w[2, 11, 6] = -.27, .26
    alternative = w.copy()
    if scenario == 'groups':
        alternative[0, 8, 4] = -.12
    if scenario == 'break':
        alternative[0, 9, 7] = .08
    a, b = (np.linalg.inv(np.eye(d) - item[0]) for item in (w, alternative))
    assert companion_radius(w) < 1 and companion_radius(alternative) < 1
    if scenario == 'heavy':
        noise = rng.standard_t(5, size=(n, t + burn, d)) * np.sqrt(3 / 5)
    else:
        noise = rng.normal(size=(n, t + burn, d))
    noise *= np.linspace(0.8, 1.2, d)
    if scenario == 'nonlinear':
        flood = rng.binomial(1, .25, size=(n, t + burn)) * rng.poisson(2, size=(n, t + burn))
        noise[:, :, 1] = (flood - .5) / np.sqrt(1.25)
    x = np.zeros_like(noise)
    cutoff = 22
    for tau in range(2, t + burn):
        innovation = noise[:, tau].copy()
        if scenario == 'nonlinear':
            # FLD is exogenous in this DGP so its current value is known.
            innovation[:, 7] += .45 * (np.maximum(innovation[:, 1], 0)**2 - .5)
        if scenario == 'groups':
            x[:15, tau] = (innovation[:15] + x[:15, tau - 1] @ w[1].T +
                           x[:15, tau - 2] @ w[2].T) @ a.T
            x[15:, tau] = (innovation[15:] + x[15:, tau - 1] @ alternative[1].T +
                           x[15:, tau - 2] @ alternative[2].T) @ b.T
        else:
            switched = scenario == 'break' and tau >= burn + cutoff
            local_w, local_a = (alternative, b) if switched else (w, a)
            x[:, tau] = (innovation + x[:, tau - 1] @ local_w[1].T +
                         x[:, tau - 2] @ local_w[2].T) @ local_a.T
    x = x[:, burn:]
    x += .60 * rng.normal(size=(n, 1, 1)) * np.linspace(.7, 1.3, d)
    x += .35 * rng.normal(size=(n, 1, d))
    x += .60 * rng.normal(size=(1, t, 1)) * np.linspace(1.3, .7, d)
    season = np.sin((np.arange(t) + .25) * np.pi / 2)
    x += .40 * season[None, :, None] * np.linspace(.4, 1., d)
    factor = rng.normal(size=t)
    for tau in range(1, t):
        factor[tau] += .65 * factor[tau - 1]
    amplitude = 1.25 if scenario == 'factor' else .35
    x += amplitude * rng.normal(size=(n, 1, d)) * factor[None, :, None]
    if scenario == 'nonlinear':
        x[:, :, 1] = noise[:, burn:, 1] * np.sqrt(1.25) + .5
    return x, w, alternative, cutoff


def score(fitted, truth):
    truth_support = truth != 0
    edges = fitted['support']
    tp = (edges & truth_support).sum()
    f1 = 2 * tp / (edges.sum() + truth_support.sum())
    within = edges[0] | edges[0].T
    true_within = truth_support[0] | truth_support[0].T
    skeleton_f1 = 2 * (within & true_within).sum() / (within.sum() + true_within.sum())
    paths = np.mean([all(edges[pos] for pos in p) for p in CORE_PATHS])
    parts = allocate(to_input_units(fitted['weights'], fitted['scale']))
    expected = allocate(truth)
    error = np.mean([np.abs(parts[:4, y, x] - expected[:4, y, x])
                     for x, y in PAIRS[:3]])
    return {
        'f1': f1, 'skeleton_f1': skeleton_f1,
        'lag_f1': 2 * (edges[1:] & truth_support[1:]).sum() / (edges[1:].sum() + truth_support[1:].sum()),
        'core_paths': paths,
        'all_core': int(paths == 1), 'shapley_mae': error,
    }


def fit_details(fitted):
    return {
        'p': fitted['p'], 'edges': int(fitted['support'].sum()), 'radius': fitted['radius'],
        'mean_rank': float(np.mean(fitted['ranks'])),
        'pre_threshold_h': fitted['acyclicity_before_threshold'],
        'cycle_edges_pruned': fitted['cycle_edges_pruned'],
    }


def quantities(model):
    w = to_input_units(model['weights'], model['scale'])
    parts = allocate(w)
    return np.array([w[0, 4, 0], w[0, 9, 7], parts[0, 8, 0], parts[3, 9, 1], parts[-1, 8, 0]])


def run_one(task):
    scenario, repetition, b, ablate = task
    seed = np.random.SeedSequence([MASTER_SEED, list(SCENARIOS).index(scenario), repetition])
    rng = np.random.default_rng(seed)
    x, w, alternative, cutoff = generate(scenario, rng)
    rows = []
    if scenario in ('groups', 'break'):
        pieces = (x[:15], x[15:]) if scenario == 'groups' else (x[:, :cutoff], x[:, cutoff:])
        local = [fit(piece) for piece in pieces]
        outputs = [allocate(to_input_units(m['weights'], m['scale'])) for m in local]
        # Same outcome units and orientation index in both groups or periods.
        focus = (0, 8, 0) if scenario == 'groups' else (3, 9, 1)
        estimate = outputs[1][focus] - outputs[0][focus]
        truth_delta = (allocate(alternative) - allocate(w))[focus]
        for stage, fitted, true in zip(('first', 'second'), local, (w, alternative)):
            rows.append({'scenario': scenario, 'replication': repetition, 'stage': stage,
                         **score(fitted, true), **fit_details(fitted), 'contrast': estimate,
                         'truth_contrast': truth_delta})
        return rows, []
    for stage in ((0, 1, 2, 3) if ablate else (3,)):
        fitted = fit(x, stage=stage)
        rows.append({'scenario': scenario, 'replication': repetition, 'stage': stage,
                     **score(fitted, w), **fit_details(fitted)})
    if not b:
        return rows, []
    truth = quantities({'weights': w, 'scale': np.ones(12)})
    samples = np.array([quantities(fitted) for fitted in resamples(x, b, 8, rng)])
    lo, hi = np.quantile(samples, [.05, .95], axis=0)
    coverage = []
    for j, quantity in enumerate(('EHD_AGR_W0', 'GOV_SPR_W0', 'AGR_EHD_NPL_H8',
                                  'GOV_FLD_SPR_H8', 'TOTAL_EHD_NPL_H8')):
        coverage.append({
            'scenario': scenario, 'replication': repetition, 'quantity': quantity, 'B': b,
            'truth': truth[j], 'lower': lo[j], 'upper': hi[j], 'width': hi[j] - lo[j],
            'covered': int(lo[j] <= truth[j] <= hi[j]),
            'zero_fraction': float(np.mean(np.abs(samples[:, j]) <= 1e-12)),
        })
    return rows, coverage


def save_rows(path, rows):
    if rows:
        fields = list(dict.fromkeys(field for row in rows for field in row))
        with open(path, 'w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replications', type=int, default=60)
    parser.add_argument('--coverage-replications', type=int, default=40)
    parser.add_argument('--bootstrap', type=int, default=39)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--scenario', choices=SCENARIOS, action='append')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'results')
    args = parser.parse_args()
    if not 0 <= args.coverage_replications <= args.replications or args.bootstrap < 0:
        parser.error('Check the coverage replication count and bootstrap draw count.')
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = [(s, r, args.bootstrap if s in COVERAGE_SCENARIOS and r < args.coverage_replications else 0,
              s in COVERAGE_SCENARIOS)
             for s in args.scenario or SCENARIOS for r in range(args.replications)]
    if args.workers == 1:
        results = [run_one(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(run_one, tasks, chunksize=1))
    save_rows(args.output / 'monte_carlo.csv', [r for rows, _ in results for r in rows])
    save_rows(args.output / 'coverage.csv', [r for _, rows in results for r in rows])
    print(f'Completed {len(tasks)} independently seeded simulated panels.')


if __name__ == '__main__':
    main()

