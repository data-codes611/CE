"""Audit the path arithmetic of the rounded coefficient table in the revised draft."""
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from panel import (MEDIATORS, NAMES, PAIRS, STABLE_FREQUENCY, allocate, companion_radius,
                   response, shares, variance_equivalent)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
LABELS = ('AGR', 'ENG', 'LBR', 'GOV', 'Bypass', 'Total')


def read_edges():
    weights, frequencies = np.zeros((2, 3, 12, 12))
    with (HERE / 'draft_edges.csv').open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            key = (int(row['lag']), NAMES.index(row['target']), NAMES.index(row['source']))
            if weights[key] != 0:
                raise ValueError(f'Duplicate draft edge {key}')
            weights[key] = float(row['weight'])
            frequencies[key] = float(row['draft_frequency'])
    assert np.count_nonzero(weights) == 26
    return weights, frequencies


def enumerate_paths(weights, x, y, horizon):
    successors = [[(l, i, weights[l, i, j]) for l, i in np.argwhere(weights[:, :, j])]
                  for j in range(weights.shape[1])]
    pending = [(((0, x),), 1.)]
    while pending:
        path, contribution = pending.pop()
        t, j = path[-1]
        if len(path) > 1 and j == y:
            yield path, contribution
        for lag, node, coefficient in successors[j]:
            destination = (t + lag, node)
            if t + lag <= horizon and destination not in path:
                pending.append((path + (destination,), contribution * coefficient))


def compute():
    w, frequencies = read_edges()
    stable_w = np.where(frequencies > STABLE_FREQUENCY, w, 0)
    rows, path_rows = [], []
    for scenario, weights in (('draft_edges', w), ('draft_frequency_above_0.75', stable_w)):
        for horizon in (0, 1, 2, 4, 8):
            parts = allocate(weights, horizon)
            ratio = shares(parts)
            for x, y in product(range(4), range(8, 12)):
                rows.extend((scenario, NAMES[x], NAMES[y], horizon, label,
                             parts[k, y, x], ratio[k, y, x] if k < len(ratio) else '')
                            for k, label in enumerate(LABELS))
                paths = list(enumerate_paths(weights, x, y, horizon))
                independent = np.zeros(5)
                for path, value in paths:
                    owners = {node for _, node in path[1:-1]} & set(MEDIATORS)
                    if owners:
                        for mediator in owners:
                            independent[MEDIATORS.index(mediator)] += value / len(owners)
                    else:
                        independent[4] += value
                    if horizon == 8:
                        description = ' > '.join(f'{NAMES[node]}({t})' for t, node in path)
                        path_rows.append((scenario, NAMES[x], NAMES[y], path[-1][0], description,
                                          ';'.join(NAMES[i] for i in sorted(owners)), value))
                np.testing.assert_allclose(parts[:5, y, x], independent, rtol=1e-10, atol=1e-10)
    graph_class, orientations = variance_equivalent(w)
    old = w[0] != 0
    invariant = np.logical_and.reduce(graph_class)
    orientation_rows = [(NAMES[src], NAMES[tgt], 'compelled' if invariant[tgt, src] else 'reversible')
                        for tgt, src in np.argwhere(old)]
    no_finance_weather = [k for k, g in enumerate(graph_class) if not np.any(g[:4, 8:])]
    alternate_rows = []
    threshold_summary = []
    for threshold in (0.001, 0.06, 0.08, 0.10, 0.15):
        truncated = np.where(np.abs(w) >= threshold, w, 0)
        graphs, fits = variance_equivalent(truncated)
        classifications = np.logical_and.reduce(graphs)
        threshold_summary.append((threshold, int(np.count_nonzero(truncated)),
                                  len(graphs), int(classifications.sum())))
        for k, (graph, alternative) in enumerate(zip(graphs, fits)):
            for h in (0, 8):
                parts = allocate(alternative, h)
                ratio = shares(parts)
                for x, y in PAIRS:
                    for m, label in enumerate(LABELS):
                        alternate_rows.append((threshold, k, not np.any(graph[:4, 8:]),
                                               NAMES[x], NAMES[y], h, label, parts[m, y, x],
                                               ratio[m, y, x] if m < len(ratio) else ''))
    meta = {
        'weights': int(np.count_nonzero(w)),
        'archive_frequency_above_0.75': int(np.count_nonzero(stable_w)),
        'compelled': int(invariant.sum()), 'reversible': int(old.sum() - invariant.sum()),
        'equivalent_within_slice_dags': len(orientations),
        'dags_without_finance_to_weather': len(no_finance_weather),
        'radius': companion_radius(w),
        'thresholds_edges_dags_compelled': threshold_summary,
        'maximum_nonzero_response_horizon': int(np.where(np.abs(response(w, 8)).max((1, 2)) > 1e-12)[0].max()),
        'reported_bic_recomputed_from_printed_log_variances_and_edge_counts_plus_12':
            {p: 1560 * rss + (edges + 12) * np.log(1560)
             for p, rss, edges in ((1, -18.742, 24), (2, -18.786, 26), (3, -18.791, 29), (4, -18.793, 31))},
    }
    return w, frequencies, rows, path_rows, orientation_rows, alternate_rows, meta


def save(path, header, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    _, _, rows, paths, orientation, alternatives, meta = compute()
    RESULTS.mkdir(exist_ok=True)
    save(RESULTS / 'draft_graph_shapley.csv',
         ('scenario', 'source', 'target', 'cumulative_horizon', 'component', 'signed', 'absolute_share'), rows)
    save(RESULTS / 'draft_graph_paths.csv',
         ('scenario', 'source', 'target', 'endpoint_horizon', 'path', 'mediators', 'product'), paths)
    save(RESULTS / 'draft_graph_orientation.csv', ('source', 'target', 'status'), orientation)
    save(RESULTS / 'draft_graph_orientation_sensitivity.csv',
         ('coefficient_threshold', 'graph', 'no_finance_to_weather', 'source', 'target', 'cumulative_horizon',
          'component', 'signed', 'absolute_share'), alternatives)
    (RESULTS / 'draft_graph_audit.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()

