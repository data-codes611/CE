"""Re-estimate the revised model when a verified quarterly panel is supplied."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path
import re

import numpy as np

from audit import LABELS, save
from panel import (NAMES, STABLE_FREQUENCY, allocate, blocks, cd_diagnostic, fit,
                   lag_design, preprocess, resamples, shares, to_input_units)


def quarter_key(label):
    match = re.fullmatch(r'([0-9]{4})Q([1-4])', label)
    if not match:
        raise ValueError(f'Invalid quarter {label!r}. Expected YYYYQ1 through YYYYQ4.')
    return int(match[1]) * 4 + int(match[2]) - 1


def load_panel(path):
    cells = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not set(('province', 'quarter', *NAMES)).issubset(reader.fieldnames or ()):
            raise ValueError('Expected province, quarter and the twelve named series.')
        for row in reader:
            province, quarter = row['province'].strip(), row['quarter'].strip()
            quarter_key(quarter)
            if not province or (province, quarter) in cells:
                raise ValueError(f'Missing province or duplicate key: {province}, {quarter}.')
            try:
                cells[province, quarter] = [float(row[key]) for key in NAMES]
            except (ValueError, TypeError) as exc:
                raise ValueError(f'Invalid or missing value at {province}, {quarter}.') from exc
    provinces = sorted({province for province, _ in cells})
    quarters = sorted({quarter for _, quarter in cells}, key=quarter_key)
    if len(provinces) < 4 or len(quarters) < 12:
        raise ValueError('Supply at least four provinces and twelve consecutive quarters.')
    if np.any(np.diff([quarter_key(q) for q in quarters]) != 1):
        raise ValueError('Missing calendar quarter. This implementation expects a balanced panel.')
    if len(cells) != len(provinces) * len(quarters):
        raise ValueError('Missing province-quarter cells. Resolve coverage before fitting.')
    x = np.array([[cells[p, q] for q in quarters] for p in provinces])
    if not np.isfinite(x).all():
        raise ValueError('All values must be finite. Resolve missing data before fitting.')
    return provinces, quarters, x


def read_groups(path, provinces):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    groups = {row['province'].strip(): row['group'].strip() for row in rows}
    if len(groups) != len(rows) or set(groups) != set(provinces) or '' in groups.values():
        raise ValueError('The group file must map every province to exactly one nonempty group.')
    labels = sorted(set(groups.values()))
    if len(labels) != 2:
        raise ValueError('Run one binary partition per fit.')
    members = [np.array([groups[p] == label for p in provinces]) for label in labels]
    if any(mask.sum() < 4 for mask in members):
        raise ValueError('Each group must contain at least four provinces.')
    return labels, members


def standardized_statistics(panel, max_lag, segments=None, kind='agricultural'):
    x, scale, _, _ = preprocess(panel)
    y, lags = lag_design(x, max_lag, 3, segments)

    def regression(target, parent):
        design = np.column_stack([y[:, parent], *lags])
        coefficients, _, rank, _ = np.linalg.lstsq(design, y[:, target], rcond=None)
        if rank != design.shape[1]:
            raise ArithmeticError('Rank-deficient fixed-specification contrast regression.')
        return coefficients[0] * scale[target] / scale[parent]

    if kind == 'agricultural':
        return float(regression(4, 0) * regression(8, 4))
    return float(regression(9, 7))


def contrast(pieces, labels, kind, max_lag, b, length, rng):
    values = [standardized_statistics(x, max_lag, kind=kind) for x in pieces]
    observed = values[1] - values[0]
    draws = []
    for _ in range(b):
        left = blocks(pieces[0].shape[1], length, rng)
        right = left if kind == 'agricultural' else blocks(pieces[1].shape[1], length, rng)
        estimates = [standardized_statistics(panel[:, idx], max_lag, seam, kind)
                     for panel, (idx, seam) in zip(pieces, (left, right))]
        draws.append(estimates[1] - estimates[0])
    result = {'specification': kind, 'order': f'{labels[1]} minus {labels[0]}',
              'left': values[0], 'right': values[1], 'difference': observed}
    if draws:
        centered = np.array(draws) - observed
        q05, q95 = np.quantile(centered, (.05, .95))
        result['basic_90_band'] = [float(observed - q95), float(observed - q05)]
        result['centered_tail_area'] = float((1 + np.sum(np.abs(centered) >= abs(observed))) / (b + 1))
    return result


def run_fit(label, x, output, settings, b, length, rng):
    model = fit(x, **settings)
    # Every result is re-expressed in the scale of the supplied input variables.
    weights = to_input_units(model['weights'], model['scale'])
    np.save(output / f'{label}_adjacency.npy', weights)
    model_information = {key: val for key, val in model.items()
                         if not isinstance(val, np.ndarray)}
    (output / f'{label}_fit.json').write_text(json.dumps(model_information, indent=2), encoding='utf-8')
    processed = model['processed']
    max_lag = settings['max_lag']
    y = processed[:, max_lag:]
    residual = y @ (np.eye(len(NAMES)) - model['weights'][0]).T
    for lag in range(1, model['p'] + 1):
        residual -= processed[:, max_lag - lag:-lag] @ model['weights'][lag].T
    diagnostics = []
    for q, name in enumerate(NAMES):
        cd_raw, raw_p = cd_diagnostic(x[:, :, q])
        cd_fe, _ = cd_diagnostic(model['before'][:, :, q])
        cd_post, _ = cd_diagnostic(model['processed'][:, :, q])
        acf = []
        e = residual[:, :, q]
        for lag in range(1, 5):
            leading, lagged = e[:, lag:].ravel(), e[:, :-lag].ravel()
            acf.append(float(np.corrcoef(leading, lagged)[0, 1]) if
                       min(leading.std(), lagged.std()) > 1e-12 else None)
        diagnostics.append((name, cd_raw, raw_p, cd_fe, cd_post, model['ranks'][q], *acf))
    save(output / f'{label}_diagnostics.csv',
         ('variable', 'CD_raw', 'CD_raw_nominal_normal_p', 'CD_after_FE_descriptive',
          'CD_after_PCA_descriptive', 'PCA_rank', *(f'residual_ACF_{j}' for j in range(1, 5))), diagnostics)
    edge_freq, boot_parts = None, []
    hs = (0, 1, 2, 4, 8)
    if b:
        edge_freq = np.zeros_like(weights)
        for boot in resamples(x, b, length, rng, **settings):
            edge_freq += boot['support'] / b
            boot_w = to_input_units(boot['weights'], boot['scale'])
            boot_parts.append(np.array([allocate(boot_w, h) for h in hs]))
        # Turn the average into the exact success count divided by B.
        edge_freq = np.rint(edge_freq * b) / b
        low, high = np.quantile(np.array(boot_parts), [.05, .95], axis=0)
    edge_rows = [(NAMES[src], NAMES[tgt], lag, weights[lag, tgt, src],
                  edge_freq[lag, tgt, src] if b else '', int(model['support'][lag, tgt, src]),
                  int(edge_freq[lag, tgt, src] > STABLE_FREQUENCY) if b else '')
                 for lag, tgt, src in np.argwhere(model['support'] | ((edge_freq > 0) if b else False))]
    save(output / f'{label}_edges.csv', ('source', 'target', 'lag', 'input_unit_weight', 'inclusion_frequency',
                                        'selected', 'bootstrap_frequency_above_0.75'), edge_rows)
    parts_rows = []
    cases = [('selected', weights)]
    if b:
        cases.append(('frequency_above_0.75', np.where(edge_freq > STABLE_FREQUENCY, weights, 0)))
    for kind, w in cases:
        for idx, h in enumerate(hs):
            parts = allocate(w, h)
            outshare = shares(parts)
            for src, tgt, k in product(range(4), range(8, 12), range(len(LABELS))):
                band = (low[idx, k, tgt, src], high[idx, k, tgt, src]) if b and kind == 'selected' else ('', '')
                parts_rows.append((kind, NAMES[src], NAMES[tgt], h, LABELS[k], parts[k, tgt, src],
                                   outshare[k, tgt, src] if k < 5 else '', *band))
    save(output / f'{label}_paths.csv',
         ('fit', 'source', 'target', 'cumulative_horizon', 'component', 'signed', 'absolute_share',
          'stability_q05', 'stability_q95'), parts_rows)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', type=Path, help='Balanced, documented quarterly input CSV.')
    parser.add_argument('output', type=Path)
    parser.add_argument('--groups', type=Path)
    parser.add_argument('--break-quarter', help='First quarter of regime 2, specified independently of its fitted result.')
    parser.add_argument('--bootstrap', type=int, default=0)
    parser.add_argument('--block-length', type=int, default=8)
    parser.add_argument('--max-lag', type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument('--threshold', type=float, default=0.001)
    parser.add_argument('--restricted', action='store_true', help='Disallow within-quarter finance-to-weather arrows.')
    parser.add_argument('--seed', type=int, default=28112026)
    args = parser.parse_args()
    if args.bootstrap < 0 or args.threshold <= 0 or args.block_length <= args.max_lag:
        parser.error('Check the bootstrap count, positive weight threshold, and block length.')
    provinces, quarters, x = load_panel(args.panel)
    settings = {'max_lag': args.max_lag, 'restricted': args.restricted, 'threshold': args.threshold}
    if args.bootstrap and args.block_length > x.shape[1]:
        parser.error('Block length exceeds the sample.')
    pieces = {}
    contrasts = []
    if args.groups:
        group_labels, masks = read_groups(args.groups, provinces)
        group_panels = tuple(x[mask] for mask in masks)
        pieces.update(zip(('group_1', 'group_2'), group_panels))
        contrasts.append((group_panels, group_labels, 'agricultural'))
    if args.break_quarter:
        if args.break_quarter not in quarters:
            parser.error('The requested break is outside the supplied quarterly panel.')
        cutoff = quarters.index(args.break_quarter)
        if min(cutoff, len(quarters) - cutoff) < max(12, args.block_length):
            parser.error('Insufficient observations on one side of the break.')
        regime_panels = (x[:, :cutoff], x[:, cutoff:])
        pieces.update(zip(('pre_break', 'post_break'), regime_panels))
        contrasts.append((regime_panels, ('pre-break', 'post-break'), 'fiscal'))
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error('Choose a new or empty output directory for this estimation run.')
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    pooled = run_fit('pooled', x, args.output, settings, args.bootstrap, args.block_length, rng)
    support = {'pooled': pooled['support']}
    for name, data in pieces.items():
        fitted = run_fit(name, data, args.output, settings, 0, args.block_length, rng)
        support[name] = fitted['support']
    comparisons = [('pooled', label) for label in pieces]
    comparisons += [('group_1', 'group_2')] if args.groups else []
    comparisons += [('pre_break', 'post_break')] if args.break_quarter else []
    if comparisons:
        records = []
        for a, b in comparisons:
            edge_diff = support[a] ^ support[b]
            contemporaneous = np.triu(edge_diff[0] | edge_diff[0].T, k=1).sum()
            lagged = edge_diff[1:].sum()
            records.append((a, b, contemporaneous, lagged, contemporaneous + lagged))
        save(args.output / 'graph_distances.csv',
             ('first', 'second', 'contemporaneous_shd', 'lagged_shd', 'total_shd'), records)
    tests = [contrast(panels, labels, kind, args.max_lag, args.bootstrap, args.block_length, rng)
             for panels, labels, kind in contrasts]
    metadata = {'provinces': provinces, 'quarters': quarters, 'break_quarter': args.break_quarter,
                'group_labels': group_labels if args.groups else [], 'bootstrap_draws': args.bootstrap,
                'block_length': args.block_length, 'seed': args.seed, 'settings': settings,
                'fixed_specification_contrasts': tests}
    (args.output / 'run.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('Completed re-estimation from the input CSV.')


if __name__ == '__main__':
    main()

