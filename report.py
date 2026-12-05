"""Build manuscript tables and vector figures from the reproducible outputs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from audit import LABELS, compute
from panel import NAMES, PAIRS, STABLE_FREQUENCY, allocate, response, shares
from simulate import SCENARIOS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'replication/results'
TABLES = ROOT / 'tables'
FIGURES = ROOT / 'figures'
PAIR_NAMES = ['EHD to NPL', 'FLD to SPR', 'EHD to CRD', 'DRI to NPL']
COLORS = ('#176B87', '#AA531C', '#4F6F48', '#755BA2')

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42,
    'axes.spines.right': False, 'axes.spines.top': False, 'axes.labelcolor': '#26323C',
    'axes.edgecolor': '#667782', 'xtick.color': '#354550', 'ytick.color': '#354550',
    'axes.titleweight': 'normal', 'savefig.facecolor': 'white',
})


def read(name):
    with (RESULTS / name).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def figure(fig, name):
    fig.savefig(FIGURES / (name + '.pdf'), bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


def write_table(name, columns, specification, groups, caption, label, note=None):
    lines = [r'\begin{table}[htbp]', r'\centering', r'\footnotesize', r'\setlength{\tabcolsep}{4pt}',
             r'\caption{' + caption + '}', r'\label{' + label + '}',
             r'\begin{tabular}{' + specification + '}', r'\toprule', ' & '.join(columns) + r' \\']
    for group in groups:
        lines.append(r'\midrule')
        lines.extend(' & '.join(str(value) for value in row) + r' \\' for row in group)
    lines += [r'\bottomrule', r'\end{tabular}']
    # Definitions and inferential conventions are stated in the manuscript body.
    lines += [r'\end{table}', '']
    (TABLES / (name + '.tex')).write_text('\n'.join(lines), encoding='utf-8')


def texnum(value, digits=5):
    return f'{value:.{digits}f}' if abs(value) >= 0.5 * 10**(-digits) else '0'


def path_cells(parts, x, y):
    ratios = shares(parts)
    cells = []
    for k in range(5):
        sign = texnum(parts[k, y, x])
        share = ratios[k, y, x]
        if np.isnan(share):
            cells.append(r'0 (---)')
        elif sign == '0':
            cells.append('0 (0)')
        else:
            cells.append(f'${sign}$ ({100 * share:.1f})')
    return [*cells, f'${texnum(parts[-1, y, x])}$']


def archive_tables_and_figures():
    w, frequency, _, _, _, alternatives, meta = compute()
    rows = read('cbrc_npl_benchmarks.csv')
    npl_rows = []
    for quarter in ('2010Q4', '2017Q4'):
        data = np.array([float(row['npl_ratio_percent']) for row in rows if row['quarter'] == quarter])
        npl_rows.append([quarter, len(data), f'{data.min():.2f}', f'{np.median(data):.2f}',
                         f'{data.max():.2f}', '142' if quarter == '2010Q4' else '180--181'])
    write_table('npl', ['Quarter', 'Provinces', 'Min.', 'Median', 'Max.', 'Report pages'],
                'lrrrrl', [npl_rows],
                'Public CBRC year-end commercial-bank NPL benchmarks (percent).',
                'tab:descriptives', r'Appendix Table 12 of each report \citep{cbrc2010,cbrc2017}. '
                'The 30 provinces exclude Tibet. The 2017 report publishes ratios to one decimal place.')
    fig, ax = plt.subplots(figsize=(6.25, 2.35), layout='constrained')
    rng = np.random.default_rng(182)
    for level, (quarter, color) in enumerate(zip(('2010Q4', '2017Q4'), COLORS)):
        rr = [row for row in rows if row['quarter'] == quarter]
        yy = np.array([float(row['npl_ratio_percent']) for row in rr])
        ax.scatter(yy, level + rng.uniform(-.11, .11, len(yy)), s=24, color=color, alpha=.70)
        ax.plot([np.median(yy)] * 2, [level - .22, level + .22], lw=2.1, color='#29343A')
    ax.set(yticks=[0, 1], yticklabels=['2010Q4', '2017Q4'], ylim=(-.38, 1.38),
           xlabel='Commercial-bank non-performing loan ratio (%)')
    ax.grid(axis='x', color='#DFE5E7', linewidth=.7)
    ax.set_axisbelow(True)
    figure(fig, 'cbrc_npl')
    edge_groups = [[], []]
    for edge in read_edges_csv():
        source, target, lag = edge['source'], edge['target'], int(edge['lag'])
        weight = float(edge['weight'])
        f = float(edge['draft_frequency'])
        edge_groups[lag].append([source, target, lag, f'${weight:+.3f}$', f'{f:.2f}',
                                 r'\checkmark' if f > STABLE_FREQUENCY else ''])
    edge_groups = [[[*row[:-1], r'$' + row[-1] + '$' if row[-1] else ''] for row in group]
                   for group in edge_groups]
    write_table('edges', ['Source', 'Target', 'Lag', 'Weight', 'Draft frequency', r'$>0.75$'],
                'llrrrr', edge_groups, 'Edge weights transcribed from the incomplete revised draft.',
                'tab:edge_weights', 'Draft frequencies are retained to reproduce the draft filter. '
                'Their resampling procedure and numerical values could not be verified.')
    now, later = allocate(w, 0), allocate(w, 8)
    columns = ['Source', 'Outcome', 'AGR', 'ENG', 'LBR', 'GOV', 'Bypass', 'Total']
    note = (r'Each cell shows the signed contribution and its absolute share in percent, in parentheses. '
            'The total is the signed sum. Dashes denote undefined shares at zero absolute mass. '
            'Shares are computed before rounding.')
    write_table('path_h0', columns, 'llrrrrrr',
                [[[NAMES[x], NAMES[y], *path_cells(now, x, y)] for y in range(8, 12)] for x in range(4)],
                r'Contemporaneous decomposition ($\tau=0$) on the archived graph.',
                'tab:mediation', note)
    write_table('path_h48', ['Pair', r'$H$', *columns[2:]], 'lrrrrrrr',
                [[[NAMES[x] + r'$\to$' + NAMES[y], h, *path_cells(allocate(w, h), x, y)] for h in (4, 8)]
                 for x, y in PAIRS],
                'Cumulative path attribution through four and eight quarters on the archived graph.',
                'tab:mediation_dynamic', note)
    keep = np.where(frequency > STABLE_FREQUENCY, w, 0)
    stable = allocate(keep, 8)
    write_table('path_stable', ['Pair', 'Archived', r'Draft frequency $>0.75$',
                               'Bypass after filtering', 'Largest share after filtering'],
                'lrrrl', [[[NAMES[x] + r'$\to$' + NAMES[y], f'${texnum(later[-1, y, x])}$',
                            f'${texnum(stable[-1, y, x])}$', f'${texnum(stable[4, y, x])}$',
                            LABELS[int(np.nanargmax(shares(stable)[:, y, x]))] + ' (100\\%)']
                           for x, y in PAIRS]],
                'Cumulative path sums through quarter eight under the draft frequency filter.',
                'tab:stable_shapley', 'The filter uses unverified draft frequencies. '
                'The resulting changes are arithmetic sensitivity checks on one archived graph.')
    threshold_rows = []
    for th, edges, dags, compelled in meta['thresholds_edges_dags_compelled']:
        vals = [a[-2] for a in alternatives
                if a[0] == th and a[2] and a[3:7] == ('EHD', 'CRD', 8, 'Total')]
        threshold_rows.append([f'{th:.3f}', edges, dags, compelled,
                               f'$[{texnum(min(vals))},\\ {texnum(max(vals))}]$'])
    write_table('orientation', [r'$|W_{ij}|\geq$', 'Edges (all lags)', 'DAGs', 'Compelled',
                                r'EHD$\to$CRD, $H=8$ range'],
                'rrrrr', [threshold_rows],
                'Coefficient thresholds and equivalent contemporaneous orientations on the archived graph.',
                'tab:orientations', 'DAG counts use the thresholded contemporaneous skeleton and its unshielded colliders. '
                'Ranges use the unit-innovation-variance working model and exclude direct finance-to-weather '
                'contemporaneous arrows. Weights are reparameterized preserving the implied reduced form.')
    fig, axs = plt.subplots(1, 2, figsize=(7.85, 4.0), layout='constrained')
    limit = np.abs(w).max()
    for l, ax in enumerate(axs):
        img = ax.imshow(w[l], cmap='RdBu_r', vmin=-limit, vmax=limit)
        ax.set(title=('(a) Contemporaneous', '(b) Lag 1')[l],
               xticks=range(12), yticks=range(12), xticklabels=NAMES, yticklabels=NAMES, xlabel='Source')
        ax.tick_params(axis='x', labelrotation=60, labelsize=8.4, length=0)
        ax.tick_params(axis='y', labelsize=8.4, length=0)
        ax.set_xticks(np.arange(.5, 11.6, 1), minor=True)
        ax.set_yticks(np.arange(.5, 11.6, 1), minor=True)
        ax.tick_params(which='minor', bottom=False, left=False)
        ax.grid(which='minor', color='#E5E5E5', linewidth=.35)
        for split in (3.5, 7.5):
            ax.axvline(split, color='#617581', lw=.65)
            ax.axhline(split, color='#617581', lw=.65)
    axs[0].set_ylabel('Target')
    cb = fig.colorbar(img, ax=axs, shrink=.84, pad=.025)
    cb.set_label('Archived weight')
    figure(fig, 'archived_heatmaps')
    fig, axs = plt.subplots(1, 2, figsize=(7.25, 2.85), sharex=True, sharey=True, layout='constrained')
    theta = response(w, 8)
    for ax, (values, title) in zip(axs, ((theta, '(a) Endpoint response'),
                                         (theta.cumsum(0), '(b) Cumulative response'))):
        for k, (x, y) in enumerate(PAIRS):
            ax.plot(range(9), values[:, y, x], color=COLORS[k], marker=('o', 's', '^', 'D')[k],
                    markersize=3.6, lw=1.3, label=PAIR_NAMES[k])
        ax.set(title=title, xlabel='Horizon in quarters', xticks=range(0, 9, 2))
        ax.axhline(0, color='#ACB8BD', lw=.7)
        ax.grid(axis='y', color='#E6EAED', lw=.6)
    axs[0].set_ylabel('Signed path sum')
    axs[0].legend(frameon=False, fontsize=7.1, loc='lower right')
    figure(fig, 'archived_horizons')


def read_edges_csv():
    with (ROOT / 'replication/draft_edges.csv').open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def monte_carlo_tables_and_figures():
    all_rows = read('monte_carlo.csv')
    coverage = read('coverage.csv')

    def subset(key, stage='3'):
        return [r for r in all_rows if r['scenario'] == key and r['stage'] == stage]

    def mean(rows, metric):
        return np.mean([float(r[metric]) for r in rows])

    def recovery_rows(items):
        metrics = ('f1', 'skeleton_f1', 'lag_f1', 'core_paths', 'all_core', 'shapley_mae')
        return [[name, len(rows), *(f'{mean(rows, m):.3f}' for m in metrics)] for name, rows in items]

    ablation = ('Naive stack', 'Within-province lags', '+ Two-way effects', '+ Variable-wise factors')
    data = []
    for scenario in ('baseline', 'factor'):
        rows = recovery_rows([(title, subset(scenario, str(k))) for k, title in enumerate(ablation)])
        data.append([[SCENARIOS[scenario] if k == 0 else '', *row] for k, row in enumerate(rows)])
    hdr = ['Design', 'Stage', 'Reps.', r'$F_1$', 'Skeleton', 'Lagged', 'Path', 'All three', 'MAE']
    write_table('sim_ablation', hdr, 'llrrrrrrr', data,
                'Cumulative DYNOTEARS ablation on identical synthetic panels.',
                'tab:ablation', r'All versions standardize before penalization. Skeleton and lagged entries '
                r'are $F_1$ scores, Path is the fraction of three complete directed routes, and '
                r'All three is the fraction with all routes recovered. MAE is unconditional Shapley error.')
    scenarios = [(SCENARIOS[k], subset(k)) for k in SCENARIOS if k not in ('groups', 'break', 'nonlinear')]
    write_table('sim_stress', [*hdr[1:2], *hdr[2:]], 'lrrrrrrr', [recovery_rows(scenarios)],
                'Graph recovery and unconditional path error across linear simulation designs.',
                'tab:sim_results', 'The full preprocessing pipeline is used. All estimates, including those with '
                'missing or reversed paths, enter the Shapley MAE.')
    shifts = []
    for k in ('groups', 'break'):
        first, second = subset(k, 'first'), subset(k, 'second')
        values = np.array([float(r['contrast']) for r in first])
        truth = float(first[0]['truth_contrast'])
        shifts.append([SCENARIOS[k], len(first), f'${truth:+.3f}$', f'${values.mean():+.3f}$',
                       f'{np.mean(np.sign(values) == np.sign(truth)):.3f}',
                       f'{mean(first, "radius"):.3f}', f'{mean(second, "radius"):.3f}'])
    write_table('sim_shifts', ['Design', 'Reps.', 'True change', 'Mean change', 'Correct sign',
                               r'Mean $\rho_1$', r'Mean $\rho_2$'],
                'lrrrrrr', [shifts], 'Split-model performance under synthetic heterogeneity and a known break.',
                'tab:sim_shifts', r'The change is group 2 minus group 1 or post minus pre. The quantities are '
                r'$\phi_{\mathrm{AGR}}$ for EHD$\to$NPL and $\phi_{\mathrm{GOV}}$ for FLD$\to$SPR at $H=8$. '
                'The last two columns are mean companion radii for the separate fits.')
    quantity_names = {
        'EHD_AGR_W0': r'$W_0[\mathrm{AGR},\mathrm{EHD}]$',
        'GOV_SPR_W0': r'$W_0[\mathrm{SPR},\mathrm{GOV}]$',
        'AGR_EHD_NPL_H8': r'EHD$\to$NPL, $\phi_{\mathrm{AGR}}$',
        'GOV_FLD_SPR_H8': r'FLD$\to$SPR, $\phi_{\mathrm{GOV}}$',
        'TOTAL_EHD_NPL_H8': r'EHD$\to$NPL, total',
    }
    groups = []
    for scenario in ('baseline', 'factor'):
        panel = [r for r in coverage if r['scenario'] == scenario]
        rows = []
        for key, name in quantity_names.items():
            found = [r for r in panel if r['quantity'] == key]
            rate = mean(found, 'covered')
            rows.append([SCENARIOS[scenario] if not rows else '', name, len(found), found[0]['B'],
                         f'{rate:.3f}', f'{mean(found, "width"):.3f}',
                         f'{mean(found, "zero_fraction"):.3f}'])
        groups.append(rows)
    write_table('sim_coverage', ['Design', 'Quantity', 'Reps.', r'$B$', 'Coverage', 'Width', 'Zero fraction'],
                'llrrrrr', groups, r'Monte Carlo coverage of nominal 90\% joint block percentile bands.',
                'tab:coverage', 'Widths and zero fractions are averaged over outer replications. '
                r'Path quantities are cumulative at $H=8$ and all quantities use input units. '
                'Unselected quantities contribute zeros.')
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.0), layout='constrained')
    tick_names = ['Naive\nstack', 'Within-\nprovince', '+ Two-way\neffects', '+ Factors']
    for s, color, symbol in zip(('baseline', 'factor'), COLORS, ('o', 's')):
        stages = [subset(s, str(k)) for k in range(4)]
        for ax, metric in zip(axs, ('f1', 'shapley_mae')):
            estimates = [np.array([float(r[metric]) for r in group]) for group in stages]
            means = [a.mean() for a in estimates]
            se = [a.std(ddof=1) / np.sqrt(len(a)) for a in estimates]
            ax.errorbar(range(4), means, yerr=se, marker=symbol, color=color, lw=1.45,
                        ms=4, capsize=2, label=SCENARIOS[s])
    for ax, label, title in zip(axs, ('Directed $F_1$', 'Shapley MAE'), ('(a) Edge recovery', '(b) Path attribution')):
        ax.set(xticks=range(4), xticklabels=tick_names, ylabel=label, title=title)
        ax.grid(axis='y', color='#DEE5E7', linewidth=.6)
        ax.set_axisbelow(True)
    axs[0].legend(frameon=False, fontsize=7.5)
    figure(fig, 'sim_ablation')
    sensitivity = read('simulation_sensitivity.csv')
    groups_sens = []
    for case in ('baseline', 'factor'):
        data = [('0.001', 'No', subset(case))]
        for requested, restricted in ((0.01, 0), (0.03, 0), (0.001, 1)):
            found = [r for r in sensitivity if r['scenario'] == case and
                     float(r['threshold']) == requested and int(r['restricted']) == restricted]
            data.append((f'{requested:.3f}', 'Yes' if restricted else 'No', found))
        group = []
        for threshold, mask, found in data:
            entries = [f'{mean(found, key):.3f}'
                       for key in ('f1', 'all_core', 'shapley_mae', 'cycle_edges_pruned')]
            group.append([SCENARIOS[case] if not group else '', threshold, mask, *entries])
        groups_sens.append(group)
    write_table('sim_sensitivity', ['Design', 'Cutoff', 'Weather mask', r'$F_1$',
                                   'All three', 'MAE', 'Mean pruned'],
                'lrrrrrr', groups_sens, 'Support-cutoff and orientation-mask sensitivity in simulation.',
                'tab:sim_sensitivity', 'Each row uses the same 60 draws within design. The mask forbids '
                'direct finance-to-weather contemporaneous arrows. Mean pruned is the average number of '
                'cyclic edges removed from the selected candidate after applying the cutoff.')
    nonlinear = subset('nonlinear')
    mac = {}
    for s, prefix in (('baseline', 'Base'), ('factor', 'Factor')):
        for stage in (0, 2, 3):
            rows = subset(s, str(stage))
            for metric, suffix in (('f1', 'Fone'), ('core_paths', 'Paths'),
                                   ('all_core', 'All'), ('shapley_mae', 'MAE')):
                mac[prefix + ('Naive', '', 'FE', 'Full')[stage] + suffix] = f'{mean(rows, metric):.3f}'
    mac['RepCount'] = str(len(subset('baseline')))
    mac['CoverageRepCount'] = str(groups[0][0][2])
    mac['CoverageDraws'] = str(groups[0][0][3])
    all_cover = [float(row[4]) for group in groups for row in group]
    mac['CoverageRange'] = f'{min(all_cover):.3f}--{max(all_cover):.3f}'
    mac['NonlinearSkeleton'] = f'{mean(nonlinear, "skeleton_f1"):.3f}'
    mac['NonlinearPathRate'] = f'{mean(nonlinear, "core_paths"):.3f}'
    mac['BootstrapEdgeZeroRate'] = f'{mean([r for r in coverage if r["quantity"] in ("EHD_AGR_W0", "GOV_SPR_W0")], "zero_fraction"):.3f}'
    mac['ProjectedFitFraction'] = f'{np.mean([float(r["cycle_edges_pruned"]) > 0 for r in all_rows]):.3f}'
    (TABLES / 'sim_macros.tex').write_text(
        '\n'.join(r'\newcommand{\MC' + name + '}{' + val + '}' for name, val in mac.items()) + '\n',
        encoding='utf-8')


if __name__ == '__main__':
    TABLES.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    archive_tables_and_figures()
    if (RESULTS / 'monte_carlo.csv').exists() and (RESULTS / 'coverage.csv').exists():
        monte_carlo_tables_and_figures()
    else:
        print('Archived tables regenerated. Run the simulation and coverage commands for Section 5.')

