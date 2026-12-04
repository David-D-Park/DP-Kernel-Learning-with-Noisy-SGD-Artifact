"""Render the manuscript comparison panels from verified per-method records."""
import json
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, MaxNLocator

colors_dict = {'Noisy_SGD RFF MSE': 'red', 'Noisy_SGD RFF LogCosh': 'mediumvioletred', 'Noisy_SGD RFF Huber': 'magenta', 'Noisy_SGD RFF Smoothed_Hinge': 'darkviolet', 'Baseline RFF MSE': 'blue', 'Baseline Nystrom MSE': 'dodgerblue', 'Closed_Form RFF MSE': 'green', 'Closed_Form Nystrom MSE': 'limegreen', 'Closed_Form RP MSE': 'mediumaquamarine', 'Closed_Form RFF Huber': 'darkgreen', 'Closed_Form Nystrom Huber': 'teal', 'Closed_Form RP Huber': 'mediumturquoise', 'Closed_Form RFF LogCosh': 'forestgreen', 'Closed_Form Nystrom LogCosh': 'seagreen', 'Closed_Form RP LogCosh': 'aquamarine', 'Closed_Form RFF Smoothed_Hinge': 'darkorchid', 'Closed_Form Nystrom Smoothed_Hinge': 'mediumorchid', 'Closed_Form RP Smoothed_Hinge': 'plum', 'ObjPert RFF MSE': 'gold', 'ObjPert Nystrom MSE': 'yellow', 'ObjPert RP MSE': 'khaki', 'ObjPert RFF Huber': 'darkgoldenrod', 'ObjPert Nystrom Huber': 'orange', 'ObjPert RP Huber': 'wheat', 'ObjPert RFF LogCosh': 'saddlebrown', 'ObjPert Nystrom LogCosh': 'peru', 'ObjPert RP LogCosh': 'burlywood', 'ObjPert RFF Smoothed_Hinge': 'olive', 'ObjPert Nystrom Smoothed_Hinge': 'yellowgreen', 'ObjPert RP Smoothed_Hinge': 'palegoldenrod'}
algorithm_markers = {'Noisy_SGD': 'o', 'Baseline': '^', 'Closed_Form': 's', 'ObjPert': '*'}
loss_linestyles = {'MSE': '-', 'Huber': '--', 'LogCosh': '-.', 'Smoothed_Hinge': ':'}
loss_order = {'MSE': 0, 'Huber': 1, 'LogCosh': 2, 'Smoothed_Hinge': 3}
order_mapping = {'Noisy_SGD': 0, 'Baseline': 1, 'Closed_Form': 2, 'ObjPert': 3}
feature_order = {'RFF': 0, 'Nystrom': 1, 'RP': 2}

# (algo, feature, loss) tuples of interest for synthetic experiments.
SYNTHETIC_INTERESTED = [
    ('Noisy_SGD', 'RFF', 'MSE'),
    ('Baseline', 'RFF', 'MSE'),
    ('Closed_Form', 'RFF', 'MSE'),
    ('Closed_Form', 'RP', 'MSE'),
]

REAL_INTERESTED = [
    ('Noisy_SGD', 'RFF', 'MSE'),
    ('Noisy_SGD', 'RFF', 'Huber'),
    ('Baseline', 'RFF', 'MSE'),
    ('Closed_Form', 'RFF', 'MSE'),
    ('Closed_Form', 'RP', 'MSE'),
    ('ObjPert', 'RFF', 'Huber'),
]


def label_for(key, isSelection):
    algo, feature, loss = key
    feature = feature.replace('Nystrom', 'Nys')
    loss = loss.replace('Smoothed_Hinge', 'SH').replace('LogCosh', 'LC').replace('MSE','SQ')
    if algo == 'Noisy_SGD':
        if isSelection:
            return f'{"Alg. 1" if loss == "SQ" else "Alg. 2"}'
        return 'Alg. 1' if loss == 'SQ' else f'Alg. 2 ({loss})'
    if algo == 'Baseline':
        return f'OutPert ({feature})'
    if algo == 'Closed_Form':
        return f'Ridge ({feature})'
    if algo == 'ObjPert':
        if isSelection:
            return f'ObjPert ({feature})'
        return f'ObjPert ({feature}, {loss})'
    return f'{"Ridge" if algo == "Closed_Form" else "ObjPert"} ({feature}, {loss})'


def plot_group(records, group, output, selection, unrestricted=False):
    # Exact output dimensions; layout uses the rendered legend/text extents.
    fig = plt.figure(figsize=(3.4, 7.6))
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    axes = [fig.add_axes([0.12, 0.7 - 0.25*i, 0.86, 0.20]) for i in range(3)]
    handles = {}
    for ax, exp in zip(axes, group):
        record = records[str(exp)]
        dtype = record["dataset"]
        eps = np.asarray(record["epsilons"])
        classification = exp in (28, 30, 34)
        puma = exp in (24, 25, 27)
        curves = []
        for method in record["methods"]:
            rows = method["unrestricted"] if unrestricted else method["primary"]
            curves.append((tuple(method["key"]), np.array([r["mean"] for r in rows]),
                           np.array([r["ci95"] for r in rows])))
        isSynthetic = dtype.lower() == 'synthetic'
        if exp in (24, 25, 27):
            isPuma = True
        else:
            isPuma = False
        order = np.argsort(eps)
        x = eps[order]
        ax.set_xscale('log')
        ax.set_yscale('linear' if classification else 'log')
        for key, mean, ci in curves:
            algo, feature, loss = key
            if algo == 'Closed_Form' and loss != 'MSE':
                continue
            if selection == 1:
                if isSynthetic and (algo, feature, loss) not in SYNTHETIC_INTERESTED:
                    continue
                if not isSynthetic and (algo, feature, loss) not in REAL_INTERESTED:
                    continue
            mean, ci = mean[order], ci[order]
            color = colors_dict.get(' '.join(key), 'gray')
            lower = mean - ci
            if not classification:
                # Mask nonpositive CI endpoints instead of inventing positive values.
                lower = np.where(lower > 0, lower, np.nan)
            ax.fill_between(x, lower, mean + ci, color=color, alpha=0.12, zorder=2)
            line, = ax.plot(x, mean, color=color, marker=algorithm_markers.get(algo, 'D'),
                           linestyle=loss_linestyles.get(loss, '-'), linewidth=1.05,
                           markersize=3 if algo != 'ObjPert' else 4,
                           markerfacecolor='none' if loss == 'LogCosh' else color,
                           markeredgewidth=0.65, label=label_for(key, selection == 1),
                           zorder=10 + loss_order.get(loss, 0))
            handles.setdefault(key, line)
        if isSynthetic:
            if exp == 20:
                dtype_name = f'Synthetic-{int(10)}'
            elif exp == 40:
                dtype_name = f'Synthetic-{int(20)}'
            elif exp == 41:
                dtype_name = f'Synthetic-{int(30)}'
        else:
            dtype_name = dtype
        ax.set_title(f'{dtype_name}', loc='left', fontsize=8, fontweight='bold', pad=4)
        ax.set_ylabel('Error rate' if classification else ('NMSE' if puma else 'MSE'), fontsize=7)
        if ax is axes[-1]:
            ax.set_xlabel(r'Privacy Budget ($\epsilon$)', fontsize=8, fontweight='bold', labelpad=3)
        ax.xaxis.set_major_locator(FixedLocator(x))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}' if value in (0.1, 1, 10) else f'{value:.3g}'))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis='both', which='major', width=1.1, length=3.5, labelsize=7)
        ax.tick_params(axis='x', which='major', width=1.5, length=4.5, pad=3)
        ax.tick_params(axis='both', which='minor', width=0.8, length=2)
        for tick in ax.get_xticklabels():
            tick.set_fontweight('bold')
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)
        ax.grid(True, which='both', alpha=0.2)
       # if puma and exp in (24, 25):
       #     ax.set_ylim((0.75, 1.0) if exp == 24 else (0.5, 1.1))
        if isPuma:
            lo, hi = ax.get_ylim()
            ticks = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
            ticks = ticks[(ticks >= lo) & (ticks <= hi) & (ticks > 0)]
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:.2f}'))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis='y', which='both', labelsize=7)

    ordered = sorted(handles, key=lambda k: (order_mapping[k[0]], feature_order.get(k[1], 99), loss_order.get(k[2], 99), k))
    legend = fig.legend(
        [handles[k] for k in ordered], [label_for(k, selection == 1) for k in ordered],
        loc='lower center', bbox_to_anchor=(0.5, 0.006),
        ncol=2, frameon=False, fontsize=6,
        handlelength=2.2, columnspacing=0.8, labelspacing=0.35,
        handletextpad=0.4, borderaxespad=0, borderpad=0,
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_box = legend.get_window_extent(renderer).transformed(fig.transFigure.inverted())
    # Keep only 0.0456 inches below the legend. Allocate recovered space to panels.
    # Reserve measured tick/x-label space below the last axes, plus a small gap.
    last_box = axes[-1].get_window_extent(renderer)
    last_tight = axes[-1].get_tightbbox(renderer)
    bottom_decoration = (last_box.y0 - last_tight.y0) / fig.bbox.height
    bottom = legend_box.y1 + bottom_decoration + 0.014
    top = 1 - 0.20 / 7.6
    gap = 0.43 / 7.6  # Tick labels and next-panel title.
    panel_height = (top - bottom - 2 * gap) / 3
    if panel_height <= 0:
        raise ValueError('Legend is too tall for the requested figure size.')
    left, right = 0.12, 0.985
    for _ in range(3):
        for i, ax in enumerate(axes):
            y = top - (i + 1)*panel_height - i*gap
            ax.set_position([left, y, right-left, panel_height])
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        # Expand axes to the widest extent that keeps all tick text inside the page.
        left_extra = max(ax.get_window_extent(renderer).x0 - ax.get_tightbbox(renderer).x0
                         for ax in axes) / fig.bbox.width
        right_extra = max(ax.get_tightbbox(renderer).x1 - ax.get_window_extent(renderer).x1
                          for ax in axes) / fig.bbox.width
        left = max(0, left_extra) + 0.008
        right = 1 - max(0, right_extra) - 0.008
    for i, ax in enumerate(axes):
        ax.set_position([left, top-(i+1)*panel_height-i*gap, right-left, panel_height])
    output.mkdir(parents=True, exist_ok=True)
    stem = 'comparison_validation_selected_exp_' + '_'.join(map(str, group))
    for extension in ('jpg', 'pdf'):
        path = output / f'{stem}.{extension}'
        options = {"metadata": {"CreationDate": None, "ModDate": None}} if extension == 'pdf' else {}
        fig.savefig(path, dpi=600, facecolor='white', **options)
        print(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, default=Path('grouped_comparisons/curves.json'))
    parser.add_argument('--output', type=Path, default=Path('grouped_comparisons'))
    args = parser.parse_args()
    records = json.loads(args.records.read_text())['experiments']
    for group in ((20, 40, 41), (24, 25, 27), (28, 30, 34)):
        plot_group(records, group, args.output, 1)
        plot_group(records, group, args.output / 'all_methods', 0)
    plot_group(records, (28, 30, 34), args.output / 'unrestricted_epochs', 1, True)
    plot_group(records, (28, 30, 34), args.output / 'unrestricted_epochs/all_methods', 0, True)


if __name__ == '__main__':
    main()
