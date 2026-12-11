import sys, os, glob, json, itertools
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

dirs, OUT = sys.argv[1:-1], sys.argv[-1]
os.makedirs(OUT, exist_ok=True)
ALL = pd.concat([pd.read_csv(f) for d in dirs for f in sorted(glob.glob(os.path.join(d, 'results', '*.csv')))], ignore_index=True)
META = pd.DataFrame([json.load(open(f)) for d in dirs for f in sorted(glob.glob(os.path.join(d, 'results', '*.json')))])
ALL = ALL.drop_duplicates(['tag', 'case', 'subset', 'region'])
SEEDS = sorted(ALL.seed.unique()); NS = len(SEEDS)
print('runs:', ALL.tag.nunique(), 'seeds:', SEEDS, 'cases:', ALL.case.nunique())
FUS = ['E', 'L', 'A']; FNAME = {'E': 'Early', 'L': 'Late', 'A': 'Adaptive'}
REG = ['WT', 'TC', 'ET']
ALL.to_csv(os.path.join(OUT, 'all_results_long.csv'), index=False)

def ms(s, d=3): return f'{s.mean():.{d}f} ± {s.std(ddof=1):.{d}f}'

# per-run means over cases & 15 subsets
per_run = ALL.groupby(['fusion', 'dropout', 'seed', 'region'])[['dice', 'hd95']].mean().reset_index()
full_run = ALL[ALL.n_mod == 4].groupby(['fusion', 'dropout', 'seed', 'region'])[['dice', 'hd95']].mean().reset_index()

rows = []
for f in FUS:
    for md in [False, True]:
        r = {'Fusion': FNAME[f], 'Modality dropout': 'yes' if md else 'no'}
        for reg in REG:
            s = per_run[(per_run.fusion == f) & (per_run.dropout == md) & (per_run.region == reg)]
            r[f'Dice {reg} (15 subsets)'] = ms(s.dice); r[f'HD95 {reg} (15 subsets)'] = ms(s.hd95, 1)
        for reg in REG:
            s = full_run[(full_run.fusion == f) & (full_run.dropout == md) & (full_run.region == reg)]
            r[f'Dice {reg} (full)'] = ms(s.dice)
        rows.append(r)
T1 = pd.DataFrame(rows); T1.to_csv(os.path.join(OUT, 'table1_main_mean_sd.csv'), index=False)

# per subset (mean over seeds of per-run subset means)
per_sub = ALL.groupby(['fusion', 'dropout', 'seed', 'region', 'subset', 'n_mod']).dice.mean().reset_index()
psm = per_sub.groupby(['region', 'subset', 'n_mod', 'fusion', 'dropout']).dice.mean().unstack(['fusion', 'dropout'])
order = per_sub[['subset', 'n_mod']].drop_duplicates().sort_values(['n_mod', 'subset'])
psm.round(3).to_csv(os.path.join(OUT, 'table3_per_subset.csv'))

# cost
cost = META.groupby(['fusion', 'dropout']).agg(params_M=('params_M', 'first'), sec_per_epoch=('sec_per_epoch', 'mean'),
                                                train_min=('train_min', 'mean'), peak_mem_gb=('peak_mem_gb', 'mean'),
                                                eval_min=('eval_min', 'mean')).round(2)
cost.to_csv(os.path.join(OUT, 'table4_cost.csv'))

# factorial + decision rule
fact = []
for reg in REG:
    d = per_run[per_run.region == reg]
    cell = d.groupby(['fusion', 'dropout']).dice
    M = cell.mean().unstack('dropout'); pooled = float(np.sqrt(cell.var(ddof=1).mean()))
    ps = per_sub[per_sub.region == reg].groupby(['subset', 'fusion', 'dropout']).dice.mean().unstack(['fusion', 'dropout'])
    def add(name, eff, es):
        cons = float((np.sign(es) == np.sign(eff)).mean())
        fact.append({'region': reg, 'effect': name, 'delta_dice': round(eff, 4), 'pooled_SD': round(pooled, 4),
                     '2xSD': round(2 * pooled, 4), 'sign_consistency': round(cons, 2),
                     'verdict': 'meaningful' if abs(eff) > 2 * pooled and cons >= 0.8 else 'inconclusive'})
    add('Modality dropout (on - off), avg over fusions', float((M[True] - M[False]).mean()),
        pd.concat([ps[(f, True)] - ps[(f, False)] for f in FUS], axis=1).mean(axis=1))
    for f in FUS:
        add(f'Modality dropout within {FNAME[f]}', float(M.loc[f, True] - M.loc[f, False]), ps[(f, True)] - ps[(f, False)])
    for a, b in itertools.combinations(FUS, 2):
        for md in [False, True]:
            add(f'Fusion {FNAME[b]} - {FNAME[a]} ({"with" if md else "without"} dropout)', float(M.loc[b, md] - M.loc[a, md]),
                ps[(b, md)] - ps[(a, md)])
        add(f'Interaction ({FNAME[b]} - {FNAME[a]}) x dropout', float((M.loc[b, True] - M.loc[a, True]) - (M.loc[b, False] - M.loc[a, False])),
            (ps[(b, True)] - ps[(a, True)]) - (ps[(b, False)] - ps[(a, False)]))
FACT = pd.DataFrame(fact); FACT.to_csv(os.path.join(OUT, 'table5_factorial_decision.csv'), index=False)

# full-modality cost of dropout
fr = []
for reg in REG:
    d = full_run[full_run.region == reg]; cell = d.groupby(['fusion', 'dropout']).dice
    M = cell.mean().unstack('dropout'); pooled = float(np.sqrt(cell.var(ddof=1).mean()))
    for f in FUS:
        e = float(M.loc[f, True] - M.loc[f, False])
        fr.append({'region': reg, 'fusion': FNAME[f], 'delta_dice_full_modality (on - off)': round(e, 4), '2xSD': round(2 * pooled, 4),
                   'verdict': 'meaningful' if abs(e) > 2 * pooled else 'inconclusive'})
pd.DataFrame(fr).to_csv(os.path.join(OUT, 'table2_full_modality_dropout_effect.csv'), index=False)

# which modality matters most: paired marginal gain Dice(S+m) - Dice(S), over the 7 non-empty S without m (dropout-trained models)
mods = ['T1', 'T1CE', 'T2', 'FLAIR']
D = per_sub[per_sub.dropout == True].groupby(['region', 'subset']).dice.mean()
def key(ms): return '+'.join(m for m in mods if m in ms)
mi = []
for reg in REG:
    for m in mods:
        gains = []
        for k in range(1, 4):
            for S in itertools.combinations([x for x in mods if x != m], k):
                gains.append(D[(reg, key(set(S) | {m}))] - D[(reg, key(S))])
        mi.append({'region': reg, 'modality': m, 'Dice alone': round(D[(reg, m)], 3),
                   'mean gain when added': round(float(np.mean(gains)), 3), 'min gain': round(float(np.min(gains)), 3), 'max gain': round(float(np.max(gains)), 3)})
MI = pd.DataFrame(mi); MI.to_csv(os.path.join(OUT, 'table6_modality_importance.csv'), index=False)

# Dice vs number of modalities
nm = per_sub.groupby(['fusion', 'dropout', 'seed', 'region', 'n_mod']).dice.mean().reset_index()
NM = nm.groupby(['region', 'n_mod', 'fusion', 'dropout']).dice.agg(['mean', 'std']).round(3)
NM.to_csv(os.path.join(OUT, 'table7_by_n_modalities.csv'))

# ---------- figures ----------
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans'})
C = {False: '#9aa5b1', True: '#2b6cb0'}
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, reg in zip(axes, REG):
    d = per_run[per_run.region == reg]
    for k, md in enumerate([False, True]):
        g = d[d.dropout == md].groupby('fusion').dice
        mu, sd = g.mean().reindex(FUS), g.std(ddof=1).reindex(FUS)
        x = np.arange(3) + (k - 0.5) * 0.36
        ax.bar(x, mu, 0.36, yerr=sd, capsize=3, color=C[md], label='with modality dropout' if md else 'without modality dropout')
        for xi, v, e in zip(x, mu, sd): ax.text(xi, v + e + 0.015, f'{v:.2f}', ha='center', fontsize=7)
    ax.set_xticks(range(3)); ax.set_xticklabels([FNAME[f] for f in FUS]); ax.set_title(reg)
    ax.set_ylim(0, 1); ax.spines[['top', 'right']].set_visible(False)
axes[0].set_ylabel(f'Dice (mean of 15 subsets; mean ± SD, {NS} seeds)')
axes[0].legend(fontsize=7, frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig1_main_bars.png'), dpi=300); fig.savefig(os.path.join(OUT, 'fig1_main_bars.pdf')); plt.close(fig)

cols = [(f, md) for md in [False, True] for f in FUS]
fig, axes = plt.subplots(1, 3, figsize=(12, 5.6), gridspec_kw={'wspace': 0.08})
for ax, reg in zip(axes, REG):
    T = psm.loc[reg].droplevel('n_mod').reindex(order.subset)[cols]
    im = ax.imshow(T.values, cmap='viridis', vmin=0, vmax=1, aspect='auto')
    ax.set_yticks(range(len(T))); ax.set_yticklabels(T.index if reg == 'WT' else [], fontsize=7)
    ax.set_xticks(range(6)); ax.set_xticklabels([f'{f}{"+MD" if md else ""}' for f, md in cols], fontsize=8)
    for i in range(T.shape[0]):
        for j in range(T.shape[1]):
            v = T.values[i, j]; ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=6, color='w' if v < 0.6 else 'k')
    ax.axvline(2.5, color='w', lw=2); ax.set_title(f'{reg} Dice')
fig.colorbar(im, ax=axes, shrink=0.8)
fig.savefig(os.path.join(OUT, 'fig2_heatmap_subsets.png'), dpi=300, bbox_inches='tight'); fig.savefig(os.path.join(OUT, 'fig2_heatmap_subsets.pdf'), bbox_inches='tight'); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
mk = {'E': 'o', 'L': 's', 'A': '^'}
for ax, reg in zip(axes, REG):
    for f in FUS:
        for md in [False, True]:
            s = NM.loc[reg].xs((f, md), level=['fusion', 'dropout'])
            ax.errorbar(s.index, s['mean'], yerr=s['std'], marker=mk[f], color=C[md], ls='-' if md else '--', capsize=2, ms=4,
                         label=f'{FNAME[f]}{" + dropout" if md else ""}')
    ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel('number of available modalities'); ax.set_title(reg); ax.set_ylim(0, 1)
    ax.spines[['top', 'right']].set_visible(False)
axes[0].set_ylabel('Dice'); axes[0].legend(fontsize=6, frameon=False, ncol=2, loc='lower right')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig3_by_n_modalities.png'), dpi=300); fig.savefig(os.path.join(OUT, 'fig3_by_n_modalities.pdf')); plt.close(fig)

# ---------- LaTeX tables ----------
def tex_main():
    L = ['\\begin{table*}[t]', '\\centering',
         f'\\caption{{Dice (mean $\\pm$ SD over {NS} seeds) on the BraTS 2020 test split (74 cases). "Missing" = mean over all 15 non-empty modality subsets; "Full" = all four modalities available.}}',
         '\\label{tab:main}', '\\begin{tabular}{llcccccc}', '\\toprule',
         ' & & \\multicolumn{3}{c}{Missing (15 subsets)} & \\multicolumn{3}{c}{Full (4 modalities)} \\\\',
         '\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}', 'Fusion & Mod. dropout & WT & TC & ET & WT & TC & ET \\\\', '\\midrule']
    for _, r in T1.iterrows():
        v = [r[f'Dice {g} (15 subsets)'] for g in REG] + [r[f'Dice {g} (full)'] for g in REG]
        L.append(f"{r['Fusion']} & {r['Modality dropout']} & " + ' & '.join(x.replace('±', '$\\pm$') for x in v) + ' \\\\')
    L += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    return '\n'.join(L)
def tex_cost():
    L = ['\\begin{table}[t]', '\\centering', '\\caption{Computational cost on one NVIDIA T4 GPU (mean over runs).}', '\\label{tab:cost}',
         '\\begin{tabular}{lcccc}', '\\toprule', 'Fusion & Params (M) & s/epoch & Train (min) & Peak mem. (GB) \\\\', '\\midrule']
    for f in FUS:
        c = cost.loc[f].mean()
        L.append(f'{FNAME[f]} & {c.params_M:.2f} & {c.sec_per_epoch:.0f} & {c.train_min:.1f} & {c.peak_mem_gb:.2f} \\\\')
    L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    return '\n'.join(L)
def tex_fact():
    L = ['\\begin{table}[t]', '\\centering', '\\small',
         '\\caption{Factorial effects on Dice (mean over 15 subsets). An effect is \\emph{meaningful} if $|\\Delta| > 2\\times$ pooled SD and its sign agrees in $\\geq 80\\%$ of subsets.}',
         '\\label{tab:fusion}', '\\begin{tabular}{llccc}', '\\toprule', 'Region & Effect & $\\Delta$Dice & 2$\\times$SD & Verdict \\\\', '\\midrule']
    keep = FACT[~FACT.effect.str.contains('within')]
    for _, r in keep.iterrows():
        L.append(f"{r.region} & {r.effect.replace(' x ', ' $\\times$ ')} & {r.delta_dice:+.3f} & {r['2xSD']:.3f} & {r.verdict} \\\\")
    L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    return '\n'.join(L)
def tex_mod():
    L = ['\\begin{table}[t]', '\\centering', '\\caption{Contribution of each modality (models trained with modality dropout): Dice when the modality is the only input, and mean [min, max] Dice gain when it is added to each of the seven non-empty subsets without it.}', '\\label{tab:modimp}',
         '\\begin{tabular}{llcc}', '\\toprule', 'Region & Modality & Dice alone & Gain when added \\\\', '\\midrule']
    for _, r in MI.iterrows():
        L.append(f"{r.region} & {r.modality.replace('T1CE','T1ce')} & {r['Dice alone']:.3f} & {r['mean gain when added']:+.3f} [{r['min gain']:+.3f}, {r['max gain']:+.3f}] \\\\")
    L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    return '\n'.join(L)
open(os.path.join(OUT, 'tables_latex.tex'), 'w').write('% requires \\usepackage{booktabs}\n\n' + tex_main() + '\n\n' + tex_cost() + '\n\n' + tex_fact() + '\n\n' + tex_mod() + '\n')

pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(T1.to_string()); print(cost); print(FACT.to_string()); print(pd.DataFrame(fr).to_string()); print(MI.to_string())
print(NM.unstack(['fusion', 'dropout'])['mean'].to_string())
