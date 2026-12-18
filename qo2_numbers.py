"""Recompute every summary number quoted in the ULTIMATE manuscript from the raw result files.

Writes qo2_results/manuscript_numbers.json (machine values) and the summary tables used
by the manuscript (qo2_results/tables/*.csv). usage: python qo2_numbers.py
"""
import os, sys, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd

R = HERE / 'qo2_results'
T = R / 'tables'
SEED = 83


def formula_of(set_, i, rows9, rows7):
    z = (rows7 if set_ == 'q7' else rows9)[int(i)][1]
    return ''.join(f'{e}{z.count(e)}' for e in 'CNOFH' if z.count(e))


def cluster_ci(delta, groups, rng, B=5000):
    g = pd.DataFrame(dict(d=delta, g=groups)).groupby('g').d.agg(['sum', 'count'])
    idx = rng.integers(len(g), size=(B, len(g)))
    boot = g['sum'].to_numpy()[idx].sum(1) / g['count'].to_numpy()[idx].sum(1)
    return float(np.quantile(boot, .025)), float(np.quantile(boot, .975))


def solver_table(S, groups, label, rng):
    rows = []
    m = S[S.variant == 'minao'].set_index('key')
    for v in ['minao', 'qo2_guess', 'insert', 'insert_gated', 'insert_blend']:
        x = S[S.variant == v].set_index('key').loc[m.index]
        d = (x.builds - m.builds).to_numpy()
        lo, hi = cluster_ci(d, groups.loc[m.index].to_numpy(), rng) if v != 'minao' else (0.0, 0.0)
        rows.append(dict(level=label, variant=v, n=len(x), builds=x.builds.mean(), delta=d.mean(), lo=lo, hi=hi,
                         fewer=float((d < 0).mean()), more=float((d > 0).mean()), conv=float(x.conv.mean()),
                         max_E_err=float(x.E_err.abs().max()), accepted=float(x.accepted.mean()) if v.startswith('insert') else np.nan,
                         wall_ratio=float(np.median(x.wall.to_numpy() / m.wall.to_numpy())),
                         t_model_med=float(x.t_model.median()), t_build_med=float(x.t_build.median())))
    return rows


def main():
    import pickle
    T.mkdir(exist_ok=True)
    N = {}
    rng = np.random.default_rng(SEED)
    cache = Path(os.environ.get('QO2_CACHE', HERE.parent / 'cache'))
    if (cache / 'qm9_rows.pkl').exists():
        rows9 = {r[0]: r for r in pickle.load(open(cache / 'qm9_rows.pkl', 'rb'))}
        rows7 = {r[0]: r for r in pickle.load(open(cache / 'qm7_rows.pkl', 'rb'))}
    else:  # stored mode: element strings of the test molecules saved in qo2_results/formulas.csv
        fz = pd.read_csv(R / 'formulas.csv')
        rows9 = {int(i): (int(i), z) for i, z, db in zip(fz.id, fz.z, fz.db) if db == 'qm9'}
        rows7 = {int(i): (int(i), z) for i, z, db in zip(fz.id, fz.z, fz.db) if db == 'q7'}
    # ---- gap attribution audit
    g = json.load(open(R / 'gap_attribution_adaptive_summary.json'))
    N.update(ga_n=g['records'], ga_pass=g['passed'], ga_fail=g['failed'], ga_max=g['max_abs_closure_eV'],
             ga_fixed_fail=g['fixed_failures'], ga_fixed_max=g['max_abs_closure_fixed_eV'],
             ga_composite=g['stages'].get('composite', 0), ga_adaptive=g['stages'].get('adaptive', 0),
             ga_cross=g['with_crossings'], ga_degen=g['near_degenerate_1e6'])
    # ---- reliability
    rk = pd.read_csv(R / 'reliability' / 'rank_condition.csv')
    rs = json.load(open(R / 'reliability' / 'summary.json'))
    st = pd.read_csv(R / 'reliability' / 'attribution_stability.csv').set_index('level')
    rp = pd.read_csv(R / 'reliability' / 'reparameterisation.csv')
    rel = {s: pd.read_csv(R / 'reliability' / f'singular_{s}.csv') for s in ['occ', 'vir', 'gen']}
    N.update(rank=sorted(set(rk[rk.threshold > 0]['rank'])),
             rel_null_max=max(float(r.relative.iloc[-4:].max()) for r in rel.values()),
             rel_next_min=min(float(r.relative.iloc[-5]) for r in rel.values()),
             rel_next_max=max(float(r.relative.iloc[-5]) for r in rel.values()),
             cond_min=float(rk[rk.threshold == 1e-7].cond_retained.min()), cond_max=float(rk[rk.threshold == 1e-7].cond_retained.max()),
             cond_ridge_max=float(rk[rk.threshold == 0].cond_with_ridge.max()),
             sign_all=rs['sign_stable_all'], sign_95=rs['sign_stable_95'], n_formulas_dev=rs['n_formulas'],
             rk_term_gap=float(st.loc['term_gap', 'spearman_median']), rk_group_gap=float(st.loc['group_gap', 'spearman_median']),
             rk_term_dens=float(st.loc['term_density', 'spearman_median']), rk_group_dens=float(st.loc['group_density', 'spearman_median']))
    a, b = rp.iloc[0], rp.iloc[1]
    N.update(rep_coef=100 * float(a.median_rel_coef_change), rep_fock=float(a.d_fock_meV), rep_gap=float(a.d_gap_mae_eV),
             rep_term=float(a.term_gap_spearman), rep_group=float(a.group_gap_spearman),
             drop_fock=float(b.d_fock_meV), drop_term=float(b.term_gap_spearman), drop_group=float(b.group_gap_spearman))
    # ---- chemistry
    cc = json.load(open(R / 'chemistry' / 'counts.json'))
    G = pd.read_csv(R / 'chemistry' / 'generalisation.csv')
    q = lambda s, split, lvl, m, c: float(G[(G.set == s) & (G.split == split) & (G.level.astype(str) == lvl) & (G.model == m)][c].iloc[0])
    nn = lambda s, split, lvl: int(G[(G.set == s) & (G.split == split) & (G.level.astype(str) == lvl) & (G.model == 'qo2')]['n'].iloc[0])
    N.update(dev_F=cc['dev_with_F'], t9_F=cc['test_with_F']['t9'], q7_conn=cc['q7_conn_in_dev'],
             sc_t9_novel=nn('t9', 'scaffold_class', 'novel_scaffold'), sc_t9_seen=nn('t9', 'scaffold_class', 'scaffold_in_dev'),
             sc_t9_acyc=nn('t9', 'scaffold_class', 'acyclic'), sc_t9_unres=nn('t9', 'scaffold_class', 'unresolved'),
             sc_t9_novel_gap=q('t9', 'scaffold_class', 'novel_scaffold', 'qo2', 'gap_mae'), sc_t9_seen_gap=q('t9', 'scaffold_class', 'scaffold_in_dev', 'qo2', 'gap_mae'),
             sc_t9_novel_fock=q('t9', 'scaffold_class', 'novel_scaffold', 'qo2', 'fock'), sc_t9_seen_fock=q('t9', 'scaffold_class', 'scaffold_in_dev', 'qo2', 'fock'),
             sc_t9_unres_gap=q('t9', 'scaffold_class', 'unresolved', 'qo2', 'gap_mae'),
             n_yes_gap=q('t9', 'hasN', 'True', 'qo2', 'gap_mae'), n_no_gap=q('t9', 'hasN', 'False', 'qo2', 'gap_mae'),
             f_yes_fock=q('t9', 'hasF', 'True', 'qo2', 'fock'), f_no_fock=q('t9', 'hasF', 'False', 'qo2', 'fock'),
             q7_noconn_n=nn('q7', 'conn_in_dev', 'False'), q7_noconn_gap=q('q7', 'conn_in_dev', 'False', 'qo2', 'gap_mae'),
             q7_noconn_fock=q('q7', 'conn_in_dev', 'False', 'qo2', 'fock'))
    tm = pd.read_csv(R / 'test_metrics.csv.gz')
    st_ = pd.read_csv(R / 'chemistry' / 'structures.csv')
    q7 = tm[(tm.set == 'q7') & (tm.model == 'qo2')].merge(st_[st_.set == 'q7'][['id', 'inchikey']], on='id')
    devkeys = set(st_[st_.set == 'dev'].inchikey.dropna())
    nov = q7[~q7.inchikey.isin(devkeys)]
    N.update(q7_novel_n=len(nov), q7_novel_gap=float(nov.gap_ae.mean()), q7_novel_dens=float(nov.density.mean()), q7_novel_fock=float(nov.matrix.mean()))
    # ---- calibration
    cal = json.load(open(R / 'calibration' / 'calibration.json'))
    cs = pd.read_csv(R / 'calibration' / 'summary.csv').set_index(['set', 'model'])
    cp = pd.read_csv(R / 'calibration' / 'paired.csv')
    N.update(cal_shift=-cal['shift'], cal_folds=cal['folds'], cal_oof_bias=cal['oof_bias'],
             cal_t9_before=float(cs.loc[('t9', 'qo2'), 'gap_mae']), cal_t9_after=float(cs.loc[('t9', 'qo2_shift'), 'gap_mae']),
             cal_t9_fock_before=float(cs.loc[('t9', 'qo2'), 'fock']), cal_t9_fock_after=float(cs.loc[('t9', 'qo2_shift'), 'fock']),
             cal_gap_delta_range=[float(cp[(cp.model == 'qo2_shift') & (cp.metric == 'gap_ae')].delta.min()), float(cp[(cp.model == 'qo2_shift') & (cp.metric == 'gap_ae')].delta.max())],
             cal_fock_delta_range=[float(cp[(cp.model == 'qo2_shift') & (cp.metric == 'fock')].delta.min()), float(cp[(cp.model == 'qo2_shift') & (cp.metric == 'fock')].delta.max())])
    # ---- physical residuals (STO-3G)
    P = pd.read_csv(R / 'physical_sto3g.csv.gz')
    prow = []
    for m in ['two_build', 'omni44', 'qo2d', 'qo2']:
        x = P[P.model == m]
        fin = x[np.isfinite(x.dk_bound)]
        prow.append(dict(model=m, n=len(x), comm=x.comm.median(), comm_p5=x.comm.quantile(.05), comm_p95=x.comm.quantile(.95),
                         disc=x.disc.median(), disc_p5=x.disc.quantile(.05), disc_p95=x.disc.quantile(.95),
                         stat=x.stat.median(), stat_p5=x.stat.quantile(.05), stat_p95=x.stat.quantile(.95),
                         dE=x.dE_mEh.median(), dE_p5=x.dE_mEh.quantile(.05), dE_p95=x.dE_mEh.quantile(.95), dE_min=x.dE_mEh.min(),
                         dk=fin.dk_bound.median(), sin_true=x.sin_to_aufbau.median(), dk_valid=float(x.dk_holds.mean()), delta_pos=float((x.delta_Eh > 0).mean()),
                         dk_ratio=float((fin.dk_bound / fin.sin_to_aufbau).median()),
                         q1=x.q1.median(), q1_lt1=float((x.q1 < 1).mean()), contraction_valid=float(x.contraction_holds.mean()),
                         contraction_valid_given_q=float(x[x.q1 < 1].contraction_holds.mean()),
                         phi=x.phi.median(), dens_err=x.dens_err.median(),
                         newton_n=int(x.newton_step.notna().sum()) if 'newton_step' in x else 0))
    PT = pd.DataFrame(prow); PT.to_csv(T / 'physical_sto3g_summary.csv', index=False)
    qn = P[(P.model == 'qo2') & P.newton_step.notna()]
    tb = P[(P.model == 'two_build') & P.newton_step.notna()]
    from scipy.stats import spearmanr
    N.update(phys=PT.set_index('model').to_dict('index'),
             newton_n=len(qn), newton_rho=float(spearmanr(qn.newton_step, qn.theta_ref)[0]),
             newton_ratio=float((qn.newton_step / qn.theta_ref).median()),
             mu_pos=float((qn.mu > 0).mean()), kant_valid=float((qn.theta_ref <= qn.kantorovich).mean()),
             kant_ratio=float((qn.kantorovich / qn.theta_ref).median()),
             newton_tb_ratio=float((tb.newton_step / tb.theta_ref).median()) if len(tb) else np.nan,
             phys_comm_med=float(PT.set_index('model').loc['qo2', 'comm']), dk_ratio=float(PT.set_index('model').loc['qo2', 'dk_ratio']))
    # ---- solver protocols
    S = pd.read_csv(R / 'solver_sto3g.csv'); S['key'] = S.set + '_' + S.id.astype(str)
    grp = pd.Series({k: formula_of(s, i, rows9, rows7) for k, s, i in zip(S.key, S.set, S.id)})
    srows = solver_table(S, grp, 'STO-3G', rng)
    bt = R / 'basis' / 'solver_rhf_def2-svp.csv'
    if bt.exists():
        SB = pd.read_csv(bt)
        SB['key'] = SB['id']
        rows_b = rows9
        gb = pd.Series({k: ''.join(f'{e}{rows_b[int(k.split("_")[1])][1].count(e)}' for e in 'CNOFH' if rows_b[int(k.split("_")[1])][1].count(e)) for k in SB.key.unique()})
        srows += solver_table(SB, gb, 'def2-SVP', rng)
    ST = pd.DataFrame(srows); ST.to_csv(T / 'solver_summary.csv', index=False)
    N['solver'] = {f"{r['level']}|{r['variant']}": r for r in srows}
    # ---- larger basis
    fb = R / 'basis' / 'fit_rhf_def2-svp.json'
    if fb.exists() and (R / 'basis' / 'test_rhf_def2-svp.csv').exists():
        info = json.load(open(fb)); N['basis_fit'] = info
        B = pd.read_csv(R / 'basis' / 'test_rhf_def2-svp.csv')
        B['gap_err'] = B.gap - B.ref_gap
        brow = []
        for m in ['two_build', 'lin_extrap', 'sto3g_transfer', 'qo2d', 'qo2']:
            x = B[B.model == m]
            brow.append(dict(model=m, n=len(x), gap_mae=x.gap_ae.mean(), gap_bias=x.gap_err.mean(), homo=x.homo_err.abs().mean(), lumo=x.lumo_err.abs().mean(),
                             density=x.density.mean(), fock=x.matrix.mean(), angle=x.max_angle.mean(), dE=x.dE_mEh.median(), comm=x.comm.median(),
                             disc=x.disc.median(), stat=x.stat.median(), dk_valid=float(x.dk_holds.mean()), q1_lt1=float((x.q1 < 1).mean()),
                             contraction_valid=float(x.contraction_holds.mean())))
        BT = pd.DataFrame(brow); BT.to_csv(T / 'basis_summary.csv', index=False)
        N['basis'] = BT.set_index('model').to_dict('index')
        # paired QO2 vs two-build and vs transfer
        b0 = B[B.model == 'qo2'].set_index('id')
        pr = {}
        for base in ['two_build', 'sto3g_transfer', 'lin_extrap', 'qo2d']:
            x = B[B.model == base].set_index('id').loc[b0.index]
            for met in ['gap_ae', 'density', 'matrix']:
                d = (b0[met] - x[met]).to_numpy()
                ids = [int(k.split('_')[1]) for k in b0.index]
                gg = [''.join(f'{e}{rows9[i][1].count(e)}' for e in 'CNOFH' if rows9[i][1].count(e)) for i in ids]
                pr[f'{base}|{met}'] = dict(delta=float(d.mean()), ci=cluster_ci(d, np.array(gg), rng), better=float((d < 0).mean()))
        N['basis_paired'] = pr
        st = json.load(open(R / 'basis' / 'refs_status_rhf_def2-svp.json')) if (R / 'basis' / 'refs_status_rhf_def2-svp.json').exists() else None
        N['basis_refs'] = st
    json.dump(N, open(R / 'manuscript_numbers.json', 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in N.items() if not isinstance(v, dict)}, indent=1, default=float))


if __name__ == '__main__':
    main()
