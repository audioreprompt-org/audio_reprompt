"""Análisis agregado multi-run (teamrun_002) para las ablaciones B2 y B3.

Uso (desde la raíz del repositorio):
    uv run python ov_ablation_results/teamrun_002/scripts/aggregate_teamrun_002.py

Entradas:
    data/ablations/scores/      CLAP por id_prompt (reprompt, _cross, _raw)
    data/ablations/analysis/nlp_<RUN>/  métricas NLP por fila y por corpus
Salidas:
    ov_ablation_results/teamrun_002/agg_outputs/*.csv  y  agg_summary.json
"""

from __future__ import annotations

import json
import re
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
SCORES = ROOT / "data/ablations/scores"
ANALYSIS = ROOT / "data/ablations/analysis"
OUT = ROOT / "ov_ablation_results/teamrun_002/agg_outputs"
OUT.mkdir(parents=True, exist_ok=True)

RUNS = {
    "B2": {
        "R20261119_193015": 42,
        "R20261120_015035": 43,
        "R20261120_133827": 44,
        "R20261120_174707": 45,
    },
    "B3": {
        "R20261120_202228": 42,
        "R20261121_023949": 43,
        "R20261121_091142": 44,
        "R20261123_015439": 45,
    },
}
# Contrastes (A, B) -> Δ = A − B
CONTRASTS = {
    "B2": [("B2b", "B2a")],
    "B3": [("B3a", "B3b"), ("B3c", "B3b"), ("B3f", "B3b"), ("B3g", "B3b")],
}
TOST_MARGIN = 0.01
NLP_ROW_METRICS = [
    "mattr",
    "musical_vocab_density",
    "semantic_sim_raw_rep",
    "distinctiveness_cos_dist",
    "word_count_reprompt",
]
NLP_CORPUS_METRICS = [
    "mattr",
    "corpus_distinct_1",
    "corpus_distinct_2",
    "self_bleu",
    "inter_prompt_cos_dist",
    "musical_vocab_density",
    "coseno",
    "long_rep",
]
PAT = re.compile(r"_V3_(B\d[a-z])_(.+?)_(R\d{8}_\d{6})")


# --------------------------------------------------------------------------- carga
def load_experiment(exp: str) -> pd.DataFrame:
    rows = []
    for run, seed in RUNS[exp].items():
        for f in sorted(SCORES.glob(f"clap_score_results_reprompt_outputs_*_{exp}*_{run}.csv")):
            m = PAT.search(f.name)
            var, tag = m.group(1), m.group(2)
            stem = f.name.replace("clap_score_results_reprompt_outputs_", "").replace(".csv", "")
            rep = pd.read_csv(f)[["id_prompt", "text", "clap_score"]].rename(
                columns={"clap_score": "rep", "text": "reprompt_text"}
            )
            cross = pd.read_csv(SCORES / f"clap_score_results_prompt_outputs_{stem}_cross.csv")[
                ["id_prompt", "clap_score"]
            ].rename(columns={"clap_score": "cross"})
            raw = pd.read_csv(SCORES / f"clap_score_results_prompt_outputs_{stem}_raw.csv")[
                ["id_prompt", "clap_score"]
            ].rename(columns={"clap_score": "raw"})
            df = rep.merge(cross, on="id_prompt").merge(raw, on="id_prompt")
            nlp_f = ANALYSIS / f"nlp_{run}" / f"nlp_rows_{stem}.csv"
            if nlp_f.exists():
                nlp = pd.read_csv(nlp_f)[["id_prompt", "taste", *NLP_ROW_METRICS]]
                df = df.merge(nlp, on="id_prompt", how="left")
            df["variant"], df["tag"], df["run"], df["seed"] = var, tag, run, seed
            rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    out["gain"] = out["rep"] - out["raw"]
    out["cross_gain"] = out["cross"] - out["raw"]
    return out


def load_nlp_corpus(exp: str) -> pd.DataFrame:
    rows = []
    for run, seed in RUNS[exp].items():
        for f in sorted((ANALYSIS / f"nlp_{run}").glob("nlp_eval_*.csv")):
            m = PAT.search(f.name)
            if not m or not m.group(1).startswith(exp):
                continue
            d = pd.read_csv(f).iloc[0][NLP_CORPUS_METRICS].to_dict()
            d.update(variant=m.group(1), run=run, seed=seed)
            rows.append(d)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- estadística
def paired_stats(d: np.ndarray) -> dict:
    d = d[~np.isnan(d)]
    n = len(d)
    mean, sd = d.mean(), d.std(ddof=1)
    se = sd / np.sqrt(n)
    t, p = stats.ttest_1samp(d, 0.0)
    try:
        pw = stats.wilcoxon(d).pvalue
    except ValueError:
        pw = np.nan
    return dict(
        n=n, delta=mean, sd=sd, se=se, ci_lo=mean - 1.96 * se, ci_hi=mean + 1.96 * se,
        t=t, p_t=p, p_wilcoxon=pw, dz=mean / sd if sd > 0 else np.nan,
        pct_pos=float((d > 0).mean() * 100),
    )


def stratified_wilcoxon(groups: list[np.ndarray]) -> tuple[float, float]:
    """Signed-rank estratificado (suma de W+ por estrato, aproximación normal con empates)."""
    num, var = 0.0, 0.0
    for d in groups:
        d = d[(~np.isnan(d)) & (d != 0)]
        n = len(d)
        if n == 0:
            continue
        r = stats.rankdata(np.abs(d))
        w_plus = r[d > 0].sum()
        _, counts = np.unique(r, return_counts=True)
        num += w_plus - n * (n + 1) / 4
        var += n * (n + 1) * (2 * n + 1) / 24 - (counts**3 - counts).sum() / 48
    z = num / np.sqrt(var) if var > 0 else np.nan
    return z, 2 * stats.norm.sf(abs(z))


def meta(deltas: np.ndarray, ses: np.ndarray) -> dict:
    w = 1 / ses**2
    fe = (w * deltas).sum() / w.sum()
    se_fe = np.sqrt(1 / w.sum())
    q = (w * (deltas - fe) ** 2).sum()
    k = len(deltas)
    i2 = max(0.0, (q - (k - 1)) / q) * 100 if q > 0 else 0.0
    tau2 = max(0.0, (q - (k - 1)) / (w.sum() - (w**2).sum() / w.sum()))
    wr = 1 / (ses**2 + tau2)
    re_ = (wr * deltas).sum() / wr.sum()
    se_re = np.sqrt(1 / wr.sum())
    return dict(
        fe_delta=fe, fe_se=se_fe, fe_p=2 * stats.norm.sf(abs(fe / se_fe)),
        re_delta=re_, re_se=se_re, re_ci_lo=re_ - 1.96 * se_re, re_ci_hi=re_ + 1.96 * se_re,
        re_p=2 * stats.norm.sf(abs(re_ / se_re)), Q=q, p_Q=stats.chi2.sf(q, k - 1),
        I2=i2, tau2=tau2, sign_consistency=f"{int((deltas > 0).sum())}+/{int((deltas < 0).sum())}-",
    )


def tost(d: np.ndarray, margin: float) -> dict:
    d = d[~np.isnan(d)]
    n, m, se = len(d), d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    p_lo = stats.t.sf((m + margin) / se, n - 1)   # H0: Δ <= -margin
    p_hi = stats.t.cdf((m - margin) / se, n - 1)  # H0: Δ >= +margin
    ci90 = stats.t.ppf(0.95, n - 1) * se
    return dict(margin=margin, delta=m, ci90_lo=m - ci90, ci90_hi=m + ci90,
                p_lower=p_lo, p_upper=p_hi, p_tost=max(p_lo, p_hi))


def mixed_model(df: pd.DataFrame, metric: str, ref: str) -> tuple[pd.DataFrame, dict]:
    """CLAP_ijk = β0 + β_variante + u_run + v_prompt + ε  (efectos aleatorios cruzados)."""
    d = df[["variant", "run", "id_prompt", metric]].dropna().copy()
    d["g"] = 1
    d["id_prompt"] = d["id_prompt"].astype(str)
    formula = f"{metric} ~ C(variant, Treatment('{ref}'))"
    vc = {"run": "0 + C(run)", "prompt": "0 + C(id_prompt)"}
    model = smf.mixedlm(formula, d, groups="g", vc_formula=vc, re_formula="0")
    res = model.fit(reml=True, method=["powell", "lbfgs"])
    if not res.converged:
        raise RuntimeError(f"MixedLM did not converge for {metric} (ref={ref})")
    rows = []
    for name in res.fe_params.index:
        if name == "Intercept":
            continue
        v = re.search(r"\[T\.(.+)\]", name).group(1)
        b, se = res.fe_params[name], res.bse_fe[name]
        rows.append(dict(metric=metric, contrast=f"{v} - {ref}", beta=b, se=se,
                         ci_lo=b - 1.96 * se, ci_hi=b + 1.96 * se,
                         z=b / se, p=2 * stats.norm.sf(abs(b / se)),
                         converged=bool(res.converged)))
    vcomp = dict(zip(res.model.exog_vc.names, res.vcomp))
    vcomp["residual"] = res.scale
    vcomp["converged"] = bool(res.converged)
    # Wald omnibus para el factor variante
    k = len(rows)
    if k > 1:
        names = [n for n in res.fe_params.index if n != "Intercept"]
        b = res.fe_params[names].values
        cov = res.cov_params().loc[names, names].values
        w = float(b @ np.linalg.solve(cov, b))
        vcomp["wald_chi2"], vcomp["wald_df"], vcomp["wald_p"] = w, k, stats.chi2.sf(w, k)
    return pd.DataFrame(rows), {f"{metric}": vcomp}


# --------------------------------------------------------------------------- pipeline
def analyse(exp: str, summary: dict) -> None:
    df = load_experiment(exp)
    df.to_csv(OUT / f"{exp}_pooled_long.csv", index=False)
    variants = sorted(df["variant"].unique())
    ref = "B2a" if exp == "B2" else "B3b"
    S = summary.setdefault(exp, {})

    # Diseño muestral
    ids_by_run = {r: set(g["id_prompt"]) for r, g in df.groupby("run")}
    all_ids = set().union(*ids_by_run.values())
    S["design"] = dict(
        runs=len(ids_by_run), variants=variants, n_rows=len(df),
        n_per_variant=int(df.groupby("variant").size().iloc[0]),
        unique_prompts=len(all_ids),
        prompt_reuse_hist=pd.Series(
            [sum(i in s for s in ids_by_run.values()) for i in all_ids]
        ).value_counts().sort_index().to_dict(),
    )

    # Descriptivos por variante (pooled y por run)
    desc = df.groupby("variant").agg(
        n=("rep", "size"), rep=("rep", "mean"), rep_sd=("rep", "std"),
        cross=("cross", "mean"), cross_sd=("cross", "std"), raw=("raw", "mean"),
    ).reset_index()
    desc.to_csv(OUT / f"{exp}_descriptives_pooled.csv", index=False)
    by_run = df.groupby(["variant", "seed"]).agg(rep=("rep", "mean"), cross=("cross", "mean"),
                                                 raw=("raw", "mean")).reset_index()
    by_run.to_csv(OUT / f"{exp}_descriptives_by_run.csv", index=False)

    # Ganancia vs baseline (reprompt−raw, cross−raw) por variante, pooled + estratificado
    gain_rows = []
    for v in variants:
        sub = df[df["variant"] == v]
        for col in ("gain", "cross_gain"):
            ps = paired_stats(sub[col].values)
            z, pz = stratified_wilcoxon([g[col].values for _, g in sub.groupby("run")])
            per_run = sub.groupby("seed")[col].mean().round(4).to_dict()
            gain_rows.append(dict(variant=v, metric=col, **ps, z_strat=z, p_strat_wilcoxon=pz,
                                  per_run=json.dumps(per_run)))
    gains = pd.DataFrame(gain_rows)
    gains.to_csv(OUT / f"{exp}_gain_vs_baseline.csv", index=False)

    # Contrastes entre variantes
    wide = df.pivot_table(index=["run", "seed", "id_prompt"], columns="variant",
                          values=["rep", "cross", *NLP_ROW_METRICS]).reset_index()
    con_rows, meta_rows, perrun_rows = [], [], []
    for metric in ["rep", "cross", *NLP_ROW_METRICS]:
        for a, b in CONTRASTS[exp]:
            d_all = (wide[(metric, a)] - wide[(metric, b)]).values
            ps = paired_stats(d_all)
            groups, deltas, ses = [], [], []
            for seed, idx in wide.groupby(("seed", "")).groups.items():
                dr = (wide.loc[idx, (metric, a)] - wide.loc[idx, (metric, b)]).values
                groups.append(dr)
                pr = paired_stats(dr)
                deltas.append(pr["delta"])
                ses.append(pr["se"])
                perrun_rows.append(dict(metric=metric, contrast=f"{a} - {b}", seed=seed, **pr))
            z, pz = stratified_wilcoxon(groups)
            con_rows.append(dict(metric=metric, contrast=f"{a} - {b}", **ps,
                                 z_strat=z, p_strat_wilcoxon=pz))
            ses_a = np.array(ses)
            if np.all(ses_a > 0):
                meta_rows.append(dict(metric=metric, contrast=f"{a} - {b}",
                                      **meta(np.array(deltas), ses_a)))
    con = pd.DataFrame(con_rows)
    # Holm dentro de cada métrica (familia = contrastes del experimento; y m=3 sin A/A en B3)
    for metric, idx in con.groupby("metric").groups.items():
        for col in ("p_t", "p_strat_wilcoxon"):
            pv = con.loc[idx, col].values
            ok = ~np.isnan(pv)
            adj = np.full_like(pv, np.nan, dtype=float)
            if ok.any():
                adj[ok] = multipletests(pv[ok], method="holm")[1]
            con.loc[idx, f"{col}_holm"] = adj
            if exp == "B3":
                sub_idx = con.loc[idx].index[con.loc[idx, "contrast"] != "B3g - B3b"]
                pv3 = con.loc[sub_idx, col].values
                ok3 = ~np.isnan(pv3)
                adj3 = np.full_like(pv3, np.nan, dtype=float)
                if ok3.any():
                    adj3[ok3] = multipletests(pv3[ok3], method="holm")[1]
                con.loc[sub_idx, f"{col}_holm3"] = adj3
    con.to_csv(OUT / f"{exp}_contrasts_pooled.csv", index=False)
    pd.DataFrame(perrun_rows).to_csv(OUT / f"{exp}_contrasts_by_run.csv", index=False)
    pd.DataFrame(meta_rows).to_csv(OUT / f"{exp}_meta_analysis.csv", index=False)

    # Sensibilidad sin reutilización de prompts: colapsar a los 244 id_prompt únicos
    uniq = df.groupby(["id_prompt", "variant"])[["rep", "cross"]].mean().unstack("variant")
    u_rows = []
    for metric in ("rep", "cross"):
        for a, b in CONTRASTS[exp]:
            du = (uniq[metric][a] - uniq[metric][b]).dropna().values
            ps_u = paired_stats(du)
            ts_u = tost(du, TOST_MARGIN)
            u_rows.append(dict(metric=metric, contrast=f"{a} - {b}", **ps_u,
                               p_tost=ts_u["p_tost"], ci90_lo=ts_u["ci90_lo"], ci90_hi=ts_u["ci90_hi"]))
    udf = pd.DataFrame(u_rows)
    for metric, idx in udf.groupby("metric").groups.items():
        udf.loc[idx, "p_t_holm"] = multipletests(udf.loc[idx, "p_t"], method="holm")[1]
    udf.to_csv(OUT / f"{exp}_unique_prompts_sensitivity.csv", index=False)

    # Modelo mixto (rep y cross) — Holm sobre los contrastes del modelo
    mm_all, vcs = [], {}
    for metric in ("rep", "cross"):
        mm, vc = mixed_model(df, metric, ref)
        mm["p_holm"] = multipletests(mm["p"], method="holm")[1]
        mm_all.append(mm)
        vcs.update(vc)
    pd.concat(mm_all).to_csv(OUT / f"{exp}_mixed_model.csv", index=False)
    S["mixed_model_variance_components"] = vcs

    # TOST de equivalencia (margen ±0.01) para cross y rep
    tost_rows = []
    for metric in ("cross", "rep"):
        for a, b in CONTRASTS[exp]:
            d_all = (wide[(metric, a)] - wide[(metric, b)]).values
            tost_rows.append(dict(metric=metric, contrast=f"{a} - {b}", **tost(d_all, TOST_MARGIN)))
    pd.DataFrame(tost_rows).to_csv(OUT / f"{exp}_tost.csv", index=False)

    # Desglose por taste (gain por variante y contraste principal)
    if "taste" in df:
        taste = df.groupby(["variant", "taste"]).agg(
            n=("gain", "size"), raw=("raw", "mean"), rep=("rep", "mean"), cross=("cross", "mean"),
            gain=("gain", "mean"), pct_improved=("gain", lambda x: (x > 0).mean() * 100),
        ).reset_index()
        taste["p_gain"] = [
            stats.ttest_1samp(df[(df.variant == r.variant) & (df.taste == r.taste)]["gain"], 0).pvalue
            for r in taste.itertuples()
        ]
        taste.to_csv(OUT / f"{exp}_taste_breakdown.csv", index=False)
        tc_rows = []
        tw = df.pivot_table(index=["run", "id_prompt", "taste"], columns="variant",
                            values=["rep", "cross"]).reset_index()
        for t_, g in tw.groupby(("taste", "")):
            for metric in ("rep", "cross"):
                for a, b in CONTRASTS[exp]:
                    ps = paired_stats((g[(metric, a)] - g[(metric, b)]).values)
                    tc_rows.append(dict(taste=t_, metric=metric, contrast=f"{a} - {b}", **ps))
        pd.DataFrame(tc_rows).to_csv(OUT / f"{exp}_taste_contrasts.csv", index=False)

    # Identidad textual de reprompts entre variantes del mismo run (caché LLM / determinismo)
    ident = []
    tw = df.pivot_table(index=["run", "seed", "id_prompt"], columns="variant",
                        values="reprompt_text", aggfunc="first").reset_index()
    for a, b in combinations(variants, 2):
        for seed, g in tw.groupby("seed"):
            ident.append(dict(pair=f"{a}-{b}", seed=seed,
                              pct_identical=float((g[a] == g[b]).mean() * 100)))
    ident_df = pd.DataFrame(ident)
    ident_df.to_csv(OUT / f"{exp}_reprompt_text_identity.csv", index=False)

    # Ruido A/A (sólo B3)
    if exp == "B3":
        aa = []
        for seed, g in wide.groupby(("seed", "")):
            for metric in ("rep", "cross"):
                dr = (g[(metric, "B3b")] - g[(metric, "B3g")]).values
                aa.append(dict(seed=seed, metric=metric, mean_diff=dr.mean(),
                               abs_mean_diff=abs(dr.mean()), sd_diff=dr.std(ddof=1),
                               mean_abs_item_diff=np.abs(dr).mean(),
                               icc_like_r=np.corrcoef(g[(metric, "B3b")], g[(metric, "B3g")])[0, 1]))
        pd.DataFrame(aa).to_csv(OUT / "B3_aa_noise.csv", index=False)

    # Correlación entre métricas por fila (rep vs cross; texto vs audio)
    S["spearman_rep_cross"] = float(stats.spearmanr(df["rep"], df["cross"]).correlation)
    S["spearman_raw_cross"] = float(stats.spearmanr(df["raw"], df["cross"]).correlation)

    # NLP de corpus por run
    nc = load_nlp_corpus(exp)
    nc.to_csv(OUT / f"{exp}_nlp_corpus_by_run.csv", index=False)
    nc.groupby("variant")[NLP_CORPUS_METRICS].agg(["mean", "std"]).to_csv(
        OUT / f"{exp}_nlp_corpus_pooled.csv")
    if exp == "B3":
        # Friedman por bloque run sobre métricas de corpus (k variantes × 4 runs)
        fr = {}
        for m_ in NLP_CORPUS_METRICS:
            p = nc.pivot(index="seed", columns="variant", values=m_)
            try:
                fr[m_] = stats.friedmanchisquare(*[p[c] for c in p.columns]).pvalue
            except ValueError:
                fr[m_] = np.nan
        S["nlp_corpus_friedman_p"] = fr

    # Friedman omnibus pooled por métrica CLAP (bloque = run×prompt)
    if len(variants) > 2:
        for metric in ("rep", "cross"):
            mat = wide[metric][variants].dropna().values
            chi, p = stats.friedmanchisquare(*mat.T)
            n, k = mat.shape
            S[f"friedman_{metric}"] = dict(chi2=chi, p=p, kendall_w=chi / (n * (k - 1)), n=n)


def main() -> None:
    summary: dict = {}
    for exp in ("B2", "B3"):
        analyse(exp, summary)
    # Consistencia cruzada: B2a vs B3b (misma configuración, misma muestra por seed)
    b2 = pd.read_csv(OUT / "B2_pooled_long.csv")
    b3 = pd.read_csv(OUT / "B3_pooled_long.csv")
    m = b2[b2.variant == "B2a"].merge(b3[b3.variant == "B3b"], on=["seed", "id_prompt"],
                                     suffixes=("_b2a", "_b3b"))
    rows = []
    for seed, g in m.groupby("seed"):
        rows.append(dict(
            seed=seed, n=len(g),
            pct_identical_text=float((g.reprompt_text_b2a == g.reprompt_text_b3b).mean() * 100),
            rep_b2a=g.rep_b2a.mean(), rep_b3b=g.rep_b3b.mean(),
            cross_b2a=g.cross_b2a.mean(), cross_b3b=g.cross_b3b.mean(),
            r_rep=np.corrcoef(g.rep_b2a, g.rep_b3b)[0, 1],
            r_cross=np.corrcoef(g.cross_b2a, g.cross_b3b)[0, 1],
        ))
    d_rep = (m.rep_b2a - m.rep_b3b).values
    d_cross = (m.cross_b2a - m.cross_b3b).values
    pd.DataFrame(rows).to_csv(OUT / "B2a_vs_B3b_crosscheck.csv", index=False)
    summary["B2a_vs_B3b"] = dict(rep=paired_stats(d_rep), cross=paired_stats(d_cross))
    # ---------------------------------------------------------------- piso de ruido A/A
    # Dos réplicas con texto idéntico (sólo cambia la generación de audio):
    #   B3g − B3b (A/A explícito) y B2a − B3b (mismo reprompt cacheado, distinto batch Kaggle).
    # τ²_batch = mean(d_r² − se_r²) bajo H0 (E[d_r]=0); se_adj = sqrt(se² + τ²/R).
    b3_wide = b3.pivot_table(index=["seed", "id_prompt"], columns="variant", values=["rep", "cross"])
    noise_rows, tau2 = [], {}
    for metric in ("rep", "cross"):
        vals = []
        for seed in sorted(b3.seed.unique()):
            g = b3_wide.loc[seed]
            d1 = (g[(metric, "B3g")] - g[(metric, "B3b")]).values
            gm = m[m.seed == seed]
            d2 = (gm[f"{metric}_b2a"] - gm[f"{metric}_b3b"]).values
            for name, d in (("B3g-B3b", d1), ("B2a-B3b", d2)):
                se2 = d.var(ddof=1) / len(d)
                vals.append(d.mean() ** 2 - se2)
                noise_rows.append(dict(metric=metric, pair=name, seed=seed, delta=d.mean(),
                                       se=np.sqrt(se2)))
        tau2[metric] = max(0.0, float(np.mean(vals)))
    nr = pd.DataFrame(noise_rows)
    nr.to_csv(OUT / "aa_noise_floor_by_run.csv", index=False)
    summary["aa_noise_floor"] = {
        mt: dict(tau2_batch=tau2[mt], sd_batch_contrast=np.sqrt(tau2[mt]),
                 max_abs_run_delta=float(nr[nr.metric == mt].delta.abs().max()),
                 mean_abs_run_delta=float(nr[nr.metric == mt].delta.abs().mean()))
        for mt in ("rep", "cross")
    }
    adj_rows = []
    for exp in ("B2", "B3"):
        con = pd.read_csv(OUT / f"{exp}_contrasts_pooled.csv")
        con = con[con.metric.isin(["rep", "cross"])]
        for r in con.itertuples():
            se_adj = np.sqrt(r.se**2 + tau2[r.metric] / 4)
            z = r.delta / se_adj
            adj_rows.append(dict(exp=exp, metric=r.metric, contrast=r.contrast, delta=r.delta,
                                 se=r.se, se_adj=se_adj, ci_lo_adj=r.delta - 1.96 * se_adj,
                                 ci_hi_adj=r.delta + 1.96 * se_adj, z_adj=z,
                                 p_adj=2 * stats.norm.sf(abs(z))))
    adj = pd.DataFrame(adj_rows)
    for (exp, metric), idx in adj.groupby(["exp", "metric"]).groups.items():
        adj.loc[idx, "p_adj_holm"] = multipletests(adj.loc[idx, "p_adj"], method="holm")[1]
    adj.to_csv(OUT / "contrasts_noise_adjusted.csv", index=False)

    (OUT / "agg_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("OK ->", OUT)


if __name__ == "__main__":
    main()
