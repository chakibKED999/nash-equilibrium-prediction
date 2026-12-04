"""Génération automatique des figures, tableaux et synthèse chiffrée du rapport."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"
REPORT_DIR = ROOT_DIR / "report"
FIG_DIR = REPORT_DIR / "figures"
TAB_DIR = REPORT_DIR / "tables"


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        vals = [str(row[c]) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def _fmt_float(val: float, sci: bool = False) -> str:
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return "inf"
    if abs(val) < 1e-18:
        val = 0.0
    return f"{val:.2e}" if sci else f"{val:.4f}"


def _fmt_fixed(val: float, digits: int = 5) -> str:
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return "inf"
    if abs(val) < 0.5 * (10.0 ** -digits):
        val = 0.0
    return f"{val:.{digits}f}"


def generate_part1_artifacts(df_csv: pd.DataFrame) -> dict[str, Any]:
    """Génère les figures et tableaux de la Partie I depuis results.csv et part1_convergence.npz."""
    summary: dict[str, Any] = {}
    p1_df = df_csv[df_csv["phase"] == "phase1"].copy()
    if p1_df.empty:
        return summary

    # Tableau 1 : résumé global Partie I
    glob = p1_df[p1_df["size"] == "all"].copy()
    if not glob.empty:
        t1 = pd.DataFrame(
            {
                "Méthode": glob["method"],
                "Jeux": glob["n_games"].astype(int),
                "Succès (%)": glob["success_rate"].map(lambda v: f"{v:.1f}"),
                "ε moyenne": glob["eps_mean"].map(lambda v: _fmt_float(float(v), sci=True)),
                "ε médiane": glob["eps_median"].map(lambda v: _fmt_float(float(v), sci=True)),
                "ε p95": glob["eps_p95"].map(lambda v: _fmt_float(float(v), sci=True)),
                "Itér. méd.": glob["iters_median"].map(lambda v: f"{v:.0f}"),
                "Redém. méd.": glob["restarts_median"].map(lambda v: f"{v:.1f}"),
                "Temps méd. (ms)": glob["time_median_ms"].map(lambda v: f"{v:.2f}"),
            }
        )
        t1.to_csv(TAB_DIR / "table1_part1_summary.csv", index=False)
        (TAB_DIR / "table1_part1_summary.md").write_text(_df_to_markdown(t1), encoding="utf-8")
        summary["part1_global"] = glob.to_dict(orient="records")

    # Figure 1 : courbes de convergence (P2, P5, P6, P7)
    conv_path = RESULTS_DIR / "part1_convergence.npz"
    if conv_path.exists():
        with np.load(conv_path) as cdata:
            fig, ax = plt.subplots(figsize=(8, 5))
            for key, label in [
                ("p2_hist", "P2 (GD support connu, pas 1/L)"),
                ("p5_hist", "P5 (Softmax + GD)"),
                ("p6_hist", "P6 (Softmax + Adam)"),
                ("p7_hist", "P7 (GD projetée simplexe)"),
            ]:
                if key in cdata and cdata[key].size > 0:
                    arr = np.maximum(cdata[key], 1e-16)
                    iters = np.arange(len(arr)) * 20
                    iters[0] = 1
                    ax.plot(iters, arr, label=label, linewidth=2)
            ax.axhline(1e-6, color="black", linestyle="--", linewidth=1, label="Seuil 1e-6")
            ax.set_yscale("log")
            ax.set_xlabel("Itérations")
            ax.set_ylabel("Exploitabilité ε (échelle log)")
            ax.set_title("Partie I : convergence de ε en fonction des itérations (jeu 6x6)")
            ax.grid(True, alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(FIG_DIR / "fig1_part1_convergence.png", dpi=160)
            plt.close(fig)

    # Figure 2 : temps et taux de succès en fonction de la taille n
    per_sz = p1_df[p1_df["size"] != "all"].copy()
    if not per_sz.empty:
        per_sz["n"] = per_sz["size"].str.split("x").str[0].astype(int)
        per_sz = per_sz.sort_values("n")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        for m_id in ["P1", "P2", "P3", "P4", "P5", "P6", "P7"]:
            sub = per_sz[per_sz["method"] == m_id]
            if sub.empty:
                continue
            ax1.plot(sub["n"], sub["success_rate"], marker="o", label=m_id)
            ax2.plot(sub["n"], np.maximum(sub["time_median_ms"], 1e-3), marker="o", label=m_id)

        ax1.set_title("Taux de succès (ε < 1e-6) selon la taille n")
        ax1.set_xlabel("Taille n (jeu n x n)")
        ax1.set_ylabel("Taux de succès (%)")
        ax1.set_ylim(-5, 105)
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2.set_title("Temps médian par jeu (ms, échelle log)")
        ax2.set_xlabel("Taille n (jeu n x n)")
        ax2.set_ylabel("Temps médian (ms)")
        ax2.set_yscale("log")
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig2_part1_scaling.png", dpi=160)
        plt.close(fig)

    return summary


def generate_dataset_artifacts() -> dict[str, Any]:
    """Génère les histogrammes du dataset depuis results/dataset_stats.json."""
    stats_path = RESULTS_DIR / "dataset_stats.json"
    if not stats_path.exists():
        return {}
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    hist = stats.get("histograms", {})

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # 1. Familles
    fam_dict = hist.get("families", {})
    if fam_dict:
        names = list(fam_dict.keys())
        vals = [fam_dict[k] for k in names]
        axes[0, 0].barh(names, vals, color="#2b6cb0")
        axes[0, 0].set_title("Répartition des jeux par famille (tous splits)")
        axes[0, 0].set_xlabel("Nombre de jeux")

    # 2. Tailles des supports (P1 & P2)
    s1 = hist.get("support_sizes_p1", {})
    s2 = hist.get("support_sizes_p2", {})
    if s1:
        keys = sorted(set(int(k) for k in s1.keys()) | set(int(k) for k in s2.keys()))
        x_pos = np.arange(len(keys))
        v1 = [s1.get(str(k), s1.get(k, 0)) for k in keys]
        v2 = [s2.get(str(k), s2.get(k, 0)) for k in keys]
        axes[0, 1].bar(x_pos - 0.18, v1, width=0.36, label="Joueur 1 (|S1|)")
        axes[0, 1].bar(x_pos + 0.18, v2, width=0.36, label="Joueur 2 (|S2|)")
        axes[0, 1].set_xticks(x_pos)
        axes[0, 1].set_xticklabels([str(k) for k in keys])
        axes[0, 1].set_title("Taille des supports des labels Lemke-Howson")
        axes[0, 1].set_xlabel("Nombre de stratégies actives")
        axes[0, 1].legend()

    # 3. Nombre d'équilibres pour m, n <= 5
    eq_cnt = hist.get("eq_count_dist_le5", {})
    if eq_cnt:
        keys = sorted(int(k) for k in eq_cnt.keys())
        vals = [eq_cnt.get(str(k), eq_cnt.get(k, 0)) for k in keys]
        axes[1, 0].bar([str(k) for k in keys], vals, color="#2f855a")
        axes[1, 0].set_title("Nombre d'équilibres par jeu (m, n <= 5)")
        axes[1, 0].set_xlabel("Nombre d'équilibres distincts (plafonné à 16)")
        axes[1, 0].set_ylabel("Nombre de jeux")

    # 4. Proportion équilibres purs vs mixtes & taux par split
    pure_pct = hist.get("pure_eq_pct", 0.0)
    axes[1, 1].bar(["Purs (|S1|=|S2|=1)", "Mixtes"], [pure_pct, 100.0 - pure_pct], color=["#dd6b20", "#4a5568"])
    axes[1, 1].set_ylim(0, 105)
    axes[1, 1].set_title(f"Équilibres purs vs mixtes ({pure_pct:.2f}% purs)")
    axes[1, 1].set_ylabel("Pourcentage (%)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_dataset_histograms.png", dpi=160)
    plt.close(fig)
    return stats


def generate_part2_artifacts(df_csv: pd.DataFrame) -> dict[str, Any]:
    """Génère figures et tableaux de la Partie II (validation + test final multi-seeds)."""
    summary: dict[str, Any] = {}

    # 1. Validation : sélection et ablations (phases 4 et 5)
    val_df = df_csv[df_csv["split"].isin(["val_in", "val_ood"])].copy()
    if not val_df.empty:
        piv = val_df.pivot_table(
            index=["exp_id", "method", "seed"],
            columns="split",
            values=["eps_mean", "eps_median", "eps_p95", "pct_lt_1e2", "selection_score"],
            aggfunc="first",
        )
        rows_val: list[dict[str, Any]] = []
        for (exp_id, method, seed), r in piv.iterrows():
            rows_val.append(
                {
                    "exp_id": exp_id,
                    "method": method,
                    "seed": int(seed),
                    "S": float(r[("selection_score", "val_ood")]) if ("selection_score", "val_ood") in r else float("nan"),
                    "in_mean": float(r.get(("eps_mean", "val_in"), np.nan)),
                    "in_med": float(r.get(("eps_median", "val_in"), np.nan)),
                    "in_p95": float(r.get(("eps_p95", "val_in"), np.nan)),
                    "ood_mean": float(r.get(("eps_mean", "val_ood"), np.nan)),
                    "ood_med": float(r.get(("eps_median", "val_ood"), np.nan)),
                    "ood_p95": float(r.get(("eps_p95", "val_ood"), np.nan)),
                    "ood_pct1e2": float(r.get(("pct_lt_1e2", "val_ood"), np.nan)),
                }
            )
        vdf = pd.DataFrame(rows_val).sort_values("S")
        vdf_fmt = vdf.copy()
        for c in ["S", "in_mean", "in_med", "in_p95", "ood_mean", "ood_med", "ood_p95"]:
            vdf_fmt[c] = vdf_fmt[c].map(lambda x: _fmt_fixed(float(x), 5))
        vdf_fmt["ood_pct1e2"] = vdf_fmt["ood_pct1e2"].map(lambda x: f"{x:.2f}%")
        vdf_fmt.to_csv(TAB_DIR / "table2_part2_val_selection.csv", index=False)
        (TAB_DIR / "table2_part2_val_selection.md").write_text(_df_to_markdown(vdf_fmt), encoding="utf-8")

        # Figure 4 : comparaison sur validation par exp_id (agrégé sur seeds)
        grp = vdf.groupby("exp_id", as_index=False).mean(numeric_only=True).sort_values("S")
        fig, ax = plt.subplots(figsize=(10, 5))
        x_idx = np.arange(len(grp))
        w = 0.25
        ax.bar(x_idx - w, grp["in_mean"], width=w, label="val_in moyenne")
        ax.bar(x_idx, grp["ood_mean"], width=w, label="val_ood moyenne")
        ax.bar(x_idx + w, grp["S"], width=w, label="Score sélection S")
        ax.set_xticks(x_idx)
        ax.set_xticklabels(grp["exp_id"], rotation=25, ha="right")
        ax.set_ylabel("Exploitabilité / Score S")
        ax.set_title("Validation : comparaison des architectures et ablations")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig4_part2_validation_comparison.png", dpi=160)
        plt.close(fig)
        summary["val_table"] = grp.to_dict(orient="records")

    # 2. Test final (Phase 6) : fichiers results/eval_test_*.json
    eval_files = sorted(RESULTS_DIR.glob("eval_test_*.json"))
    if eval_files:
        records_test: list[dict[str, Any]] = []
        size_rows: list[dict[str, Any]] = []
        fam_rows: list[dict[str, Any]] = []

        for ef in eval_files:
            data = json.loads(ef.read_text(encoding="utf-8"))
            cfg = data["config"]
            exp_id = cfg["exp_id"]
            arch = cfg["arch"]
            seed = int(cfg["seed"])

            for sp in ["test_in", "test_ood"]:
                if sp not in data["splits"]:
                    continue
                sp_res = data["splits"][sp]
                ov = sp_res["overall"]
                records_test.append(
                    {
                        "exp_id": exp_id,
                        "arch": arch,
                        "seed": seed,
                        "split": sp,
                        "mean": ov["mean"],
                        "median": ov["median"],
                        "p95": ov["p95"],
                        "pct_lt_1e2": ov["pct_lt_1e-2"],
                        "pct_lt_5e2": ov["pct_lt_5e-2"],
                        "dist_mean": ov.get("nearest_eq_dist_mean", np.nan),
                    }
                )
                for sz, sobj in sp_res.get("by_size", {}).items():
                    size_rows.append(
                        {
                            "arch": arch,
                            "exp_id": exp_id,
                            "seed": seed,
                            "split": sp,
                            "size": sz,
                            "mean": sobj["mean"],
                            "median": sobj["median"],
                            "p95": sobj["p95"],
                            "pct_lt_1e2": sobj["pct_lt_1e-2"],
                        }
                    )
                for fam, fobj in sp_res.get("by_family", {}).items():
                    fam_rows.append(
                        {
                            "arch": arch,
                            "exp_id": exp_id,
                            "seed": seed,
                            "split": sp,
                            "family": fam,
                            "mean": fobj["mean"],
                            "median": fobj["median"],
                            "p95": fobj["p95"],
                            "pct_lt_1e2": fobj["pct_lt_1e-2"],
                        }
                    )

        tdf = pd.DataFrame(records_test)
        agg = (
            tdf.groupby(["arch", "split"], as_index=False)
            .agg(
                n_seeds=("seed", "count"),
                mean_avg=("mean", "mean"),
                mean_std=("mean", "std"),
                med_avg=("median", "mean"),
                med_std=("median", "std"),
                p95_avg=("p95", "mean"),
                p95_std=("p95", "std"),
                pct1e2_avg=("pct_lt_1e2", "mean"),
                pct1e2_std=("pct_lt_1e2", "std"),
                pct5e2_avg=("pct_lt_5e2", "mean"),
                pct5e2_std=("pct_lt_5e2", "std"),
                dist_avg=("dist_mean", "mean"),
                dist_std=("dist_mean", "std"),
            )
        )
        for c in ["mean_std", "med_std", "p95_std", "pct1e2_std", "pct5e2_std"]:
            agg[c] = agg[c].fillna(0.0)
        t3 = pd.DataFrame(
            {
                "Modèle": agg["arch"],
                "Split": agg["split"],
                "Seeds": agg["n_seeds"],
                "ε moyenne (± std)": [
                    f"{_fmt_fixed(m, 5)} ± {_fmt_fixed(s, 5)}" for m, s in zip(agg["mean_avg"], agg["mean_std"])
                ],
                "ε médiane (± std)": [
                    f"{_fmt_fixed(m, 5)} ± {_fmt_fixed(s, 5)}" for m, s in zip(agg["med_avg"], agg["med_std"])
                ],
                "ε p95 (± std)": [
                    f"{_fmt_fixed(m, 5)} ± {_fmt_fixed(s, 5)}" for m, s in zip(agg["p95_avg"], agg["p95_std"])
                ],
                "< 1e-2 (%)": [
                    f"{m:.2f} ± {s:.2f}" for m, s in zip(agg["pct1e2_avg"], agg["pct1e2_std"])
                ],
                "< 5e-2 (%)": [
                    f"{m:.2f} ± {s:.2f}" for m, s in zip(agg["pct5e2_avg"], agg["pct5e2_std"])
                ],
                "Dist. éq. (m,n<=5)": [
                    "—" if np.isnan(m) else f"{_fmt_fixed(m, 4)} ± {_fmt_fixed(0.0 if np.isnan(s) else s, 4)}"
                    for m, s in zip(agg["dist_avg"], agg["dist_std"])
                ],
            }
        )
        t3.to_csv(TAB_DIR / "table3_part2_test_final.csv", index=False)
        (TAB_DIR / "table3_part2_test_final.md").write_text(_df_to_markdown(t3), encoding="utf-8")
        summary["test_final"] = agg.to_dict(orient="records")

        # Tableau 4 & Figure 5 : généralisation par taille sur test_ood
        sdf = pd.DataFrame(size_rows)
        ood_sdf = sdf[sdf["split"] == "test_ood"]
        if not ood_sdf.empty:
            ood_grp = (
                ood_sdf.groupby(["arch", "size"], as_index=False)
                .agg(mean=("mean", "mean"), median=("median", "mean"), p95=("p95", "mean"), pct1e2=("pct_lt_1e2", "mean"))
            )
            ood_fmt = ood_grp.copy()
            for c in ["mean", "median", "p95"]:
                ood_fmt[c] = ood_fmt[c].map(lambda x: _fmt_fixed(float(x), 5))
            ood_fmt["pct1e2"] = ood_fmt["pct1e2"].map(lambda x: f"{x:.2f}%")
            ood_fmt.to_csv(TAB_DIR / "table4_part2_test_by_size.csv", index=False)
            (TAB_DIR / "table4_part2_test_by_size.md").write_text(_df_to_markdown(ood_fmt), encoding="utf-8")

            fig, ax = plt.subplots(figsize=(11, 5))
            sizes_order = ["11x11", "12x12", "15x15", "20x20", "8x12", "12x8", "5x15", "15x5"]
            sizes_present = [s for s in sizes_order if s in set(ood_grp["size"])]
            archs = sorted(ood_grp["arch"].unique())
            x_pos = np.arange(len(sizes_present))
            bw = 0.8 / max(1, len(archs))
            for i, a in enumerate(archs):
                sub = ood_grp[ood_grp["arch"] == a].set_index("size")
                vals = [sub.loc[s, "mean"] if s in sub.index else np.nan for s in sizes_present]
                ax.bar(x_pos + (i - (len(archs) - 1) / 2) * bw, vals, width=bw, label=a)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(sizes_present)
            ax.set_ylabel("Exploitabilité moyenne ε")
            ax.set_title("Test OOD : généralisation par taille jamais vue à l'entraînement")
            ax.grid(True, axis="y", alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(FIG_DIR / "fig5_part2_test_generalization.png", dpi=160)
            plt.close(fig)

        # Tableau 5 & Figure 6 : détail par famille
        fdf = pd.DataFrame(fam_rows)
        if not fdf.empty:
            fam_grp = (
                fdf.groupby(["arch", "split", "family"], as_index=False)
                .agg(mean=("mean", "mean"), median=("median", "mean"), p95=("p95", "mean"), pct1e2=("pct_lt_1e2", "mean"))
            )
            fam_fmt = fam_grp.copy()
            for c in ["mean", "median", "p95"]:
                fam_fmt[c] = fam_fmt[c].map(lambda x: _fmt_fixed(float(x), 5))
            fam_fmt["pct1e2"] = fam_fmt["pct1e2"].map(lambda x: f"{x:.2f}%")
            fam_fmt.to_csv(TAB_DIR / "table5_part2_test_by_family.csv", index=False)
            (TAB_DIR / "table5_part2_test_by_family.md").write_text(_df_to_markdown(fam_fmt), encoding="utf-8")

            ood_fam = fam_grp[fam_grp["split"] == "test_ood"]
            if not ood_fam.empty:
                fig, ax = plt.subplots(figsize=(11, 5))
                fams = sorted(ood_fam["family"].unique())
                archs = sorted(ood_fam["arch"].unique())
                x_pos = np.arange(len(fams))
                bw = 0.8 / max(1, len(archs))
                for i, a in enumerate(archs):
                    sub = ood_fam[ood_fam["arch"] == a].set_index("family")
                    vals = [sub.loc[f, "mean"] if f in sub.index else np.nan for f in fams]
                    ax.bar(x_pos + (i - (len(archs) - 1) / 2) * bw, vals, width=bw, label=a)
                ax.set_xticks(x_pos)
                ax.set_xticklabels(fams, rotation=20, ha="right")
                ax.set_ylabel("Exploitabilité moyenne ε (test_ood)")
                ax.set_title("Test OOD : exploitabilité moyenne par famille de jeux")
                ax.grid(True, axis="y", alpha=0.3)
                ax.legend()
                fig.tight_layout()
                fig.savefig(FIG_DIR / "fig6_part2_family_breakdown.png", dpi=160)
                plt.close(fig)

    return summary


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = RESULTS_DIR / "results.csv"
    df_csv = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()

    summary = {
        "part1": generate_part1_artifacts(df_csv),
        "dataset": generate_dataset_artifacts(),
        "part2": generate_part2_artifacts(df_csv),
    }
    (REPORT_DIR / "report_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Figures, tableaux et report_summary.json générés avec succès.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
