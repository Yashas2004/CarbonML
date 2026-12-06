"""Turn runs.jsonl into plots and a markdown summary that answers the research question."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Fixed categorical order: colour follows the strategy, never its rank.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
ORDER = ["static", "budget_lr", "progressive", "green_stop", "carbon_opt"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _style():
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 160, "font.size": 10,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "axes.titlesize": 12,
        "axes.titleweight": "bold", "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
    })


def load_runs(exp_dir: str | Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in Path(exp_dir, "runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame(rows)


def _strategy_order(df):
    labels = list(dict.fromkeys(df["strategy"]))
    known = [s for s in ORDER if s in labels]
    return known + [s for s in labels if s not in known]


def _colors(labels):
    return {s: (PALETTE[i % len(PALETTE)], MARKERS[i % len(MARKERS)]) for i, s in enumerate(labels)}


BOOTSTRAP_B = 10000


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ("idle_w", "active_j"):  # runs from before the idle baseline existed
        if col not in df.columns:
            df[col] = np.nan
    df[["idle_w", "active_j"]] = df[["idle_w", "active_j"]].astype(float)
    g = df.groupby(["strategy", "budget_j"])
    out = g.agg(
        test_acc=("test_acc", "mean"),
        test_acc_std=("test_acc", "std"),
        energy_kj=("energy_j", lambda x: x.mean() / 1000),
        gpu_kj=("gpu_j", lambda x: x.mean() / 1000),
        cpu_kj=("cpu_j", lambda x: x.mean() / 1000),
        budget_used=("budget_used_frac", "mean"),
        time_s=("time_s", "mean"),
        gpu_util=("gpu_util_mean", "mean"),
        gpu_mem_mb=("gpu_mem_peak_mb", "mean"),
        rss_mb=("rss_peak_mb", "mean"),
        co2_g=("co2_g", "mean"),
        idle_w=("idle_w", lambda x: x.mean(skipna=False)),
        active_kj=("active_j", lambda x: x.mean(skipna=False) / 1000),
        n=("seed", "count"),
    ).reset_index()
    out["budget_kj"] = out["budget_j"] / 1000
    return out


def energy_savings(df: pd.DataFrame, reference: str = "static", tolerance: float = 0.005) -> pd.DataFrame:
    """For each strategy: least energy (kJ actually used) whose mean accuracy is within
    ``tolerance`` of the reference strategy's best mean accuracy. This is the
    headline answer to: can adaptive training match quality with less energy?"""
    s = summarize(df)
    if reference not in set(s["strategy"]):
        return pd.DataFrame()
    target = s[s.strategy == reference].test_acc.max() - tolerance
    ref_e = s[(s.strategy == reference) & (s.test_acc >= target)].energy_kj.min()
    rows = []
    for strat, grp in s.groupby("strategy"):
        ok = grp[grp.test_acc >= target]
        e = ok.energy_kj.min() if len(ok) else float("nan")
        rows.append({
            "strategy": strat,
            "target_acc": target,
            "energy_to_target_kj": e,
            "saving_vs_reference": (1 - e / ref_e) if len(ok) and ref_e > 0 else float("nan"),
            "best_acc": grp.test_acc.max(),
        })
    return pd.DataFrame(rows)


def _boot_means(x: np.ndarray, rng: np.random.Generator, b: int) -> np.ndarray:
    """Bootstrap distribution of the mean of ``x`` (resampling seeds with replacement)."""
    x = np.asarray(x, dtype=float)
    return x[rng.integers(0, len(x), size=(b, len(x)))].mean(axis=1)


def bootstrap_accuracy_ci(df: pd.DataFrame, level: float = 0.95, b: int = BOOTSTRAP_B, seed: int = 0) -> pd.DataFrame:
    """Percentile bootstrap CI of each (strategy, budget) mean test accuracy, resampling seeds.

    With n seeds the resampled mean can only take a few values; with 2 seeds the 95 %
    interval is simply the range of the two seeds."""
    rng = np.random.default_rng(seed)
    lo_q, hi_q = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    rows = []
    for (strat, budget), grp in df.groupby(["strategy", "budget_j"]):
        m = _boot_means(grp.test_acc.to_numpy(), rng, b)
        rows.append({"strategy": strat, "budget_j": budget, "acc_ci_lo": np.percentile(m, lo_q),
                     "acc_ci_hi": np.percentile(m, hi_q), "n": len(grp)})
    return pd.DataFrame(rows)


def bootstrap_savings_ci(df: pd.DataFrame, reference: str = "static", tolerance: float = 0.005,
                         level: float = 0.95, b: int = BOOTSTRAP_B, seed: int = 0) -> pd.DataFrame:
    """Bootstrap the energy-to-match saving of :func:`energy_savings`.

    Each replicate resamples the seeds of every (strategy, budget) group, recomputes the
    target (reference's best mean accuracy - tolerance), the reference's energy to target and
    each strategy's energy to target. Returns the percentile CI over replicates where both
    reached the target, and the fraction of replicates where the strategy reached it."""
    if reference not in set(df.strategy):
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby(["strategy", "budget_j"])}
    acc = {k: _boot_means(g.test_acc.to_numpy(), rng, b) for k, g in groups.items()}
    en = {k: _boot_means(g.energy_j.to_numpy(), rng, b) for k, g in groups.items()}
    strategies = sorted({k[0] for k in groups})

    def energy_to(strat, target):  # (b,) least energy whose mean acc >= target, NaN if none
        keys = [k for k in groups if k[0] == strat]
        a = np.stack([acc[k] for k in keys])
        e = np.stack([en[k] for k in keys])
        return np.where(a >= target, e, np.inf).min(axis=0)

    ref_keys = [k for k in groups if k[0] == reference]
    target = np.stack([acc[k] for k in ref_keys]).max(axis=0) - tolerance
    ref_e = energy_to(reference, target)  # always finite: the reference reaches its own target
    lo_q, hi_q = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    rows = []
    for strat in strategies:
        e = energy_to(strat, target)
        ok = np.isfinite(e)
        sav = 1 - e[ok] / ref_e[ok]
        rows.append({
            "strategy": strat,
            "reached_frac": ok.mean(),
            "saving_ci_lo": np.percentile(sav, lo_q) if ok.any() else np.nan,
            "saving_ci_hi": np.percentile(sav, hi_q) if ok.any() else np.nan,
        })
    return pd.DataFrame(rows)


def plot_all(exp_dir: str | Path) -> list[Path]:
    """Writes figures/*.png. Energy axes use J or kJ depending on scale."""
    _style()
    exp_dir = Path(exp_dir)
    figdir = exp_dir / "figures"
    figdir.mkdir(exist_ok=True)
    df = load_runs(exp_dir)
    labels = _strategy_order(df)
    cm = _colors(labels)
    s = summarize(df)
    paths = []
    big = df.budget_j.max() >= 5000
    unit, k = ("kJ", 1000.0) if big else ("J", 1.0)
    s["budget_u"] = s.budget_j / k

    # 1. accuracy vs energy budget -------------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for lab in labels:
        d = s[s.strategy == lab].sort_values("budget_u")
        c, m = cm[lab]
        ax.plot(d.budget_u, 100 * d.test_acc, color=c, marker=m, lw=2, ms=7, label=lab,
                markeredgecolor="white", markeredgewidth=1.5)
        if d.test_acc_std.notna().any():
            ax.fill_between(d.budget_u, 100 * (d.test_acc - d.test_acc_std.fillna(0)),
                            100 * (d.test_acc + d.test_acc_std.fillna(0)), color=c, alpha=0.12, lw=0)
        if len(labels) <= 4:  # direct labels only when they cannot collide into a pile
            ax.annotate(lab, (d.budget_u.iloc[-1], 100 * d.test_acc.iloc[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8, color=TEXT)
    ax.set_xscale("log")
    ax.set_xlabel(f"Energy budget ({unit}, log scale)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Accuracy under a fixed energy budget")
    ax.legend(loc="lower right", fontsize=8)
    paths.append(_save(fig, figdir / "accuracy_vs_budget.png"))

    # 2. accuracy vs energy actually used (all runs) ---------------------------
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for lab in labels:
        d = df[df.strategy == lab]
        c, m = cm[lab]
        ax.scatter(d.energy_j / k, 100 * d.test_acc, color=c, marker=m, s=46, label=lab,
                   edgecolor="white", linewidth=1.2, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel(f"Energy actually used ({unit}, log scale)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Accuracy vs energy (each point is one run)")
    ax.legend(fontsize=8)
    paths.append(_save(fig, figdir / "accuracy_vs_energy.png"))

    # 3. learning curves at largest budget, seed 0 -----------------------------
    bmax = df.budget_j.max()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for lab in labels:
        d = df[(df.strategy == lab) & (df.budget_j == bmax)].sort_values("seed")
        if d.empty or not d.iloc[0]["curve"]:
            continue
        cur = pd.DataFrame(d.iloc[0]["curve"])
        c, m = cm[lab]
        probe = cur.phase.str.startswith("probe")
        if probe.any():  # carbon_opt exploration: many candidates, shown as faint points
            ax.scatter(cur.energy_j[probe] / k, 100 * cur.val_acc[probe], color=c, s=14, alpha=0.45, lw=0)
        main = cur[~probe]
        ax.plot(main.energy_j / k, 100 * main.val_acc, color=c, lw=2, label=lab)
    ax.axvline(bmax / k, color=TEXT2, lw=1, ls="--")
    ax.text(bmax / k, ax.get_ylim()[0], " budget", color=TEXT2, fontsize=8, va="bottom")
    ax.set_xlabel(f"Energy spent ({unit})")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title(f"Learning curves vs energy (budget {_j(bmax)})")
    ax.legend(fontsize=8, loc="lower right")
    ax.text(0.01, 0.99, "faint dots: carbon_opt probes of candidate configs", transform=ax.transAxes,
            fontsize=7, color=TEXT2, va="top")
    paths.append(_save(fig, figdir / "learning_curves.png"))

    # 4. budget utilisation -----------------------------------------------------
    budgets = sorted(s.budget_u.unique())
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    w = 0.8 / max(len(labels), 1)
    for i, lab in enumerate(labels):
        d = s[s.strategy == lab].set_index("budget_u").reindex(budgets)
        xs = [j + (i - (len(labels) - 1) / 2) * w for j in range(len(budgets))]
        ax.bar(xs, 100 * d.budget_used, width=w * 0.9, color=cm[lab][0], label=lab)
    ax.set_xticks(range(len(budgets)), [f"{b:.3g}" for b in budgets])
    ax.set_xlabel(f"Energy budget ({unit})")
    ax.set_ylabel("Budget used (%)")
    ax.set_title("How much of the budget each strategy spends")
    # legend outside the axes, on the right: inside it covers the 100 % bars
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    ax.grid(axis="x", visible=False)
    paths.append(_save(fig, figdir / "budget_used.png"))

    # 5. carbon_opt hardware/config profile -------------------------------------
    prof = [p for notes in df.get("notes", []) if isinstance(notes, dict) for p in notes.get("profile", [])]
    if prof:
        p = pd.DataFrame(prof).groupby("config").mean(numeric_only=True).sort_values("j_per_sample")
        fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(p) + 1.2))
        ax.barh(p.index, 1000 * p.j_per_sample, color=PALETTE[0], height=0.6)
        for y, v in enumerate(1000 * p.j_per_sample):
            ax.text(v, y, f" {v:.2f}", va="center", fontsize=8, color=TEXT)
        ax.invert_yaxis()
        srcs = [x for x in df.energy_sources if isinstance(x, dict)]
        gpu_meas = srcs and all(str(x.get("gpu", "")).startswith("nvml") for x in srcs)
        cpu_est = any(x.get("cpu") == "estimated_tdp" for x in srcs)
        cpu_off = srcs and all(x.get("cpu") == "none" for x in srcs)
        if gpu_meas and cpu_off:
            how = "GPU, measured"
        elif gpu_meas and cpu_est:
            how = "GPU measured + CPU estimated"
        elif cpu_est:
            how = "estimated"
        else:
            how = "measured"
        # two lines: the one-line label is wider than the figure and gets cropped
        ax.set_xlabel(f"Energy per training sample (mJ)\n{how}")
        ax.set_title("Candidate configs profiled by carbon_opt")
        ax.grid(axis="y", visible=False)
        paths.append(_save(fig, figdir / "config_energy_profile.png"))
    return paths


def _j(j: float) -> str:
    if pd.isna(j):
        return "not reached"
    return f"{j / 1000:.2f} kJ" if j >= 1000 else f"{j:.0f} J"


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def write_summary(exp_dir: str | Path, reference: str = "static") -> Path:
    exp_dir = Path(exp_dir)
    df = load_runs(exp_dir)
    meta = json.loads((exp_dir / "meta.json").read_text(encoding="utf-8")) if (exp_dir / "meta.json").exists() else {}
    s = summarize(df)
    est = any(bool(src.get("estimated")) for src in df.energy_sources if isinstance(src, dict))
    lines = [f"# Results: {exp_dir.name}", ""]
    hw = meta.get("hardware", {})
    if hw:
        lines += [f"Hardware: `{hw.get('gpu') or hw.get('cpu')}` on `{hw.get('device')}`, torch {hw.get('torch')}", ""]
    if not est:
        srcs0 = [x for x in df.energy_sources if isinstance(x, dict)]
        g = sorted({x.get("gpu", "none") for x in srcs0})
        c = sorted({x.get("cpu", "none") for x in srcs0})
        scope = "GPU only; CPU, RAM and the rest of the machine are not counted" if c == ["none"] else f"CPU `{', '.join(c)}`"
        lines += [f"> **Energy sources:** GPU `{', '.join(g)}`, all measured ({scope}).", ""]
    if est:
        srcs = [src for src in df.energy_sources if isinstance(src, dict)]
        gpu_src = sorted({src.get("gpu", "none") for src in srcs})
        cpu_src = sorted({src.get("cpu", "none") for src in srcs})
        measured_gpu = all(g.startswith("nvml") for g in gpu_src)
        share = df.cpu_j.sum() / max(df.energy_j.sum(), 1e-9)
        lines += [
            f"> **Energy sources:** GPU `{', '.join(gpu_src)}`, CPU `{', '.join(cpu_src)}`. "
            + ("GPU energy is **measured** (NVML). " if measured_gpu else "")
            + f"CPU energy ({100 * share:.0f}% of the total) is **estimated** from CPU utilisation x an "
            "assumed TDP because no CPU counter (RAPL) was readable. Compare strategies with each other "
            "on this machine, not with numbers from other machines; for fully measured budgets set "
            "`energy: {include_cpu: false}`.",
            "",
        ]
    # GPU cross-check: NVML energy counter vs integrated power sensor
    if {"gpu_j_counter", "gpu_j_power"} <= set(df.columns):
        both = df.dropna(subset=["gpu_j_counter", "gpu_j_power"])
        both = both[both.gpu_j_power > 0]
        if len(both):
            ratio = both.gpu_j_counter / both.gpu_j_power
            bad = both[(ratio < 0.8) | (ratio > 1.25)]
            lines += [f"GPU cross-check (energy counter / power sensor): median {ratio.median():.2f}, "
                      f"range {ratio.min():.2f}-{ratio.max():.2f} over {len(both)} runs.", ""]
            if len(bad):
                # which reading did the bad runs budget on?
                used = {(x or {}).get("gpu") for x in bad.energy_sources if isinstance(x, dict)}
                runs_txt = ", ".join(f"{r.strategy}@{_j(r.budget_j)} s{r.seed} ({c:.2f}x)"
                                     for (_, r), c in zip(bad.iterrows(), ratio[bad.index]))
                if len(bad) > 8:
                    runs_txt = f"all {len(bad)} flagged runs" if len(bad) == len(both) else f"{len(bad)} runs"
                if used == {"nvml_power_integration"}:
                    lines += [f"> **Note:** the NVML energy counter disagrees with the power sensor by more than 25% "
                              f"({runs_txt}). These runs budgeted on the **power sensor** "
                              "(`gpu_method: power`), so their energy numbers are not affected; the counter on "
                              "this GPU is unreliable.", ""]
                else:
                    lines += [f"> **Warning:** the NVML energy counter disagrees with the power sensor by more than "
                              f"25% ({runs_txt}). These runs budgeted on the **counter**, so their energy numbers "
                              "are unreliable. Rerun with `energy: {gpu_method: power}`.", ""]
    lines += ["## Accuracy and resources per budget", "",
              "| strategy | budget | test acc | ± std | 95% CI | energy used | active energy (idle W) | GPU / CPU "
              "| budget used | time s | GPU util % | GPU mem MB | RSS MB | gCO2e |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    ci = bootstrap_accuracy_ci(df).set_index(["strategy", "budget_j"])
    cpu_srcs = {src.get("cpu") for src in df.energy_sources if isinstance(src, dict)}
    cpu_tag = " (est.)" if "estimated_tdp" in cpu_srcs else ""
    gpu_only = cpu_srcs == {"none"}
    fmt = lambda v, f: "-" if pd.isna(v) else format(v, f)
    for _, r in s.sort_values(["budget_kj", "strategy"]).iterrows():
        c = ci.loc[(r.strategy, r.budget_j)]
        ci_txt = f"{100 * c.acc_ci_lo:.2f}-{100 * c.acc_ci_hi:.2f}" if c.n > 1 else "-"
        active = "not recorded" if pd.isna(r.idle_w) else f"{_j(1000 * r.active_kj)} ({r.idle_w:.1f} W)"
        lines.append(
            f"| {r.strategy} | {_j(r.budget_j)} | {100 * r.test_acc:.2f}% | {fmt(100 * r.test_acc_std, '.2f')} "
            f"| {ci_txt} | {_j(1000 * r.energy_kj)} | {active} | "
            + ("GPU only" if gpu_only else f"{_j(1000 * r.gpu_kj)} / {_j(1000 * r.cpu_kj)}{cpu_tag}") + " "
            f"| {100 * r.budget_used:.0f}% | {r.time_s:.0f} | {fmt(r.gpu_util, '.0f')} "
            f"| {fmt(r.gpu_mem_mb, '.0f')} | {r.rss_mb:.0f} | {r.co2_g:.3g} |"
        )
    n_seeds = int(s.n.min()) if len(s) else 0
    if n_seeds == 2:
        ci_note = ("With only 2 seeds per cell these intervals are not reliable: each is just the range of the two "
                   "seeds, which understates the real uncertainty (a t-interval with 1 degree of freedom would be "
                   "about 13x wider). Read them as seed spread, not as significance.")
    else:
        ci_note = f"With {n_seeds} seeds per cell these intervals are rough; more seeds narrow them."
    lines += ["", f"95% CI: percentile bootstrap over seeds ({BOOTSTRAP_B:,} resamples). {ci_note}"]
    if s.idle_w.notna().any():
        lines += ["", "Active energy = gross energy - idle power x run time. Idle power is measured before each "
                  "run with the model loaded and is not counted in the budget; budgets are on gross energy."]
    else:
        lines += ["", "Active energy: idle baseline not recorded for these runs "
                  "(enable with `energy: {idle_baseline: true}`). Budgets are on gross energy."]
    sav = energy_savings(df, reference)
    if not sav.empty:
        sci = bootstrap_savings_ci(df, reference).set_index("strategy")
        lines += ["", f"## Energy to match `{reference}` (within 0.5 pp of its best accuracy)", "",
                  "| strategy | target acc | energy to target | saving vs reference | 95% CI (bootstrap) |",
                  "|---|---|---|---|---|"]
        for _, r in sav.iterrows():
            b = sci.loc[r.strategy]
            if b.reached_frac == 0:
                ci_txt = "-"
            else:
                ci_txt = f"{100 * b.saving_ci_lo:.0f}% to {100 * b.saving_ci_hi:.0f}%"
                if b.reached_frac < 1:
                    ci_txt += f" (target reached in {100 * b.reached_frac:.0f}% of resamples)"
            lines.append(f"| {r.strategy} | {100 * r.target_acc:.2f}% | {_j(1000 * r.energy_to_target_kj)} "
                         f"| {fmt(100 * r.saving_vs_reference, '.0f')}{'%' if not pd.isna(r.saving_vs_reference) else ''} "
                         f"| {ci_txt} |")
        lines += ["", "The CI resamples seeds within every (strategy, budget) cell, so the target and the "
                  "reference's energy move too. Only the measured budgets are candidates, so the energy to "
                  "target is coarse: a zero-width interval means the same budget reached the target in every "
                  "resample, not that the saving is known exactly. The same 2-seed caveat applies."]
    picks = [(r.strategy, r.budget_j, r.seed, r.notes["winner"]) for r in df.itertuples()
             if isinstance(getattr(r, "notes", None), dict) and r.notes.get("winner")]
    if picks:
        lines += ["", "## Configs chosen by the search strategies", ""]
        for strat in sorted({p[0] for p in picks}):
            if lines[-1]:
                lines.append("")
            lines += [f"- {strat} - {b / 1000:.3g} kJ s{seed}: `{w}`" if b >= 1000 else f"- {strat} - {b:.0f} J s{seed}: `{w}`"
                      for _, b, seed, w in sorted(p for p in picks if p[0] == strat)]
    lines += ["", "## Figures", ""] + [f"![{p.stem}](figures/{p.name})" for p in sorted((exp_dir / "figures").glob("*.png"))]
    out = exp_dir / "summary.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
