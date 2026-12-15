"""Build the LaTeX tables used in report/paper.tex straight from the csv files in results/.
Run after xg_model.py:   python make_tables.py"""
import json
from pathlib import Path

import pandas as pd

import xg_model as xg

R = xg.RESULTS
OUT = xg.ROOT / "report" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
POOLED = "Held-out men's tournaments (pooled)"
DEV = "Development (5-fold grouped CV)"

ci = pd.read_csv(R / "bootstrap_intervals.csv")
dd = pd.read_csv(R / "bootstrap_differences.csv")
met = pd.read_csv(R / "metrics_all.csv")


def esc(s):
    s = str(s).replace("\\", "/").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
    return s.replace("^", "\\textasciicircum{}").replace("|", "\\textbar{}").replace("~", "\\textasciitilde{}").replace("#", "\\#")


def f(x, d=4):
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$")


def civ(st, model, metric, d=4):
    r = ci[(ci.set == st) & (ci.model == model) & (ci.metric == metric)].iloc[0]
    return f"{f(r.estimate, d)} [{f(r.ci_low, d)}, {f(r.ci_high, d)}]"


def dif(st, a, b, metric="log_loss", d=4, bold=True):
    r = dd[(dd.set == st) & (dd.a == a) & (dd.b == b) & (dd.metric == metric)].iloc[0]
    txt = f"{f(r.estimate, d)} [{f(r.ci_low, d)}, {f(r.ci_high, d)}]"
    if bold and (r.ci_high < 0 or r.ci_low > 0):
        txt = "\\textbf{" + txt + "}"
    return txt


def write(name, body):
    (OUT / f"{name}.tex").write_text(body)


# ---------- splits
s = pd.read_csv(R / "split_summary.csv")
order = {"dev": 0, "test": 1, "wc2018": 2, "isl": 3, "women": 4}
role = {"dev": "development", "test": "test", "wc2018": "separate", "isl": "extra OOD", "women": "transfer"}
s = s.sort_values(["split", "competition_label"], key=lambda c: c.map(order) if c.name == "split" else c)
lines = []
for sp, g in s.groupby("split", sort=False):
    for _, r in g.iterrows():
        lines.append(f"{role[sp]} & {esc(xg.SHORT.get(r.competition_label, r.competition_label))} & {r.matches} & {r.shots:,} & {r.goals} & {100 * r.goal_rate:.1f} \\\\")
    lines.append("\\midrule")
lines = lines[:-1]
write("splits", "\\begin{tabular}{llrrrr}\n\\toprule\nRole & Competition & M & Shots & Goals & \\% \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------- main table: A-D for both models + references, pooled held-out (and dev log loss)
rows = []
for kind in xg.KINDS:
    for e in xg.EXPERIMENTS:
        k = f"{kind}_{e}"
        rows.append((f"{kind.upper()} {xg.EXP_LABELS[e]}", k))
rows += [("Base rate (constant)", "base"), ("LR, distance + angle", "lr_da"), ("StatsBomb xG", "sb")]
lines = []
for lab, k in rows:
    dev_ll = civ(DEV, k, "log_loss").split(" ")[0]
    lines.append(f"{esc(lab)} & {dev_ll} & {civ(POOLED, k, 'log_loss')} & {civ(POOLED, k, 'brier')} & {civ(POOLED, k, 'roc_auc', 3)} \\\\")
    if k in ("lr_D", "gb_D"):
        lines.append("\\midrule")
write("main", "\\begin{tabular}{lcccc}\n\\toprule\nModel & Dev LL & Test log loss & Test Brier & Test AUC \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------- paired differences on pooled test
items = [("LR: B $-$ A (freeze-frame)", "lr_B", "lr_A"), ("GB: B $-$ A (freeze-frame)", "gb_B", "gb_A"),
         ("LR: C $-$ B (passing)", "lr_C", "lr_B"), ("GB: C $-$ B (passing)", "gb_C", "gb_B"),
         ("LR: D $-$ C (rebound, match)", "lr_D", "lr_C"), ("GB: D $-$ C (rebound, match)", "gb_D", "gb_C"),
         ("GB D $-$ LR D", "gb_D", "lr_D"), ("GB A $-$ LR A", "gb_A", "lr_A"),
         ("GB D $-$ StatsBomb", "gb_D", "sb"), ("LR D $-$ StatsBomb", "lr_D", "sb"),
         ("GB D $-$ distance+angle LR", "gb_D", "lr_da"), ("distance+angle LR $-$ base rate", "lr_da", "base")]
lines = [f"{lab} & {dif(POOLED, a, b)} & {dif(POOLED, a, b, 'brier', 5)} & {dif(POOLED, a, b, 'roc_auc', 3)} \\\\" for lab, a, b in items]
write("diffs", "\\begin{tabular}{lccc}\n\\toprule\nComparison & $\\Delta$ log loss & $\\Delta$ Brier & $\\Delta$ AUC \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------- per tournament
sets = list(dict.fromkeys(ci.loc[ci.set != DEV, "set"]))
lines = []
for st in sets:
    m = met[met.set == st].set_index("model")
    lab = st.replace(" (pooled)", "").replace("Held-out men's tournaments", "All men's test").replace(" (older data version)", "$^\\dagger$")
    lines.append(f"{esc(lab) if '$' not in lab else lab} & {int(m.loc['gb_D', 'n']):,} & {int(m.loc['gb_D', 'goals'])} & {f(m.loc['gb_A', 'log_loss'])} & {f(m.loc['gb_D', 'log_loss'])} & {f(m.loc['sb', 'log_loss'])} & "
                 f"{dif(st, 'gb_B', 'gb_A')} & {dif(st, 'lr_B', 'lr_A')} & {dif(st, 'gb_D', 'sb')} \\\\")
    if st in ("AFCON 2023", "Euro 2024") or "ISL" in st or "WC 2018" in st:
        pass
    if st == "Euro 2024" or st.startswith("ISL"):
        lines.append("\\midrule")
write("per_set", "\\begin{tabular}{lrrccccccc}\n\\toprule\n & & & \\multicolumn{3}{c}{Log loss} & \\multicolumn{3}{c}{Paired differences in log loss [95\\% CI]} \\\\\n\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\n"
      "Set & Shots & Goals & GB A & GB D & SB & GB: B$-$A & LR: B$-$A & GB D$-$SB \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------- leave one group out
lines = []
for g in xg.LOGO_GROUPS:
    cells = [dif(st, f"logo_{k}_{g}", f"{k}_D") for st in (DEV, POOLED) for k in xg.KINDS]
    lines.append(f"{g.replace('_', '-')} & " + " & ".join(cells) + " \\\\")
write("logo", "\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{Development (grouped CV)} & \\multicolumn{2}{c}{Held-out men's tournaments} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
      "Group removed & LR & GB & LR & GB \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------- calibration on pooled test
rows = [("LR D, all dev (no calibration)", "lr_D"), ("LR D, 80\\% dev, raw", "lr_D_fit"), ("\\quad + Platt", "lr_D_platt"), ("\\quad + isotonic", "lr_D_iso"),
        ("GB D, all dev (no calibration)", "gb_D"), ("GB D, 80\\% dev, raw", "gb_D_fit"), ("\\quad + Platt", "gb_D_platt"), ("\\quad + isotonic", "gb_D_iso"),
        ("GB A, all dev (no calibration)", "gb_A"), ("StatsBomb xG", "sb")]
m = met[met.set == POOLED].set_index("model")
lines = []
for lab, k in rows:
    lines.append(f"{lab} & {f(m.loc[k, 'log_loss'])} & {f(m.loc[k, 'cal_intercept'], 3)} & {f(m.loc[k, 'cal_slope'], 3)} & {m.loc[k, 'total_xg']:.1f} & {civ(POOLED, k, 'obs_over_exp', 3)} \\\\")
    if k in ("lr_D_iso", "gb_D_iso"):
        lines.append("\\midrule")
write("calibration", "\\begin{tabular}{lccccc}\n\\toprule\nModel & Log loss & Intercept & Slope & Total xG & Goals/xG [95\\% CI] \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------- total xG versus goals per set
lines = []
for st in sets:
    mm = met[met.set == st].set_index("model")
    lab = st.replace(" (pooled)", "").replace("Held-out men's tournaments", "All men's test").replace(" (older data version)", "$^\\dagger$")
    lines.append(f"{esc(lab) if '$' not in lab else lab} & {int(mm.loc['gb_D', 'goals'])} & {mm.loc['gb_D', 'total_xg']:.1f} & {mm.loc['gb_D_platt', 'total_xg']:.1f} & {mm.loc['lr_D', 'total_xg']:.1f} & {mm.loc['sb', 'total_xg']:.1f} & "
                 f"{civ(st, 'gb_D', 'obs_over_exp', 2)} & {f(mm.loc['gb_D', 'cal_intercept'], 2)} & {f(mm.loc['gb_D', 'cal_slope'], 2)} \\\\")
    if st == "Euro 2024" or st.startswith("ISL"):
        lines.append("\\midrule")
write("total_xg", "\\begin{tabular}{lrrrrrccc}\n\\toprule\n & & \\multicolumn{4}{c}{Total xG} & \\multicolumn{3}{c}{GB D calibration} \\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-9}\n"
      "Set & Goals & GB D & +Platt & LR D & SB & Goals/xG [95\\% CI] & Int. & Slope \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------- reliability bins (GB D raw 80% model, pooled test)
rel = pd.read_csv(R / "reliability_bins.csv")
r = rel[(rel.set == POOLED) & (rel.model == "gb_D_fit")]
rp = rel[(rel.set == POOLED) & (rel.model == "gb_D_platt")].set_index("bin")
lines = [f"{x.lo_edge:.2f}--{x.hi_edge:.2f} & {int(x.n)} & {int(x.goals)} & {x.mean_pred:.3f} & {x.obs_rate:.3f} [{x.obs_low:.3f}, {x.obs_high:.3f}] & "
         f"{int(rp.loc[x.bin, 'n']) if x.bin in rp.index else 0} \\\\" for x in r.itertuples()]
write("reliability", "\\begin{tabular}{lrrccr}\n\\toprule\nxG bin & Shots & Goals & Mean xG & Observed rate [95\\% CI] & Shots (Platt) \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------- rounding check
rc = pd.read_csv(R / "rounding_check.csv")
lines = []
for x in rc.itertuples():
    extra = f"{x.mean_abs_change:.4f} & {100 * getattr(x, '_12'):.1f}\\%" if not pd.isna(x.mean_abs_change) else "-- & --"
    lines.append(f"{esc(x.model.replace('_', ' ').upper().replace('(SHOT LOCATION ONLY)', '(shot only)').replace('(FREEZE-FRAME ONLY)', '(frame only)'))} & {f(x.log_loss_original)} & {f(x.log_loss_rounded)} & {f(x.log_loss_rounded - x.log_loss_original)} & {extra} \\\\")
write("rounding", "\\begin{tabular}{lccccc}\n\\toprule\nModel (what is rounded) & LL & LL rounded & $\\Delta$ & Mean $|\\Delta p|$ & $|\\Delta p|>0.02$ \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------- hyper-parameters
st = json.load(open(R / "settings.json"))
lines = []
for kind in xg.KINDS:
    for e in xg.EXPERIMENTS:
        p = st["best_params"][f"{kind}_{e}"]
        txt = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in p.items())
        lines.append(f"{kind.upper()} & {e} & {esc(txt)} \\\\")
write("params", "\\begin{tabular}{llp{5.6cm}}\n\\toprule\nModel & Exp. & Selected setting \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------- feature dictionary
lines = [f"\\texttt{{{esc(n)}}} & {esc(g.replace('_', '-'))} & {esc(t)} & {esc(d)} \\\\" for n, (g, t, d) in xg.FEATURES.items()]
write("features", "\\begin{tabular}{p{3.0cm}p{1.5cm}p{1.45cm}p{10.35cm}}\n\\toprule\nFeature & Group & Type & Definition \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------- single-team seasons excluded
stx = pd.read_csv(R / "single_team_seasons_excluded.csv")

# ---------- excluded single-team seasons and penalties (appendix)
lines = [f"{esc(r.competition)} & {r.matches} & {esc(r.team_in_every_match)} \\\\" for r in stx.itertuples()]
write("excluded", "\\begin{tabular}{lrl}\n\\toprule\nSeason & Matches & Team in every match \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
pen = pd.read_csv(R / "penalty_metrics.csv")
nm = {"dev": "Development", "test": "Main test", "wc2018": "WC 2018", "isl": "ISL 2021/22", "women": "Women's"}
lines = [f"{nm[r.split]} & {esc(r.model)} & {r.n} & {r.goals} & {100*r.obs_rate:.1f} & {r.log_loss:.3f} \\\\" for r in pen.itertuples()]
write("penalties", "\\begin{tabular}{llrrrr}\n\\toprule\nSet & Predictor & Pens & Goals & \\% & Log loss \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

print("tables written to", OUT)
print(stx.to_string())
