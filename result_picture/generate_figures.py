"""
生成论文图表脚本
根据 results/final/all_attack_results.csv 生成以下图表和表格：
1. 主结果表
2. Robustness Drop 表
3. Dynamic 权重表
4. 主结果柱状图（两张）
5. Robustness Drop 柱状图
6. Dynamic 权重折线图
7. Clean vs Attack 对比图
"""

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ─── 全局字体与风格设置 ──────────────────────────────────────────────────────
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Palatino"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#D9D9D9",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "figure.dpi": 150,
})

# ─── 路径 ────────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(ROOT, "..", "results", "final", "all_attack_results.csv")
OUT_DIR = ROOT
os.makedirs(OUT_DIR, exist_ok=True)

# ─── 配色（统一，低饱和度学术风格）─────────────────────────────────────────
PALETTE = {
    "MI":              "#4C72B0",
    "MT":              "#DD8452",
    "MI-adv":          "#2F4F7F",
    "MT-adv":          "#A65E35",
    "MM-equal":        "#55A868",
    "MM-weighted":     "#C44E52",
    "MM-dynamic":      "#8172B3",
    "MM-equal-adv":    "#8C8C8C",
    "MM-weighted-adv": "#937860",
    "MM-dynamic-adv":  "#DA8BC3",
}

SCENARIO_ORDER = ["clean", "image_fgsm", "image_pgd", "text_synonym", "joint_fgsm", "joint_pgd"]
SCENARIO_LABELS = {
    "clean":        "Clean",
    "image_fgsm":   "Img-FGSM",
    "image_pgd":    "Img-PGD",
    "text_synonym": "Txt-Synonym",
    "joint_fgsm":   "Joint-FGSM",
    "joint_pgd":    "Joint-PGD",
}

MODEL_ORDER = ["MI", "MT", "MI-adv", "MT-adv", "MM-equal", "MM-weighted", "MM-dynamic",
               "MM-equal-adv", "MM-weighted-adv", "MM-dynamic-adv"]
MODEL_DISPLAY = {
    "image":           "MI",
    "text":            "MT",
    "image_adv":       "MI-adv",
    "text_adv":        "MT-adv",
    "mm_equal":        "MM-equal",
    "mm_weighted":     "MM-weighted",
    "mm_dynamic":      "MM-dynamic",
    "mm_equal_adv":    "MM-equal-adv",
    "mm_weighted_adv": "MM-weighted-adv",
    "mm_dynamic_adv":  "MM-dynamic-adv",
}

# ─── 数据加载与预处理 ─────────────────────────────────────────────────────────

def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    def get_scenario(row):
        am = row["attack_mode"]
        ia = str(row.get("image_attack", ""))
        ta = str(row.get("text_attack", ""))
        if am == "clean":
            return "clean"
        elif am == "image_fgsm":
            return "image_fgsm"
        elif am == "image_pgd":
            return "image_pgd"
        elif am == "text_synonym":
            return "text_synonym"
        elif am == "joint_fgsm_synonym":
            return "joint_fgsm"
        elif am == "joint_pgd_synonym":
            return "joint_pgd"
        elif am == "image":
            if ia == "fgsm":
                return "image_fgsm"
            elif ia == "pgd":
                return "image_pgd"
        elif am == "text":
            if ta == "synonym":
                return "text_synonym"
            elif ta == "delete":
                return "text_delete"
        return am

    df["scenario"] = df.apply(get_scenario, axis=1)
    df["model_display"] = df["model_name"].map(MODEL_DISPLAY)

    # 只保留 epsilon=0.0001 的 MI / MI-adv 行（去掉 0.0005 的对比组）
    df = df[~((df["model_name"].isin(["image", "image_adv"])) & (df["epsilon"] == 0.0005))]
    # 去掉 text_delete
    df = df[df["scenario"] != "text_delete"]
    return df


def build_pivot(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """构建 model × scenario 透视表。"""
    piv = df.pivot_table(index="model_display", columns="scenario",
                         values=metric, aggfunc="first")
    # 按固定顺序重索引
    rows = [m for m in MODEL_ORDER if m in piv.index]
    cols = [s for s in SCENARIO_ORDER if s in piv.columns]
    return piv.reindex(index=rows, columns=cols)


# ─── 辅助绘图函数 ─────────────────────────────────────────────────────────────

def save_fig(fig, name: str):
    for ext in ("png", "pdf"):
        path = os.path.join(OUT_DIR, f"{name}.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"  saved: {name}.png / .pdf")


def bar_chart(ax, data: pd.DataFrame, title: str, ylabel: str,
              models: list, scenarios: list,
              bar_width: float = 0.11, ylim=(0, 1.05)):
    """在 ax 上绘制分组柱状图。"""
    n_models = len(models)
    n_groups = len(scenarios)
    x = np.arange(n_groups)
    offsets = np.linspace(-(n_models - 1) / 2, (n_models - 1) / 2, n_models) * bar_width

    for i, model in enumerate(models):
        vals = [data.loc[model, s] if (model in data.index and s in data.columns
                                       and not pd.isna(data.loc[model, s]))
                else np.nan
                for s in scenarios]
        ax.bar(x + offsets[i], vals, width=bar_width,
               label=model, color=PALETTE[model],
               edgecolor="black", linewidth=0.8, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([SCENARIO_LABELS[s] for s in scenarios],
                       fontsize=10, rotation=0)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.tick_params(axis="y", labelsize=9)


# ═══════════════════════════════════════════════════════════════════════════════
#  1. 主结果表
# ═══════════════════════════════════════════════════════════════════════════════

def make_main_result_table(df: pd.DataFrame):
    print("[Table 1] 主结果表 …")
    f1_piv  = build_pivot(df, "f1")
    acc_piv = build_pivot(df, "accuracy")

    # 合并两指标（F1 / Acc 并列）
    rows = []
    for model in MODEL_ORDER:
        for scen in SCENARIO_ORDER:
            f1  = f1_piv.loc[model, scen]  if (model in f1_piv.index  and scen in f1_piv.columns)  else np.nan
            acc = acc_piv.loc[model, scen] if (model in acc_piv.index and scen in acc_piv.columns) else np.nan
            rows.append({"Model": model, "Scenario": SCENARIO_LABELS[scen],
                         "F1": f1, "Accuracy": acc})
    tbl = pd.DataFrame(rows)

    # 宽表（以 F1 为主）
    f1_wide = f1_piv.rename(columns=SCENARIO_LABELS).round(4)
    f1_wide.index.name = "Model"
    f1_wide.to_csv(os.path.join(OUT_DIR, "table1_main_results_f1.csv"))

    acc_wide = acc_piv.rename(columns=SCENARIO_LABELS).round(4)
    acc_wide.index.name = "Model"
    acc_wide.to_csv(os.path.join(OUT_DIR, "table1_main_results_acc.csv"))
    print("  saved: table1_main_results_f1.csv / table1_main_results_acc.csv")


# ═══════════════════════════════════════════════════════════════════════════════
#  2. Robustness Drop 表
# ═══════════════════════════════════════════════════════════════════════════════

def make_drop_table(df: pd.DataFrame):
    print("[Table 2] Robustness Drop 表 …")
    mm_models = ["MM-equal", "MM-weighted", "MM-dynamic",
                 "MM-equal-adv", "MM-weighted-adv", "MM-dynamic-adv"]
    f1_piv = build_pivot(df, "f1")
    attack_scenes = ["image_fgsm", "image_pgd", "text_synonym", "joint_fgsm", "joint_pgd"]

    rows = {}
    for model in mm_models:
        clean_f1 = f1_piv.loc[model, "clean"] if "clean" in f1_piv.columns else np.nan
        drops = {}
        for scen in attack_scenes:
            atk_f1 = f1_piv.loc[model, scen] if scen in f1_piv.columns else np.nan
            drops[SCENARIO_LABELS[scen]] = round(clean_f1 - atk_f1, 4) if not (
                pd.isna(clean_f1) or pd.isna(atk_f1)) else np.nan
        rows[model] = drops

    drop_df = pd.DataFrame(rows).T
    drop_df.index.name = "Model"
    drop_df.to_csv(os.path.join(OUT_DIR, "table2_robustness_drop_f1.csv"))
    print("  saved: table2_robustness_drop_f1.csv")
    return drop_df


# ═══════════════════════════════════════════════════════════════════════════════
#  3. Dynamic 权重表
# ═══════════════════════════════════════════════════════════════════════════════

def make_dynamic_weight_table(df: pd.DataFrame):
    print("[Table 3] Dynamic 权重表 …")
    dyn_models = ["MM-dynamic", "MM-dynamic-adv"]
    dyn_df = df[df["model_display"].isin(dyn_models)][
        ["model_display", "scenario", "mean_w_img", "mean_w_txt"]
    ].copy()
    dyn_df = dyn_df[dyn_df["scenario"].isin(SCENARIO_ORDER)]

    rows = []
    for model in dyn_models:
        for scen in SCENARIO_ORDER:
            sub = dyn_df[(dyn_df["model_display"] == model) & (dyn_df["scenario"] == scen)]
            if len(sub):
                w_img = round(sub.iloc[0]["mean_w_img"], 4)
                w_txt = round(sub.iloc[0]["mean_w_txt"], 4)
            else:
                w_img, w_txt = np.nan, np.nan
            rows.append({"Model": model, "Scenario": SCENARIO_LABELS[scen],
                         "mean_w_img": w_img, "mean_w_txt": w_txt})

    tbl = pd.DataFrame(rows)
    tbl.to_csv(os.path.join(OUT_DIR, "table3_dynamic_weights.csv"), index=False)
    print("  saved: table3_dynamic_weights.csv")
    return tbl


# ═══════════════════════════════════════════════════════════════════════════════
#  4. 主结果柱状图（图1 + 图2）
# ═══════════════════════════════════════════════════════════════════════════════

def make_main_bar_charts(df: pd.DataFrame):
    print("[Figure 4] 主结果柱状图 …")
    f1_piv = build_pivot(df, "f1")
    all_models = MODEL_ORDER

    for fig_idx, (scenes, fname) in enumerate([
        (["clean", "image_fgsm", "image_pgd"],        "fig4a_main_results_image"),
        (["text_synonym", "joint_fgsm", "joint_pgd"],  "fig4b_main_results_text_joint"),
    ], 1):
        fig, ax = plt.subplots(figsize=(10, 5))
        bar_chart(ax, f1_piv, f"Main Results – F1 Score (Group {fig_idx})",
                  "F1 Score", all_models, scenes, bar_width=0.09)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, fontsize=10, loc="lower right",
                  frameon=False, ncol=2)
        fig.tight_layout()
        save_fig(fig, fname)
        plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════════
#  5. Robustness Drop 柱状图
# ═══════════════════════════════════════════════════════════════════════════════

def make_drop_bar_chart(drop_df: pd.DataFrame):
    print("[Figure 5] Robustness Drop 柱状图 …")
    mm_models = ["MM-equal", "MM-weighted", "MM-dynamic",
                 "MM-equal-adv", "MM-weighted-adv", "MM-dynamic-adv"]
    attack_scene_labels = ["Img-FGSM", "Img-PGD", "Txt-Synonym", "Joint-FGSM", "Joint-PGD"]

    n_models = len(mm_models)
    n_groups = len(attack_scene_labels)
    bar_width = 0.12
    x = np.arange(n_groups)
    offsets = np.linspace(-(n_models - 1) / 2, (n_models - 1) / 2, n_models) * bar_width

    fig, ax = plt.subplots(figsize=(11, 5))
    for i, model in enumerate(mm_models):
        vals = drop_df.loc[model].values.tolist()
        ax.bar(x + offsets[i], vals, width=bar_width,
               label=model, color=PALETTE[model],
               edgecolor="black", linewidth=0.8, zorder=3)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(attack_scene_labels, fontsize=10)
    ax.set_ylabel("Drop in F1 (Clean − Attack)", fontsize=11)
    ax.set_title("Robustness Drop (F1) under Adversarial Attacks", fontsize=13,
                 fontweight="bold", pad=8)
    ax.tick_params(axis="y", labelsize=9)
    ax.legend(fontsize=10, loc="upper right", frameon=False, ncol=2)
    fig.tight_layout()
    save_fig(fig, "fig5_robustness_drop")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════════
#  6. Dynamic 权重折线图
# ═══════════════════════════════════════════════════════════════════════════════

def make_dynamic_weight_plot(tbl: pd.DataFrame):
    print("[Figure 6] Dynamic 权重折线图 …")
    dyn_models = ["MM-dynamic", "MM-dynamic-adv"]
    scene_labels = [SCENARIO_LABELS[s] for s in SCENARIO_ORDER]

    # 线型与 marker
    styles = {
        "MM-dynamic":     ("-",  "o"),
        "MM-dynamic-adv": ("--", "s"),
    }
    w_colors = {"mean_w_img": "#4C72B0", "mean_w_txt": "#C44E52"}

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, metric, metric_label in zip(axes,
                                        ["mean_w_img", "mean_w_txt"],
                                        ["mean(w_img)", "mean(w_txt)"]):
        for model in dyn_models:
            sub = tbl[tbl["Model"] == model].set_index("Scenario")
            vals = [sub.loc[SCENARIO_LABELS[s], metric]
                    if SCENARIO_LABELS[s] in sub.index else np.nan
                    for s in SCENARIO_ORDER]
            ls, mk = styles[model]
            ax.plot(scene_labels, vals, linestyle=ls, marker=mk,
                    linewidth=2.0, markersize=6,
                    color=w_colors[metric],
                    alpha=0.7 if model == "MM-dynamic-adv" else 1.0,
                    label=model)

        ax.set_title(f"Dynamic Fusion Weight – {metric_label}",
                     fontsize=12, fontweight="bold", pad=6)
        ax.set_ylabel(metric_label, fontsize=11)
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", labelsize=9, rotation=20)
        ax.tick_params(axis="y", labelsize=9)
        ax.legend(fontsize=10, frameon=False)

    fig.suptitle("Dynamic Fusion Modal Weights across Attack Scenarios",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig6_dynamic_weights")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════════
#  7. Clean vs Attack 对比图
# ═══════════════════════════════════════════════════════════════════════════════

def make_clean_vs_attack_chart(df: pd.DataFrame):
    print("[Figure 7] Clean vs Attack 对比图 …")
    sel_models  = ["MI", "MT", "MM-equal", "MM-weighted", "MM-dynamic-adv"]
    sel_scenes  = ["clean", "image_pgd", "text_synonym", "joint_pgd"]
    scene_lbls  = [SCENARIO_LABELS[s] for s in sel_scenes]
    f1_piv = build_pivot(df, "f1")

    # 折线图风格
    line_styles = ["-", "--", "-.", ":", "-"]
    markers     = ["o", "s", "^", "D", "v"]

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, model in enumerate(sel_models):
        vals = [f1_piv.loc[model, s] if (model in f1_piv.index and s in f1_piv.columns
                                          and not pd.isna(f1_piv.loc[model, s]))
                else np.nan
                for s in sel_scenes]
        ax.plot(scene_lbls, vals,
                linestyle=line_styles[i % len(line_styles)],
                marker=markers[i % len(markers)],
                linewidth=2.0, markersize=7,
                color=PALETTE[model], label=model)

    ax.set_ylabel("F1 Score", fontsize=11)
    ax.set_title("F1 Score: Clean vs. Adversarial Attack Scenarios\n(Representative Models)",
                 fontsize=12, fontweight="bold", pad=8)
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", labelsize=9)
    ax.legend(fontsize=10, frameon=False, loc="lower left")
    fig.tight_layout()
    save_fig(fig, "fig7_clean_vs_attack")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════════
#  主入口
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print(f"Loading data from: {CSV_PATH}")
    df = load_data(CSV_PATH)
    print(f"  Total rows loaded: {len(df)}\n")

    make_main_result_table(df)
    drop_df = make_drop_table(df)
    dyn_tbl = make_dynamic_weight_table(df)
    make_main_bar_charts(df)
    make_drop_bar_chart(drop_df)
    make_dynamic_weight_plot(dyn_tbl)
    make_clean_vs_attack_chart(df)

    print("\n全部图表已生成，保存至:", OUT_DIR)


if __name__ == "__main__":
    main()
