"""Render only provenance-verified evidence; stale inputs become explicit status panels."""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path
ROOT = Path(os.environ.get("F4_ROOT_DIR", str(Path(__file__).resolve().parents[1]))).resolve()
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache" / "mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from report.artifact_status import load_report_evidence
FIG_DIR = ROOT / "report" / "figures"
FIGURE_NAMES = ["fig1_validation_scores.png", "fig2_model_probability.png",
                "fig3_carrier_compliance.png", "fig4_test_diagnostics.png"]


def configure_style():
    plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Microsoft YaHei","SimHei","Noto Sans SC","DejaVu Sans"],
                        "axes.unicode_minus":False, "font.size":10, "axes.spines.top":False,
                        "axes.spines.right":False, "savefig.dpi":220})


def _pending(ax, reason):
    ax.axis("off")
    ax.text(.5,.65,"STALE / 待重训",ha="center",va="center",fontsize=22,color="#B45309",transform=ax.transAxes)
    ax.text(.5,.42,reason,ha="center",va="center",fontsize=11,transform=ax.transAxes)
    ax.text(.5,.2,"旧结果仅为历史证据，不代表修复后性能",ha="center",fontsize=10,color="#64748B",transform=ax.transAxes)


def generate_figures(data=None):
    configure_style()
    FIG_DIR.mkdir(parents=True,exist_ok=True)
    data = data if data is not None else load_report_evidence(ROOT)
    results=[]
    for index,name in enumerate(FIGURE_NAMES):
        fig, ax = plt.subplots(figsize=(8.8,4.5),layout="constrained")
        bounds=data.get("bounds") if data.get("oof",{}).get("status")=="CURRENT" else None
        prob=data.get("probability") if bounds else None
        diag=data.get("test_diagnostics") if data.get("test",{}).get("status")=="CURRENT" else None
        state="CURRENT"
        if index==0 and bounds:
            rows=bounds.get("splits",{})
            names=list(rows)
            ax.bar(names,[rows[n]["achieved_ME"] for n in names],label="ME",color="#1B365D")
            baseline=np.array([rows[n]["achieved_ME"] for n in names])
            for field,label,color in [("achieved_pen_on","准时罚分","#0D9488"),("achieved_pen_sev","严重罚分","#DC2626")]:
                vals=np.array([rows[n][field] for n in names]);ax.bar(names,vals,bottom=baseline,label=label,color=color);baseline+=vals
            ax.set_title("当前同源 OOT 严格版 A 分解（越低越好）");ax.set_ylabel("小时");ax.legend()
        elif index==1 and prob:
            rows=dict(prob.get("families",{}))
            if "v5_6fam_stack" in prob: rows["6fam_stack"]=prob["v5_6fam_stack"]
            ax.barh(list(rows),[r["crps_trapz"] for r in rows.values()],color="#0D9488")
            ax.set_title("当前 OOF 概率质量（不等于官方 A 分数）");ax.set_xlabel("离散分位积分 CRPS 近似")
        elif index==2 and bounds:
            rows=bounds.get("splits",{}).get("hold_sep12",{}).get("per_carrier",[])
            for row in rows:
                ax.scatter(100*row["r_g"],100*row["s_g"],s=45,color="#1B365D")
                ax.annotate(row["lgs_company_nm"],(100*row["r_g"],100*row["s_g"]),xytext=(4,4),textcoords="offset points",fontsize=8)
            ax.axvline(90,color="#D97706",linestyle="--");ax.axhline(3,color="#DC2626",linestyle="--")
            ax.set_title("主验证折服务商 SLA：右下区域达标");ax.set_xlabel("准时率 (%)");ax.set_ylabel("严重超时率 (%)")
        elif index==3 and diag:
            rows=diag.get("per_carrier",[])
            y=np.arange(len(rows));means=np.array([r["mean"] for r in rows]);lo=np.array([r["q10"] for r in rows]);hi=np.array([r["q90"] for r in rows])
            ax.hlines(y,lo,hi,color="#0D9488",linewidth=5,alpha=.5)
            ax.scatter(means,y,color="#1B365D",label="均值")
            ax.set_yticks(y,[r["lgs_company_nm"] for r in rows]);ax.set_xlabel("承诺小时：横线为 q10-q90")
            ax.set_title(f"测试预测诊断 N={diag['n_rows']:,}（无真实标签，不是测试成绩）");ax.legend()
        else:
            state="STALE";_pending(ax,"缺少匹配当前源码/输入/输出哈希的完成清单")
        fig.savefig(FIG_DIR/name);plt.close(fig)
        results.append({"file":name,"status":state})
    (FIG_DIR/"figures_status.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    return results


def main():
    print(json.dumps(generate_figures(),ensure_ascii=False))


if __name__=="__main__":
    main()
