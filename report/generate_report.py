"""Build <=10-page publication-grade PDF solution report (F4_solution_report.pdf)
deterministically in-sandbox via Matplotlib PdfPages (fonttype=42, A4).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import unicodedata
from pathlib import Path

ROOT = Path(os.environ.get("F4_ROOT_DIR", str(Path(__file__).resolve().parents[1]))).resolve()
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report.artifact_status import load_report_evidence
os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache" / "mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

REPORT_DIR = ROOT / "report"
FIG_DIR = REPORT_DIR / "figures"
PDF_PATH = REPORT_DIR / "F4_solution_report.pdf"

A4_W, A4_H = 8.27, 11.69
X_L, X_R = 0.065, 0.935
BODY_W = X_R - X_L

C_NAVY = "#1B365D"
C_TEAL = "#0D9488"
C_CORAL = "#DC2626"
C_AMBER = "#B45309"
C_SLATE = "#334155"
C_MUTED = "#64748B"
C_BG_LIGHT = "#F1F5F9"
C_BG_BLUE = "#EFF6FF"
C_BG_GREEN = "#F0FDF4"
C_RULE = "#CBD5E1"


def configure_fonts() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans SC", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
    })


def char_units(ch: str) -> float:
    if unicodedata.east_asian_width(ch) in ("W", "F"):
        return 1.88
    if ch in ("—", "–", "·", "×", "→"):
        return 1.35
    return 1.0


def wrap_cjk(text: str, max_units: float = 92.0) -> list[str]:
    """Wrap mixed Chinese/English text cleanly without orphaned leading punctuation."""
    no_line_start = set("，。、；：！？）】》.,;:!?)")
    lines: list[str] = []
    for para in text.split("\n"):
        if not para.strip():
            lines.append("")
            continue
        cur = ""
        cur_u = 0.0
        i = 0
        n = len(para)
        while i < n:
            ch = para[i]
            # Keep contiguous ASCII word/number together when possible
            if ord(ch) < 128 and ch not in (" ", "\t") and ch not in no_line_start:
                j = i
                while j < n and ord(para[j]) < 128 and para[j] not in (" ", "\t"):
                    j += 1
                tok = para[i:j]
                tu = sum(char_units(c) for c in tok)
                if cur_u + tu > max_units and cur.strip():
                    lines.append(cur.rstrip())
                    cur = tok
                    cur_u = tu
                else:
                    cur += tok
                    cur_u += tu
                i = j
            else:
                cu = char_units(ch)
                if cur_u + cu > max_units and cur.strip() and ch not in no_line_start:
                    lines.append(cur.rstrip())
                    cur = "" if ch == " " else ch
                    cur_u = 0.0 if ch == " " else cu
                else:
                    cur += ch
                    cur_u += cu
                i += 1
        if cur.strip():
            lines.append(cur.rstrip())
    return lines


class PageCanvas:
    def __init__(self, page_num: int, total_pages: int = 10, show_running_header: bool = True) -> None:
        self.fig = plt.figure(figsize=(A4_W, A4_H))
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0])
        self.ax.set_xlim(0.0, 1.0)
        self.ax.set_ylim(0.0, 1.0)
        self.ax.axis("off")
        self.y = 0.945

        if show_running_header:
            self.ax.text(X_L, 0.968, "2026 AI 创新挑战赛 · 全球智能履约赛道：F4 包裹何时到？",
                         fontsize=7.8, color=C_MUTED, va="bottom", ha="left")
            self.ax.text(X_R, 0.968, "方案报告（客观预测）",
                         fontsize=7.8, color=C_MUTED, va="bottom", ha="right")
            self.ax.plot([X_L, X_R], [0.962, 0.962], color=C_RULE, linewidth=0.7)
            self.y = 0.940

        # Footer
        self.ax.plot([X_L, X_R], [0.043, 0.043], color=C_RULE, linewidth=0.7)
        self.ax.text(X_L, 0.027, "F4 跨境包裹时效承诺 | 证据状态随页标注", fontsize=7.5, color=C_MUTED, va="center", ha="left")
        self.ax.text(X_R, 0.027, f"第 {page_num} 页 / 共 {total_pages} 页", fontsize=7.8, color=C_SLATE, va="center", ha="right")

    def banner(self, title: str, subtitle: str, badge: str | None = None) -> None:
        h = 0.072
        rect = mpatches.FancyBboxPatch(
            (X_L, self.y - h), BODY_W, h,
            boxstyle="round,pad=0.004,rounding_size=0.008",
            facecolor=C_NAVY, edgecolor="none",
        )
        self.ax.add_patch(rect)
        self.ax.text(0.5, self.y - 0.026, title, fontsize=14.5, fontweight="bold", color="white", ha="center", va="center")
        self.ax.text(0.5, self.y - 0.053, subtitle, fontsize=8.8, color="#E2E8F0", ha="center", va="center")
        if badge:
            self.ax.text(X_R - 0.012, self.y - 0.016, badge, fontsize=7.5, fontweight="bold",
                         color="#FEF08A", ha="right", va="center")
        self.y -= (h + 0.018)

    def section(self, title: str) -> None:
        self.y -= 0.004
        self.ax.add_patch(mpatches.Rectangle((X_L, self.y - 0.024), 0.006, 0.022, facecolor=C_TEAL, edgecolor="none"))
        self.ax.text(X_L + 0.014, self.y - 0.013, title, fontsize=11.6, fontweight="bold", color=C_NAVY, va="center", ha="left")
        self.ax.plot([X_L, X_R], [self.y - 0.029, self.y - 0.029], color=C_NAVY, linewidth=0.8, alpha=0.45)
        self.y -= 0.042

    def subsection(self, title: str) -> None:
        self.y -= 0.003
        self.ax.text(X_L, self.y - 0.009, title, fontsize=10.0, fontweight="bold", color=C_TEAL, va="center", ha="left")
        self.y -= 0.023

    def paragraph(self, text: str, fontsize: float = 8.9, color: str = "#1E293B", indent: float = 0.0, max_units: float = 92.0) -> None:
        lines = wrap_cjk(text, max_units=max_units - indent * 100)
        dy = 0.0168 if fontsize <= 9.0 else 0.0182
        for line in lines:
            self.ax.text(X_L + indent, self.y, line, fontsize=fontsize, color=color, va="top", ha="left")
            self.y -= dy
        self.y -= 0.004

    def bullet(self, lead: str, body: str, fontsize: float = 8.7) -> None:
        full = f"• {lead}：{body}" if lead else f"• {body}"
        lines = wrap_cjk(full, max_units=89.0)
        dy = 0.0164
        for idx, line in enumerate(lines):
            x0 = X_L + (0.006 if idx == 0 else 0.018)
            self.ax.text(x0, self.y, line, fontsize=fontsize, color="#1E293B", va="top", ha="left")
            self.y -= dy
        self.y -= 0.003

    def formula_box(self, lines: list[str], bg: str = C_BG_LIGHT) -> None:
        n = len(lines)
        h = 0.015 + n * 0.0205
        self.ax.add_patch(mpatches.Rectangle((X_L + 0.01, self.y - h), BODY_W - 0.02, h,
                                             facecolor=bg, edgecolor=C_RULE, linewidth=0.6))
        self.ax.add_patch(mpatches.Rectangle((X_L + 0.01, self.y - h), 0.004, h,
                                             facecolor=C_NAVY, edgecolor="none"))
        cy = self.y - 0.010
        for ln in lines:
            self.ax.text(0.5, cy, ln, fontsize=8.8, color=C_NAVY, fontweight="bold", va="top", ha="center")
            cy -= 0.0205
        self.y -= (h + 0.010)

    def callout(self, title: str, items: list[str], bg: str = C_BG_BLUE, accent: str = C_NAVY) -> None:
        wrapped_all: list[str] = []
        for it in items:
            wrapped_all.extend(wrap_cjk(it, max_units=85.0))
        h = 0.032 + len(wrapped_all) * 0.0156
        self.ax.add_patch(mpatches.Rectangle((X_L, self.y - h), BODY_W, h,
                                             facecolor=bg, edgecolor=C_RULE, linewidth=0.6))
        self.ax.add_patch(mpatches.Rectangle((X_L, self.y - h), 0.005, h, facecolor=accent, edgecolor="none"))
        self.ax.text(X_L + 0.014, self.y - 0.010, title, fontsize=9.2, fontweight="bold", color=accent, va="top", ha="left")
        cy = self.y - 0.030
        for ln in wrapped_all:
            self.ax.text(X_L + 0.016, cy, ln, fontsize=8.3, color="#1E293B", va="top", ha="left")
            cy -= 0.0156
        self.y -= (h + 0.012)

    def table(
        self,
        headers: list[str],
        rows: list[list[str]],
        col_widths: list[float],
        aligns: list[str] | None = None,
        fontsize: float = 7.6,
        row_h: float = 0.0215,
        highlight_rows: set[int] | None = None,
    ) -> None:
        if aligns is None:
            aligns = ["l"] * len(headers)
        highlight_rows = highlight_rows or set()
        total_w = sum(col_widths)
        widths = [BODY_W * (w / total_w) for w in col_widths]
        xs = [X_L]
        for w in widths[:-1]:
            xs.append(xs[-1] + w)

        # Header
        hdr_h = row_h * 1.15
        self.ax.add_patch(mpatches.Rectangle((X_L, self.y - hdr_h), BODY_W, hdr_h, facecolor=C_NAVY, edgecolor="none"))
        for x0, w, hdr, al in zip(xs, widths, headers, aligns):
            tx = x0 + 0.006 if al == "l" else (x0 + w - 0.006 if al == "r" else x0 + w / 2)
            ha = "left" if al == "l" else ("right" if al == "r" else "center")
            self.ax.text(tx, self.y - hdr_h / 2, hdr, fontsize=fontsize, fontweight="bold", color="white", va="center", ha=ha)
        self.y -= hdr_h

        # Rows
        for r_idx, row in enumerate(rows):
            # Support multi-line cells via wrap_cjk if needed
            max_lines = max(len(str(c).split("\n")) for c in row)
            rh = row_h * (1.0 + 0.68 * (max_lines - 1))
            if r_idx in highlight_rows:
                bg = "#FEF3C7"
            else:
                bg = C_BG_LIGHT if r_idx % 2 == 1 else "white"
            self.ax.add_patch(mpatches.Rectangle((X_L, self.y - rh), BODY_W, rh, facecolor=bg, edgecolor=C_RULE, linewidth=0.35))
            for x0, w, cell, al in zip(xs, widths, row, aligns):
                tx = x0 + 0.006 if al == "l" else (x0 + w - 0.006 if al == "r" else x0 + w / 2)
                ha = "left" if al == "l" else ("right" if al == "r" else "center")
                fw = "bold" if r_idx in highlight_rows else "normal"
                col = C_NAVY if r_idx in highlight_rows else "#1E293B"
                self.ax.text(tx, self.y - rh / 2, str(cell), fontsize=fontsize, fontweight=fw, color=col, va="center", ha=ha)
            self.y -= rh
        self.y -= 0.011

    def figure(self, img_path: Path, caption: str, max_h: float = 0.34) -> None:
        img = mpimg.imread(img_path)
        ih, iw = img.shape[0], img.shape[1]
        # Convert figure width fraction -> inches -> height fraction preserving aspect ratio
        w_in = BODY_W * A4_W
        h_in = w_in * (ih / iw)
        h_frac = h_in / A4_H
        w_frac = BODY_W
        if h_frac > max_h:
            scale = max_h / h_frac
            h_frac = max_h
            w_frac = BODY_W * scale
        x0 = 0.5 - w_frac / 2
        ax_img = self.fig.add_axes([x0, self.y - h_frac, w_frac, h_frac])
        ax_img.imshow(img)
        ax_img.axis("off")
        self.y -= (h_frac + 0.007)
        self.ax.text(0.5, self.y, caption, fontsize=8.0, color=C_SLATE, fontweight="bold", va="top", ha="center")
        self.y -= 0.022


def load_real_data() -> dict:
    """Never combine legacy V4 test outputs with current V5 OOF diagnostics."""
    data = load_report_evidence(ROOT)
    team_file = ROOT / "docs" / "team_info.json"
    data["team_info"] = json.loads(team_file.read_text(encoding="utf-8")) if team_file.exists() else {}
    return data


def build_report_sections(data: dict) -> list[dict]:
    """Text and evidence selection shared by PDF and editable LaTeX export."""
    current = data.get("status") == "CURRENT"
    oof_current = data.get("oof", {}).get("status") == "CURRENT" and data.get("bounds") is not None
    test_current = data.get("test", {}).get("status") == "CURRENT" and data.get("test_diagnostics") is not None
    state = "CURRENT（产物哈希一致；不等于官方成绩）" if current else "STALE / 待重训：历史结果不代表修复后成绩"
    pages = [
        {"title": "交付状态：待提供官网模板", "blocks": [
            ("不是官方《作品说明单》", "本页和下一页仅是交付检查页，不冒充官网表格。正式参赛前，须用主办方官网的两页《作品说明单》替换；未提供模板时本文件仅为技术草稿。"),
            ("当前证据状态", state),
            ("本次修复范围", "纠正已定位的可得标签边界、缓存和文件完整性、环境复现、统计公式及报告证据表达；没有开展新模型选型、超参数搜索或以隐藏测试成绩为目标的算法优化。"),
            ("证据原则", "只有完成 manifest 校验的当前代码、输入与输出链，才允许展示为当前本地验证结果。旧文件不会因改名、重新绘图或修复代码而自动成为新结果。"),
        ]},
        {"title": "提交清单与复现边界", "blocks": [
            ("必须提交", "题包要求 CSV 为 pkg_no,pred_hours，测试包裹各一行、无重无漏、有限正数；PDF 不超过10页且前两页为官网作品说明单。官网通用清单中的 AI 协作记录等材料仍须逐项核对。"),
            ("待补材料", "官网作品说明单模板及参赛人实际填写信息；官网完整作品提交清单；修复后完整 OOF、测试预测、统一报告及最终验收记录。不能用自拟表格或未运行脚本替代完成证据。"),
            ("历史记录保留", "修复前源码、报告与原始哈希保存在修复批次 original/ 和 original_manifest.json；原项目既有台账、预测、缓存为历史实验记录。本报告不删去或改写历史成绩，也不将其重新标为已修复成绩。"),
            ("单一环境", "以当前源码中的项目根目录或 F4_ROOT_DIR 定位路径；安装锁定依赖后运行 scripts/run_pipeline.py。CPU/GPU运行路径、随机种子、模型集合和输入哈希由运行清单记录。"),
        ]},
        {"title": "任务理解与现有技术方案", "blocks": [
            ("决策与目标", "在 issue_time 决策，预测从 pay_time 到签收的总小时数。严格版 A = |mean(T)-mean(y)| + 准时罚分 + 严重超时罚分；标准版 B 不含严重超时罚分。分数越低越好。"),
            ("逐商罚分求和", "准时罚分 = 500 × Σ_g max(0,0.90-r_g)；严重超时罚分 = 500 × Σ_g max(0,s_g-0.03)。罚分不除以服务商数量；严重超时定义为 y-T>24。"),
            ("现有建模结构", "保留既有基础/类别/拥堵/历史目标编码/环节统计特征、LightGBM/XGBoost/CatBoost/HGBR/神经网络/线性分位数六家族，以及分商分位融合、尾部分类器与校准决策层。此次不宣称新增算法收益。"),
            ("业务权衡", "服务商体量差异不能稀释小服务商罚分；承诺整体过高增加均值误差，承诺过低增加 SLA 罚分。必须用同口径的逐折及逐服务商记录解释收益，而不是只看 pooled 指标。"),
        ]},
        {"title": "时序验证与数据边界", "blocks": [
            ("一阶段训练", "滚动切分训练侧只使用 cutoff 前已签收标签，验证侧保留全部真实标签。单包裹流入后的环节时间不能直接作为该包裹输入；历史聚合也必须满足可得性边界。"),
            ("二阶段训练", "上一折不等于其标签已可得。Stacking、尾部分类器、校准与消融重建统一按 sign_time<目标cutoff 筛选，同时对 Q、目标、权重与额外特征使用同一行掩码。无 sign_time 时才按 pay_time+标签重建。"),
            ("测试训练口径", "题包允许最终测试使用全部训练标签；此口径与本地 OOT 的严格标签可得性限制不同，不能混淆。测试仍不能使用单包裹未来环节字段。"),
            ("仍需验证", "重新训练后检查各折、各服务商、未见编码与边界行；校准参数多且时间窗有限，修改正确不等于隐藏测试一定涨分。不得据单一历史留出集反复择优后声称无偏提升。"),
        ]},
        {"title": "当前本地验证与测试产物", "blocks": [
            ("OOF证据", "CURRENT：本页数字来源于校验通过的 OOF 运行清单。" if oof_current else "STALE / 待重训：未取得与修复后代码和输入哈希一致的完整 OOF。此处不展示旧成绩作为当前成绩。"),
            ("测试证据", "CURRENT：测试清单与当前 OOF fingerprint 一致。测试没有真实标签，因此这里仅是预测文件诊断，不是正式得分。" if test_current else "STALE / 待重训：未取得与当前 OOF 同源、校验通过的测试提交；既有旧版 submission.csv 不能证明修复后的推理成功。"),
        ], "result_table": []},
        {"title": "消融对照与不确定性", "blocks": [
            ("基线与同口径消融", "提供原始单模型、原始融合、去尾部分类器、去漂移补偿等对照；另增加相同校准下的各单家族、逐家族剔除及六家族参照。家族对照全部不复用六家族 inner warm-start，重点比较成熟 OOT 折，不进行超参数优化。"),
            ("联合包裹重采样", "在每个服务商内按包裹联合抽取残差，以同一抽样同时计算均值偏差、准时率和严重率，保留损失之间的相关性。逐商罚分按官方公式求和。不是独立正态/二项近似。"),
            ("日块区间边界", "按日块重采样保留同一天内的共同冲击，但不保留跨日序列依赖；仅少数天时区间不稳定。置信区间只条件于已拟合预测，不覆盖模型重训练、调参选择或未来分布漂移的不确定性。"),
            ("运行状态", "CURRENT：已生成并校验消融/区间产物。" if data.get("ablation") else "PENDING：尚无通过来源校验的消融和置信区间结果。脚本可执行不代表实验已完成，禁止填入推测或旧版的区间。"),
        ]},
        {"title": "受限参考值，而非理论最优", "blocks": [
            ("固定分位策略参考", "max(Q90,Q97-24) 是当前模型给出的逐包裹策略。其平均承诺与真实均值之差，仅是这一固定策略的均值差参考，不能证明所有组约束策略都不可能更好。"),
            ("事后统一平移参考", "使用验证真值对每家服务商作统一平移，是限制在固定预测形状和逐商常数平移范围内的事后诊断。它不可用于实际无标签测试，亦不是全体策略的全局最优解。"),
            ("兼容字段", "为兼容历史消费者，*_lower_bound 和 oracle_shifted_T_min_A 字段保留；新增 reference_scope、is_global_lower_bound=false 等说明。新报告只把它们称为受限参考，不称理论下界。"),
            ("收敛含义", "实验台账只能检查数值恒等式和末次变化。不同模型实验的分数序列不是求解器收敛轨迹；当前审计不再将 converged=true 当作已最优、无漏洞或无改进空间的证明。"),
        ]},
        {"title": "交付门禁与后续工作", "blocks": [
            ("先修复再测量", "按锁定环境完整重训 OOF 和最终测试；核对同一版本 manifest；运行单元、边界与 E2E 测试；复算官方 A/B；生成同源图表和本报告；按官网模板填齐队伍信息并验收总页数和排版。"),
            ("统计优化尚未开展", "后续若获授权，可再研究短板服务商尾部识别、过度保守承诺、模型族成本收益与新时间窗稳健性。本轮只修复已定位问题，不给出未经实验支持的涨分幅度或获奖承诺。"),
            ("交付清单", "详见 docs/交付清单.md；AI 协作事实记录见 docs/AI协作记录.md。模板、签名、参赛人身份等由用户据实提供，助手不代填未知事实。"),
            ("当前总状态", state),
        ]},
    ]
    team = data.get("team_info", {})
    work_title = team.get("work_title", "履约有期——跨境包裹时效承诺预测与风险校准")
    team_name = team.get("team_name") or "待用户填写"
    member_count = team.get("member_count") or "待用户填写（1-4人）"
    roles = "；".join(team.get("member_roles", [])) or "待用户填写，不推断成员身份与分工"
    result_text = "STALE / 待重训。旧版本分数仅保留为历史记录，不作为本轮修复后的关键结果。"
    if oof_current:
        r = data["bounds"]["pooled_oof_achieved"]
        result_text = f"当前本地 pooled OOF：A={r['A']:.4f}，B={r['B']:.4f}；逐折结果见第5页，来源 bounds_audit.json 及 OOF manifest。不是官方测试分数。"
    pages[0] = {"title": "SHEIN AI 创新挑战赛 · 作品说明单", "blocks": [
        ("01 队伍与赛题", f"作品：{work_title}。队伍：{team_name}；成员人数：{member_count}。所选赛题：F4 包裹何时到？成员分工：{roles}。"),
        ("02 一句话概述", "用历史物流分位预测与分商风险校准，在准时和严重超时约束下给出包裹承诺时效。"),
        ("03 我们理解的业务问题", "订单流入时给出支付至签收总小时数。逐商准时率90%和严重超时率3%是计罚线；短板商不能由大商均值掩盖。优化严格版A，同时避免系统性虚高承诺。"),
        ("04 方法与技术路线", "历史因果特征与严格可得标签切分 → 六家族条件分位预测 → 分商分位融合 → 尾部风险分类与校准 → 官方评分、逐商审计和同源提交。Codex用于审查、修复与测试，不用AI文本代替实验。"),
        ("05 关键结果", result_text),
    ]}
    pages[1] = {"title": "作品说明单（续）", "blocks": [
        ("06 如何复现", "在项目根目录安装锁定依赖；python scripts/run_pipeline.py --stage all；python scripts/run_v5_ablation_and_ci.py --n-bootstrap 1000；python report/generate_figures.py；python report/generate_report.py。种子42。实际耗时和硬件以运行日志为准，未完成前不填估计值。成果为 outputs/submission.csv、report/F4_solution_report.pdf 与清单所绑定代码/日志。完整训练需要原始题包和足够内存/磁盘，GPU可选。"),
        ("07 给评委的一页看点", "核心是与业务罚分一致的概率预测和分服务商决策；重点证据为严格时间可得性、官方A/B复算、同校准家族消融与逐商短板。历史修复记录保留，未验证结果明确标记，报告只展示哈希一致的当前产物。"),
        ("08 局限与风险", "时间跨度短、长尾事件少、测试仓网/渠道分布可能变化。置信区间不覆盖模型选择和未来漂移；当前分位策略参考不是理论全局下界。队伍及投入信息尚待用户填写，最终提交前须人工核对。"),
        ("09 AI 工具与来源声明", "OpenAI Codex：本次项目审查、修复、验证与文档，12月8日续跑验收使用 gpt-6.2-astra，前期版本未核实。现有开源模型库按各自许可证使用，完整版本见依赖锁；数据来自官方 F4.zip，未引入外部训练数据。详见 docs/AI协作记录.md。本说明单沿用官网MD模板01-09结构；原模板与来源SHA256见 docs/official_templates。"),
    ]}
    if oof_current:
        bounds = data["bounds"]
        for name, row in bounds.get("splits", {}).items():
            pages[4]["result_table"].append([name, f"{row['achieved_A']:.4f}",
                f"{row['achieved_ME']:.4f}", f"{row['achieved_pen_on']:.4f}", f"{row['achieved_pen_sev']:.4f}"])
        row = bounds.get("pooled_oof_achieved", {})
        if row:
            pages[4]["result_table"].append(["pooled_oof"]+[f"{row[k]:.4f}" for k in ("A","ME","pen_ontime","pen_severe")])
    if test_current:
        d = data["test_diagnostics"]
        pages[4]["blocks"].append(("测试分布诊断", f"N={d['n_rows']:,}; mean={d['global']['mean']:.4f}h; min={d['global']['min']:.4f}h; max={d['global']['max']:.4f}h。不是正式测试分数。"))
    ablation_page = {"title": "真实消融对照结果", "blocks": [
        ("比较范围", "A0按CRPS选单模型，不是按A分选优。A系列从缓存重建；A6为实验复算，正式本地分以验证结果页的已保存预测为准。F系列使用相同校准，均不使用首折预热，重点比较最后一折；未据此调整提交模型。")],
        "result_headers": ["变体", "hold_sep12 A", "pooled A"], "result_table": []}
    ci_page = {"title": "验证区间与概率质量", "blocks": [
        ("区间解释", "以下是固定预测下的经验bootstrap百分位区间，不含重训练和调参选择的不确定性。不同服务商的罚分累加；小样本或少量日块的区间仍应谨慎解读。")],
        "result_headers": ["切分", "日块 A 的95%区间", "包裹 A 的95%区间"], "result_table": []}
    ab = data.get("ablation")
    if ab and oof_current:
        comparisons = {row["name"]: row.get("splits", {}) for row in ab.get("ablations", [])}
        base = next((v.get("pooled_oof", {}) for k,v in comparisons.items() if k.startswith("A0_best_single_")), {})
        raw = comparisons.get("A1_6fam_stack_raw", {}).get("pooled_oof", {})
        if "A" in base and "A" in raw:
            achieved = data["bounds"]["pooled_oof_achieved"]
            pages[2]["blocks"].append(("从基线到最终方案", f"在相同验证包裹上，按CRPS选出的单模型直接取分位数，A为{base['A']:.2f}；六模型融合后为{raw['A']:.2f}。融合改善了分布预测，但未直接对准逐商罚分。加入风险校准，最终落盘预测复算为{achieved['A']:.2f}。这是该时间窗的对照，不代表各项机制单独都有效。"))
    if ab:
        for row in ab.get("ablations", []):
            rs = row.get("splits", {})
            if "hold_sep12" in rs and "pooled_oof" in rs:
                label = row["name"].replace("_same_calibration", "").replace("v5_grandmaster", "full")
                ablation_page["result_table"].append([label, f"{rs['hold_sep12']['A']:.4f}", f"{rs['pooled_oof']['A']:.4f}"])
        for name, row in ab.get("bootstrap_95ci", {}).items():
            d = row["day_block_ci95"]["A"]; pkg = row["package_stratified_ci95"]["A"]
            ci_page["result_table"].append([name, f"[{d['ci95_lo']:.4f}, {d['ci95_hi']:.4f}]", f"[{pkg['ci95_lo']:.4f}, {pkg['ci95_hi']:.4f}]"])
        reps = sorted({x.get("n_boot",0) for x in ab.get("bootstrap_95ci",{}).values()})
        ci_page["blocks"].append(("重复次数", str(reps)+"；包裹联合抽样与日块抽样均使用种子42，完整样本数/天数见JSON。"))
    else:
        ablation_page["blocks"].append(("PENDING", "消融尚未完成或产物不匹配当前OOF，不能填入旧分数。"))
        ci_page["blocks"].append(("PENDING", "置信区间尚未完成或未通过来源校验，不能声称显著提升。"))
    probability = data.get("probability") if oof_current else None
    if probability:
        families = probability.get("families", {})
        ci_page["blocks"].append(("概率质量（CRPS近似 / 平均Pinball）", "；".join(
            f"{name}: {v['crps_trapz']:.4f} / {v['mean_pinball']:.4f}" for name,v in families.items())))
    pages[6:6] = [ablation_page, ci_page]
    if oof_current:
        pages[4]["figure_name"] = "fig1_validation_scores.png"
        pages[5]["figure_name"] = "fig2_model_probability.png"
        pages[8]["figure_name"] = "fig3_carrier_compliance.png"
    if test_current:
        pages[9]["figure_name"] = "fig4_test_diagnostics.png"
    return pages


def _write_tex(sections: list[dict], path: Path) -> None:
    """Export the same evidence-selected text, never an independently stale narrative."""
    def esc(text):
        replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}"}
        return "".join(replacements.get(c,c) for c in str(text))
    lines = [r"\documentclass[UTF8,a4paper,10pt]{ctexart}",
             r"\usepackage[margin=22mm]{geometry}", r"\begin{document}"]
    for index, section in enumerate(sections):
        if index:
            lines.append(r"\newpage")
        lines.append(r"\section*{"+esc(section["title"])+"}")
        for lead, body in section["blocks"]:
            lines.append(r"\paragraph{"+esc(lead)+"}"+esc(body))
        for row in section.get("result_table", []):
            lines.append(esc(" | ".join(row))+r"\\")
    lines.append(r"\end{document}")
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")


def team_information_complete(info: dict) -> bool:
    """Unknown identity fields cannot accidentally mark the submission ready."""
    def filled(value):
        return isinstance(value,str) and bool(value.strip()) and value.strip() not in {
            "待用户填写", "待填写", "待补充", "unknown", "UNKNOWN", "TBD"}
    count = info.get("member_count")
    roles = info.get("member_roles", [])
    return bool(filled(info.get("team_name")) and isinstance(count,int) and not isinstance(count,bool)
                and 1 <= count <= 4 and isinstance(roles,list) and len(roles)==count
                and all(filled(role) for role in roles))


def build_report(preview_dir: Path | None = None, official_form: Path | None = None) -> int:
    configure_fonts()
    data = load_real_data()
    sections = build_report_sections(data)
    from report.generate_figures import generate_figures
    generate_figures(data)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pages = []
    for index, section in enumerate(sections, start=1):
        page = PageCanvas(index, total_pages=len(sections))
        page.banner(section["title"], "修复后证据报告 | 非官方成绩 | 未完成材料明确标注", badge=data["status"])
        for lead, body in section["blocks"]:
            page.subsection(lead)
            page.paragraph(body, fontsize=9.0)
            page.y -= .012
        if section.get("result_table"):
            headers = section.get("result_headers", ["切分", "A", "ME", "准时罚分", "严重罚分"])
            widths = [3.8,1.4,1.4] if len(headers)==3 else [2.0,1.2,1.2,1.2,1.2]
            page.table(headers, section["result_table"], col_widths=widths, fontsize=7.4, row_h=.021)
        if section.get("figure_name"):
            page.figure(FIG_DIR / section["figure_name"], "图：仅使用当前清单校验通过的产物", max_h=.235)
        if page.y < .06:
            raise RuntimeError(f"Page {index} exceeds page bounds; y={page.y}")
        pages.append(page)
    tmp_pdf = PDF_PATH.with_suffix(".pending.pdf")
    with PdfPages(tmp_pdf) as pdf:
        for index, page in enumerate(pages, 1):
            pdf.savefig(page.fig)
            if preview_dir is not None:
                preview_dir.mkdir(parents=True, exist_ok=True)
                page.fig.savefig(preview_dir / f"page_{index:02d}.png", dpi=130)
            plt.close(page.fig)
    if official_form is not None:
        from pypdf import PdfReader, PdfWriter
        official = PdfReader(official_form)
        if len(official.pages) != 2:
            raise ValueError("Official work description form must contain exactly two pages")
        generated = PdfReader(tmp_pdf)
        writer = PdfWriter()
        for page in list(official.pages) + list(generated.pages)[2:]:
            writer.add_page(page)
        merged = PDF_PATH.with_suffix(".merged.pdf")
        with merged.open("wb") as fh:
            writer.write(fh)
        merged.replace(PDF_PATH)
        tmp_pdf.unlink()
    else:
        tmp_pdf.replace(PDF_PATH)
    _write_tex(sections, REPORT_DIR / "F4_solution_report.tex")
    team = data.get("team_info", {})
    team_complete = team_information_complete(team)
    status = {"artifact_state": data["status"], "pages": len(sections),
              "official_form": str(official_form) if official_form else "official_markdown_template_structure",
              "team_information_complete": team_complete,
              "submission_ready": bool(team_complete and data["status"] == "CURRENT" and data.get("ablation")),
              "warning": "Passing provenance checks is not official acceptance; visually review supplied form and final PDF."}
    (REPORT_DIR / "report_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2),encoding="utf-8")
    print(f"Built {PDF_PATH}: {data['status']}, {len(sections)} pages; official form={'provided PDF' if official_form else 'official MD structure; team fields pending unless filled'}")
    return len(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-dir", type=Path, default=None)
    parser.add_argument("--official-form", type=Path, default=None,
                        help="User-provided genuine two-page official form; never synthesize it")
    args = parser.parse_args()
    build_report(preview_dir=args.preview_dir, official_form=args.official_form)


if __name__ == "__main__":
    main()
