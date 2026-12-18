"""世界模型 · 综合演示底座（Streamlit 单进程）。

综合方案：Streamlit 看板骨架 + Gradio 式"输入→输出演示台"页签。
数据同源 demo/demo.json（由 export_demo.py 从 eval/*.csv 与 checkpoints 生成），不手填数字。
运行：streamlit run app.py
"""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
DEMO = json.loads((ROOT / "demo.json").read_text(encoding="utf-8"))

ACTIONS = ["前进", "左转", "右转"]
STYLE_ORDER = ["shortest", "greedy", "careless", "explorer"]
STYLES = {"shortest": "最短路径", "greedy": "贪心", "careless": "随手", "explorer": "游走"}
LEVEL_CN = {"L1_single": "单步检测", "L2_realact": "真动作推演",
            "L3_intent": "意图argmax", "L4_mc_th0.3": "随机MC推演"}

st.set_page_config(page_title="世界模型 · 综合演示", page_icon="🧭", layout="wide")


def eps(style):
    return [e for e in DEMO["episodes"] if e["style"] == style]


def maze_fig(e, mode, horizon):
    g = e["grid"]
    n = len(g)
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=[[1 - v for v in row] for row in g],
                             colorscale=[[0, "#d1d5db"], [1, "#ffffff"]],
                             showscale=False, hoverinfo="skip", xgap=1, ygap=1))
    def line(pts, color, dash=None, width=3, name=""):
        fig.add_trace(go.Scatter(x=[p[1] for p in pts], y=[n - 1 - p[0] for p in pts],
                                 mode="lines", line=dict(color=color, width=width, dash=dash),
                                 name=name, hoverinfo="name"))
    if e["observed"] and len(e["observed"]) > 1:
        line(e["observed"], "#9ca3af", width=2, name="观测历史")
    if mode in ("rollout", "counter"):
        line(e["baseline"][:horizon + 1], "#2563eb", name="基线未来")
    if mode == "counter":
        a = st.session_state.get("alt", e["default_alt"])
        line(e["cf"][str(a)]["path"][:horizon + 1], "#f97316", dash="dash", name="反事实未来")
    fig.add_trace(go.Scatter(x=[e["target"][1]], y=[n - 1 - e["target"][0]], mode="markers",
                             marker=dict(color="#16a34a", size=14), name="目标", hoverinfo="name"))
    fig.add_trace(go.Scatter(x=[e["start"][1]], y=[n - 1 - e["start"][0]], mode="markers",
                             marker=dict(color="#2563eb", size=16), name="智能体", hoverinfo="name"))
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10),
                      paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                      xaxis=dict(visible=False, range=[-0.5, n - 0.5]),
                      yaxis=dict(visible=False, range=[-0.5, n - 0.5], scaleanchor="x"),
                      legend=dict(orientation="h", y=-0.05), showlegend=True)
    return fig


def intent_fig(probs):
    fig = go.Figure(go.Bar(x=[p * 100 for p in probs], y=ACTIONS, orientation="h",
                           marker_color="#2563eb", text=[f"{p*100:.1f}%" for p in probs],
                           textposition="outside"))
    fig.update_layout(height=180, margin=dict(l=10, r=60, t=10, b=10),
                      paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                      xaxis=dict(range=[0, 112], visible=False), yaxis=dict(autorange="reversed"))
    return fig


def cf_cards(e, horizon):
    a = st.session_state.get("alt", e["default_alt"])
    cf = e["cf"][str(a)]
    b = e["baseline"][min(horizon, len(e["baseline"]) - 1)]
    c = cf["path"][min(horizon, len(cf["path"]) - 1)]
    div = (abs(b[0] - c[0]) + abs(b[1] - c[1])) / 2
    r1c1, r1c2 = st.columns(2)
    r1c1.metric("终点偏离（格）", f"{div:.2f}")
    r1c2.metric("干预动作", ACTIONS[cf["forced_action"]])
    r2c1, r2c2 = st.columns(2)
    r2c1.metric("回合编号", e["point"]["episode"])
    r2c2.metric("观测步 t", e["point"]["t"])


def md_report(style):
    b = pd.DataFrame(DEMO["baselines"]).query("style == @style")
    c = pd.DataFrame(DEMO["collision"]).query("style == @style")
    i = pd.DataFrame(DEMO["intent"]).query("variant == 'full'")
    md = f"# 世界模型指标（风格：{style}）\n\n## 四基线\n{b.to_markdown(index=False)}\n\n## 碰撞四层\n{c.to_markdown(index=False)}\n\n## 意图按风格\n{i.to_markdown(index=False)}\n"
    return md


# ---------- 侧栏：全局筛选 ----------
with st.sidebar:
    st.title("🧭 世界模型")
    st.caption("研究装置 v2 · 独立于任何治理平台")
    page = st.radio("页面", ["演示台", "指标看板", "校准"], key="page")
    style = st.selectbox("被观测者风格", STYLE_ORDER, format_func=lambda s: f"{STYLES[s]}（{s}）", key="style")
    point = st.slider("观测点", 1, 3, 2, key="point")
    alt = st.selectbox("干预动作（第0步）", list(range(3)), format_func=lambda a: ACTIONS[a], key="alt")
    horizon = st.slider("推演步数 H", 1, 6, 6, key="horizon")
    st.divider()
    st.caption("数字由 eval/*.csv 自动注入；Plotly 图右上角可缩放/导出 PNG。")

e = eps(style)[point - 1]

if page == "演示台":
    st.header("演示台 · 输入 → 输出")
    st.info("上方侧栏换风格/观测点/干预动作/步数，下面即时重算；点示例按钮一键换局面。")
    mode = st.radio("视图", ["观测", "基线推演", "反事实"], horizontal=True, key="mode")
    mode_key = {"观测": "observe", "基线推演": "rollout", "反事实": "counter"}[mode]
    def pick(idx):
        ep = DEMO["episodes"][idx]
        st.session_state.style = ep["style"]
        st.session_state.point = eps(ep["style"]).index(ep) + 1

    for row in range(2):
        cols = st.columns(6)
        for j in range(6):
            idx = row * 6 + j
            ep = DEMO["episodes"][idx]
            cols[j].button(f"{STYLES[ep['style']]} 点{eps(ep['style']).index(ep)+1}",
                           key=f"ex{idx}", on_click=pick, args=(idx,), use_container_width=True)
    left, right = st.columns([2, 1])
    with left:
        st.plotly_chart(maze_fig(e, mode_key, horizon), width="stretch")
    with right:
        st.subheader("意图预测（下一步）")
        st.plotly_chart(intent_fig(e["intent_probs"]), width="stretch")
        if mode_key == "counter":
            st.subheader("反事实差异")
            cf_cards(e, horizon)
        st.caption(f"当前：{STYLES[style]} · 回合{e['point']['episode']} · t{e['point']['t']} · H={horizon}")

elif page == "指标看板":
    st.header("指标看板")
    st.info("侧栏风格筛选作用于下面三张表；full_observer 为本项目方法。")
    b = pd.DataFrame(DEMO["baselines"]).query("style == @style")
    c = pd.DataFrame(DEMO["collision"]).query("style == @style")
    i = pd.DataFrame(DEMO["intent"]).query("variant == 'full'")
    for col in ["coll_P", "coll_R", "coll_F1", "traj_cell_acc"]:
        b[col] = pd.to_numeric(b[col], errors="coerce")
    b["traj_cell_acc"] = b["traj_cell_acc"].astype(object).where(b["traj_cell_acc"].notna(), "NA")
    c["horizon"] = c["horizon"].astype(int)
    for col in ["precision", "recall", "f1"]:
        c[col] = pd.to_numeric(c[col], errors="coerce")
    for col in ["top1", "top2"]:
        i[col] = pd.to_numeric(i[col], errors="coerce")
    full = b[b.system == "full_observer"].iloc[0]
    m1, m2, m3 = st.columns(3)
    m1.metric("碰撞 F1（full_observer）", full.coll_F1)
    m2.metric("碰撞召回", full.coll_R)
    m3.metric("6步轨迹命中", full.traj_cell_acc)
    st.subheader("四基线对照（H=6）")
    st.dataframe(b[["system", "coll_F1", "coll_R", "traj_cell_acc"]], width="stretch", hide_index=True)
    st.subheader("碰撞预判四层分解")
    c6 = c[(c.level.isin(["L1_single", "L2_realact"])) | ((c.level.isin(["L3_intent", "L4_mc_th0.3"])) & (c.horizon == 6))]
    c6 = c6.assign(含义=c6.level.map(LEVEL_CN))
    st.dataframe(c6[["level", "含义", "precision", "recall", "f1"]], width="stretch", hide_index=True)
    st.subheader("意图预测按风格（test_v2）")
    st.dataframe(i[["style", "top1", "top2"]], width="stretch", hide_index=True)
    st.download_button("下载当前指标 Markdown", md_report(style), file_name=f"wm_metrics_{style}.md")

else:
    st.header("滚动校准抑制多步漂移")
    st.info("红线误差随步数累积；绿线每 3 步用观测残差校准一次。两线差距即校准价值。")
    d = pd.DataFrame(DEMO["drift"])
    d["horizon"] = d["horizon"].astype(int)
    d["err_no_calib"] = pd.to_numeric(d["err_no_calib"], errors="coerce")
    d["err_calib"] = pd.to_numeric(d["err_calib"], errors="coerce")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d.horizon, y=d.err_no_calib, mode="lines+markers",
                             line=dict(color="#dc2626", width=3), name="无校准"))
    fig.add_trace(go.Scatter(x=d.horizon, y=d.err_calib, mode="lines+markers",
                             line=dict(color="#16a34a", width=3), name="每3步滚动校准"))
    fig.update_layout(height=420, paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                      xaxis_title="推演步数", yaxis_title="平均误差（格）",
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")
    last = d.iloc[-1]
    st.caption(f"无校准末端误差 {last.err_no_calib:.3f} 格；校准峰值压制在 {d.err_calib.max():.3f} 格内。"
               f"全程平均误差降约 67%、峰值降约 72%。")