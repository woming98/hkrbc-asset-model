"""
HKRBC Asset Model — Streamlit Dashboard
支持：持仓总览、ALM 久期分析、PCR 资本压测、ESG 投资收益投影、现金流投影
"""
import os
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── 路径处理（支持本地运行和 Streamlit Cloud 部署）────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from core.yield_curve import (
    YieldCurve, DEFAULT_HKD_CURVE, DEFAULT_USD_CURVE, KEY_TENORS
)
from core.portfolio   import Portfolio
from core.hkrbc_risk  import HKRBCRiskEngine
from core.cashflow    import CashFlowProjection
from esg_connector.loader import ESGLoader

# ════════════════════════════════════════════════════════════════════════
# 页面配置
# ════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="HKRBC Asset Model",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* 全局字体 */
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* 顶部标题栏 */
.hero-bar {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    color: white;
    padding: 1.2rem 2rem;
    border-radius: 0.5rem;
    margin-bottom: 1.2rem;
}
.hero-bar h1 { margin: 0; font-size: 1.6rem; font-weight: 700; letter-spacing: 0.02em; }
.hero-bar p  { margin: 0.2rem 0 0 0; font-size: 0.85rem; opacity: 0.75; }

/* KPI 卡片 */
.kpi-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-left: 4px solid #2563eb;
    border-radius: 0.4rem;
    padding: 0.8rem 1rem;
    text-align: center;
}
.kpi-card .label { font-size: 0.78rem; color: #64748b; font-weight: 600; text-transform: uppercase; }
.kpi-card .value { font-size: 1.5rem; font-weight: 700; color: #0f172a; }
.kpi-card .sub   { font-size: 0.75rem; color: #94a3b8; }

/* 风险资本卡片 */
.risk-card {
    background: #fff7ed;
    border: 1px solid #fed7aa;
    border-left: 4px solid #f97316;
    border-radius: 0.4rem;
    padding: 0.7rem 1rem;
    margin-bottom: 0.5rem;
}
.risk-card .rlabel { font-size: 0.8rem; color: #7c2d12; font-weight: 600; }
.risk-card .rvalue { font-size: 1.2rem; font-weight: 700; color: #c2410c; }

/* 警示框 */
.warn-box {
    background: #fffbeb;
    border-left: 4px solid #f59e0b;
    padding: 0.6rem 1rem;
    border-radius: 0.3rem;
    font-size: 0.85rem;
    color: #78350f;
    margin-bottom: 0.8rem;
}
</style>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════
# 侧边栏：参数设置
# ════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### ⚙️ Model Parameters")

    val_date = st.date_input(
        "Valuation Date",
        value=date(2024, 12, 31),
        help="估值基准日",
    )

    st.divider()
    st.markdown("**Yield Curve**")
    ir_shift = st.slider(
        "Parallel Shift (bp)", -300, 300, 0, step=10,
        help="对 HKD 和 USD 曲线同时施加平行位移",
    )
    show_curve = st.checkbox("Show Yield Curve", value=False)

    st.divider()
    st.markdown("**ALM Reference**")
    liab_duration = st.number_input(
        "Liability Duration (yr)", value=8.5, min_value=0.0, max_value=30.0, step=0.1,
        help="负债端修正久期（手动输入，用于计算 Duration Gap）",
    )
    liab_dv01_m = st.number_input(
        "Liability DV01 (M HKD / bp)", value=20.0, min_value=0.0, step=0.5,
        help="负债端每 bp 的市值变化，M HKD",
    )

    st.divider()
    st.markdown("**ESG Integration**")
    esg_path = st.text_input(
        "ESG CSV Path",
        value=str(ROOT.parent / "hkrbc-esg" / "output" / "esg_scenarios.csv"),
        help="指向 hkrbc-esg 项目的情景输出文件",
    )
    use_esg = st.checkbox("Load ESG Scenarios", value=False)

    st.divider()
    st.caption("Data: mock portfolio · Cap. 41R risk charges (approx.)")

# ════════════════════════════════════════════════════════════════════════
# 加载数据
# ════════════════════════════════════════════════════════════════════════
@st.cache_data(ttl=300)
def load_portfolio(val_date_str: str) -> Portfolio:
    val = date.fromisoformat(val_date_str)
    bonds_csv    = ROOT / "data" / "bonds.csv"
    equities_csv = ROOT / "data" / "equities.csv"
    cash_csv     = ROOT / "data" / "cash.csv"
    return Portfolio.from_csv(str(bonds_csv), str(equities_csv), str(cash_csv), val)


portfolio  = load_portfolio(val_date.isoformat())
hkd_curve  = DEFAULT_HKD_CURVE.shift(ir_shift)
usd_curve  = DEFAULT_USD_CURVE.shift(ir_shift)
risk_engine = HKRBCRiskEngine(portfolio)

# 基础统计
total_mv   = portfolio.total_mv_hkd(hkd_curve, usd_curve)
bond_mv    = sum(b.market_value_hkd(hkd_curve, usd_curve) for b in portfolio.bonds)
eq_mv      = sum(e.market_value_hkd() for e in portfolio.equities)
cash_mv    = sum(c.market_value_hkd() for c in portfolio.cash)
asset_dur  = portfolio.weighted_duration(hkd_curve, usd_curve)
total_dv01 = portfolio.total_dv01_hkd(hkd_curve, usd_curve)
dur_gap    = asset_dur - liab_duration

# ════════════════════════════════════════════════════════════════════════
# 顶部标题
# ════════════════════════════════════════════════════════════════════════
st.markdown(f"""
<div class="hero-bar">
  <h1>📊 HKRBC Asset Model</h1>
  <p>Hong Kong Risk-Based Capital · Asset Portfolio Analytics · Val Date: {val_date.strftime("%d %b %Y")}
     &nbsp;|&nbsp; Curve Shift: {ir_shift:+d} bp</p>
</div>
""", unsafe_allow_html=True)

# ── KPI 行 ────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.markdown(f"""<div class="kpi-card">
        <div class="label">Total AUM</div>
        <div class="value">HK${total_mv/1e6:.1f}M</div>
        <div class="sub">市值合计</div></div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class="kpi-card">
        <div class="label">Asset Duration</div>
        <div class="value">{asset_dur:.2f} yr</div>
        <div class="sub">加权修正久期</div></div>""", unsafe_allow_html=True)
with c3:
    gap_color = "#dc2626" if abs(dur_gap) > 1.0 else "#16a34a"
    st.markdown(f"""<div class="kpi-card">
        <div class="label">Duration Gap</div>
        <div class="value" style="color:{gap_color}">{dur_gap:+.2f} yr</div>
        <div class="sub">资产 − 负债</div></div>""", unsafe_allow_html=True)
with c4:
    st.markdown(f"""<div class="kpi-card">
        <div class="label">Total DV01</div>
        <div class="value">HK${total_dv01/1000:.1f}K</div>
        <div class="sub">每 bp 市值变化</div></div>""", unsafe_allow_html=True)
with c5:
    pcr_total = risk_engine.run(hkd_curve, usd_curve).get("Total Asset Risk Capital (M HKD)", 0)
    st.markdown(f"""<div class="kpi-card">
        <div class="label">PCR Asset Capital</div>
        <div class="value">HK${pcr_total:.1f}M</div>
        <div class="sub">资产端风险资本</div></div>""", unsafe_allow_html=True)

st.divider()

# ════════════════════════════════════════════════════════════════════════
# 四个 Tab
# ════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📋 Portfolio Overview",
    "📐 ALM Metrics",
    "⚠️ PCR Capital",
    "📈 Investment Return",
    "💰 Cash Flow Projection",
])

# ────────────────────────────────────────────────────────────────────────
# Tab 1: 持仓总览
# ────────────────────────────────────────────────────────────────────────
with tab1:
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.subheader("资产配置")
        breakdown = portfolio.mv_breakdown(hkd_curve, usd_curve)
        df_alloc = pd.DataFrame(
            {"类型": list(breakdown.keys()), "市值 (M HKD)": list(breakdown.values())}
        )
        fig_pie = px.pie(
            df_alloc, values="市值 (M HKD)", names="类型",
            color_discrete_sequence=["#2563eb", "#16a34a", "#f59e0b", "#94a3b8"],
            hole=0.4,
        )
        fig_pie.update_layout(
            margin=dict(l=0, r=0, t=20, b=0), height=280,
            legend=dict(orientation="h", y=-0.1),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

        st.subheader("评级分布（债券市值）")
        by_rating = portfolio.mv_by_rating(hkd_curve, usd_curve)
        rating_order = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-",
                        "BBB+", "BBB", "BBB-", "BB", "B", "NR"]
        sorted_r = {r: by_rating[r] for r in rating_order if r in by_rating}
        fig_bar_r = px.bar(
            x=list(sorted_r.keys()), y=list(sorted_r.values()),
            labels={"x": "Rating", "y": "M HKD"},
            color=list(sorted_r.values()),
            color_continuous_scale="Blues",
        )
        fig_bar_r.update_layout(
            height=220, margin=dict(l=0, r=0, t=10, b=0),
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_bar_r, use_container_width=True)

    with col_right:
        st.subheader("货币分布")
        by_ccy = portfolio.mv_by_currency(hkd_curve, usd_curve)
        fig_ccy = px.bar(
            x=list(by_ccy.keys()), y=list(by_ccy.values()),
            labels={"x": "Currency", "y": "M HKD"},
            color_discrete_sequence=["#2563eb"],
        )
        fig_ccy.update_layout(height=220, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig_ccy, use_container_width=True)

        st.subheader("会计分类（账面价值）")
        acctg = {}
        for b in portfolio.bonds:
            acctg[b.accounting_type] = acctg.get(b.accounting_type, 0.0) + b.face_value * b._fx_rate / 1e6
        fig_acctg = px.pie(
            names=list(acctg.keys()), values=list(acctg.values()),
            color_discrete_sequence=["#1d4ed8", "#0891b2", "#7c3aed"],
            hole=0.35,
        )
        fig_acctg.update_layout(height=220, margin=dict(l=0, r=0, t=10, b=0),
                                 legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig_acctg, use_container_width=True)

    # 债券明细表
    st.subheader("债券持仓明细")
    bonds_df = portfolio.bonds_df(hkd_curve, usd_curve)
    st.dataframe(bonds_df, use_container_width=True, height=360)

    col_eq, col_cash = st.columns(2, gap="medium")
    with col_eq:
        st.subheader("股票 / REITs")
        st.dataframe(portfolio.equities_df(), use_container_width=True)
    with col_cash:
        st.subheader("现金 / 货币市场")
        st.dataframe(portfolio.cash_df(), use_container_width=True)

    # 收益率曲线可视化（可选）
    if show_curve:
        st.subheader("Yield Curve")
        tenors = KEY_TENORS
        fig_curve = go.Figure()
        fig_curve.add_trace(go.Scatter(
            x=tenors, y=[hkd_curve.rate_at(t) * 100 for t in tenors],
            name="HKD", line=dict(color="#2563eb", width=2),
        ))
        fig_curve.add_trace(go.Scatter(
            x=tenors, y=[usd_curve.rate_at(t) * 100 for t in tenors],
            name="USD", line=dict(color="#16a34a", width=2, dash="dash"),
        ))
        fig_curve.update_layout(
            xaxis_title="Tenor (yr)", yaxis_title="Rate (%)",
            height=280, margin=dict(l=0, r=0, t=10, b=0),
        )
        st.plotly_chart(fig_curve, use_container_width=True)

# ────────────────────────────────────────────────────────────────────────
# Tab 2: ALM Metrics
# ────────────────────────────────────────────────────────────────────────
with tab2:
    st.subheader("📐 Duration Gap & KRD Profile")

    # ── Duration Gap 仪表盘 ────────────────────────────────────────────
    c_d1, c_d2, c_d3, c_d4 = st.columns(4)
    with c_d1:
        st.metric("Asset Duration (yr)", f"{asset_dur:.2f}")
    with c_d2:
        st.metric("Liability Duration (yr)", f"{liab_duration:.2f}")
    with c_d3:
        st.metric("Duration Gap (yr)", f"{dur_gap:+.2f}",
                  delta=f"{'⚠️ 超限' if abs(dur_gap) > 1.0 else '✅ 可接受'}",
                  delta_color="off")
    with c_d4:
        cs01 = portfolio.total_cs01_hkd(hkd_curve, usd_curve)
        st.metric("Total CS01 (HKD)", f"{cs01/1000:.0f}K")

    if abs(dur_gap) > 1.0:
        st.markdown(
            f'<div class="warn-box">⚠️ Duration Gap = {dur_gap:+.2f} yr 超过 ±1yr 阈值，'
            f'建议 ALCO 审议再平衡方案。</div>',
            unsafe_allow_html=True,
        )

    # ── KRD Profile ───────────────────────────────────────────────────
    st.subheader("Key Rate Duration Profile（DV01 分解，HKD）")
    krd_data = portfolio.krd_profile_hkd(hkd_curve, usd_curve)
    df_krd = pd.DataFrame({
        "Tenor (yr)": [str(t) for t in krd_data.keys()],
        "DV01 (HKD)": list(krd_data.values()),
    })
    fig_krd = go.Figure(go.Bar(
        x=df_krd["Tenor (yr)"],
        y=df_krd["DV01 (HKD)"],
        marker_color=["#2563eb" if v >= 0 else "#dc2626" for v in df_krd["DV01 (HKD)"]],
        text=[f"{v/1000:.1f}K" for v in df_krd["DV01 (HKD)"]],
        textposition="outside",
    ))
    fig_krd.update_layout(
        xaxis_title="Key Rate Tenor (yr)", yaxis_title="DV01 (HKD)",
        height=320, margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig_krd, use_container_width=True)

    # ── 利率压力测试（债券组合 MV vs 利率位移）────────────────────────
    st.subheader("利率平行冲击：债券组合市值变化")
    ir_detail = risk_engine.ir_stress_detail(hkd_curve, usd_curve)
    shifts = [-200, -100, -50, 0, 50, 100, 150, 200, 300]
    mv_vals = [ir_detail.get(f"{s:+d}bp", ir_detail.get("Base MV", 0)) for s in shifts]
    base_idx = shifts.index(0)
    fig_ir = go.Figure()
    fig_ir.add_trace(go.Scatter(
        x=[f"{s:+d}bp" for s in shifts],
        y=mv_vals,
        mode="lines+markers",
        line=dict(color="#2563eb", width=2.5),
        marker=dict(size=8, color=["#dc2626" if v < mv_vals[base_idx] else "#2563eb" for v in mv_vals]),
        text=[f"HK${v:.1f}M" for v in mv_vals],
        textposition="top center",
    ))
    fig_ir.add_hline(y=mv_vals[base_idx], line_dash="dot", line_color="#94a3b8",
                     annotation_text="Base", annotation_position="right")
    fig_ir.update_layout(
        xaxis_title="IR Shock", yaxis_title="Bond Portfolio MV (M HKD)",
        height=300, margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig_ir, use_container_width=True)

    # ── DV01 by Duration Bucket ───────────────────────────────────────
    st.subheader("逐只债券：修正久期 vs 市值")
    bonds_data = []
    for b in portfolio.bonds:
        mv = b.market_value_hkd(hkd_curve, usd_curve)
        md = b.modified_duration(hkd_curve, usd_curve)
        bonds_data.append({
            "Name": b.name[:30],
            "Rating": b.rating_sp,
            "MV (M HKD)": mv / 1e6,
            "Mod Duration (yr)": md,
        })
    df_scatter = pd.DataFrame(bonds_data)
    fig_scatter = px.scatter(
        df_scatter, x="Mod Duration (yr)", y="MV (M HKD)",
        color="Rating", size="MV (M HKD)", hover_name="Name",
        color_discrete_sequence=px.colors.qualitative.Set2,
        size_max=40,
    )
    fig_scatter.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig_scatter, use_container_width=True)

# ────────────────────────────────────────────────────────────────────────
# Tab 3: PCR Capital
# ────────────────────────────────────────────────────────────────────────
with tab3:
    st.subheader("⚠️ HKRBC PCR 资产端风险资本（Cap. 41R Schedule 7）")
    st.markdown(
        '<div class="warn-box">📌 以下风险系数为近似值，正式提交前须核对 Cap. 41R 官方附表。'
        '相关系数矩阵采用简化平方和处理。</div>',
        unsafe_allow_html=True,
    )

    risk_result = risk_engine.run(hkd_curve, usd_curve)

    # 显示各子模块
    modules = [
        ("利率风险", "IR Risk (M HKD)", "#2563eb"),
        ("信用利差风险", "Credit Spread Risk (M HKD)", "#7c3aed"),
        ("股票风险", "Equity Risk (M HKD)", "#16a34a"),
        ("货币风险", "FX Risk (M HKD)", "#f59e0b"),
        ("交易对手违约风险", "Counterparty Default (M HKD)", "#dc2626"),
    ]

    cols = st.columns(len(modules))
    for col, (label, key, color) in zip(cols, modules):
        val = risk_result.get(key, 0)
        col.markdown(f"""<div class="risk-card">
            <div class="rlabel">{label}</div>
            <div class="rvalue" style="color:{color}">HK${val:.2f}M</div>
        </div>""", unsafe_allow_html=True)

    total_capital = risk_result.get("Total Asset Risk Capital (M HKD)", 0)
    capital_ratio = total_capital / (total_mv / 1e6) * 100 if total_mv > 0 else 0
    st.markdown(f"""
    <div style="background:#0f172a;color:white;padding:1rem 1.5rem;border-radius:0.5rem;
                margin:0.8rem 0;display:flex;justify-content:space-between;align-items:center;">
        <span style="font-size:1rem;font-weight:600;">Total Asset Risk Capital（多元化后）</span>
        <span style="font-size:1.6rem;font-weight:800;color:#fbbf24;">HK${total_capital:.2f}M</span>
        <span style="font-size:0.9rem;color:#94a3b8;">占 AUM {capital_ratio:.1f}%</span>
    </div>
    """, unsafe_allow_html=True)

    # Waterfall 图
    st.subheader("风险资本构成（Waterfall）")
    labels   = ["IR Risk", "Credit Spread", "Equity Risk", "FX Risk", "Counterparty"]
    values   = [
        risk_result["IR Risk (M HKD)"],
        risk_result["Credit Spread Risk (M HKD)"],
        risk_result["Equity Risk (M HKD)"],
        risk_result["FX Risk (M HKD)"],
        risk_result["Counterparty Default (M HKD)"],
    ]
    colors = ["#2563eb", "#7c3aed", "#16a34a", "#f59e0b", "#dc2626"]
    fig_wf = go.Figure(go.Bar(
        x=labels, y=values,
        marker_color=colors,
        text=[f"{v:.2f}M" for v in values],
        textposition="outside",
    ))
    fig_wf.update_layout(
        yaxis_title="Risk Capital (M HKD)", height=300,
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig_wf, use_container_width=True)

    # 信用利差资本 by rating
    col_cs, col_cpd = st.columns(2, gap="medium")
    with col_cs:
        st.subheader("信用利差资本 by Rating")
        cs_by_r = risk_engine.cs_risk_by_rating(hkd_curve, usd_curve)
        df_csr = pd.DataFrame(
            {"Rating": list(cs_by_r.keys()), "Capital (M HKD)": list(cs_by_r.values())}
        ).sort_values("Capital (M HKD)", ascending=False)
        fig_csr = px.bar(
            df_csr, x="Rating", y="Capital (M HKD)",
            color="Capital (M HKD)", color_continuous_scale="Purples",
        )
        fig_csr.update_layout(height=250, margin=dict(l=0, r=0, t=10, b=0),
                               coloraxis_showscale=False)
        st.plotly_chart(fig_csr, use_container_width=True)

    with col_cpd:
        st.subheader("交易对手违约风险明细")
        cpd_rows = risk_engine.counterparty_detail(hkd_curve, usd_curve)
        df_cpd = pd.DataFrame(cpd_rows).sort_values("Capital (K HKD)", ascending=False)
        st.dataframe(df_cpd, use_container_width=True, height=250)

# ────────────────────────────────────────────────────────────────────────
# Tab 4: Investment Return（ESG 投资收益投影）
# ────────────────────────────────────────────────────────────────────────
with tab4:
    st.subheader("📈 Investment Return Projection（基于 ESG 情景）")

    esg = ESGLoader(esg_path)
    loaded = use_esg and esg.load()

    if not use_esg:
        st.info("请在左侧勾选 **Load ESG Scenarios**，并确认 ESG CSV 路径指向 hkrbc-esg/output/esg_scenarios.csv。")
    elif not loaded:
        st.warning(f"无法加载 ESG 文件：`{esg_path}`\n\n请先在 hkrbc-esg 项目运行 `python examples/run_esg.py` 生成情景文件。")
    else:
        st.success(f"✅ 已加载 {esg.n_scenarios} 条情景 · {len(esg.time_grid)} 个时间点")

        # ── 利率路径分位数图 ───────────────────────────────────────────
        st.subheader("短期利率路径分位数（Q-measure）")
        q_rates = esg.rate_quantiles()
        time_grid = esg.time_grid
        if q_rates:
            fig_rates = go.Figure()
            colors_q = {0.05: "#bfdbfe", 0.25: "#60a5fa", 0.50: "#2563eb", 0.75: "#60a5fa", 0.95: "#bfdbfe"}
            names_q  = {0.05: "P5",     0.25: "P25",    0.50: "P50 (Median)", 0.75: "P75", 0.95: "P95"}
            for q, vals in sorted(q_rates.items()):
                fig_rates.add_trace(go.Scatter(
                    x=time_grid, y=vals * 100,
                    mode="lines",
                    name=names_q[q],
                    line=dict(
                        color=colors_q[q],
                        width=3 if q == 0.50 else 1.5,
                        dash="solid" if q == 0.50 else "dot",
                    ),
                    fill="tonexty" if q in (0.25, 0.75) else None,
                    fillcolor="rgba(37,99,235,0.08)",
                ))
            fig_rates.update_layout(
                xaxis_title="Time (yr)", yaxis_title="Short Rate (%)",
                height=300, margin=dict(l=0, r=0, t=10, b=0),
            )
            st.plotly_chart(fig_rates, use_container_width=True)

        # ── 组合 Earned Rate 投影 ──────────────────────────────────────
        st.subheader("组合 Earned Rate 投影（随机模拟）")

        bond_w  = bond_mv  / total_mv if total_mv > 0 else 0.72
        eq_w    = eq_mv    / total_mv if total_mv > 0 else 0.12
        cash_w  = cash_mv  / total_mv if total_mv > 0 else 0.16

        # 估算组合平均信用利差
        avg_cs = 0.0
        total_b_mv = sum(b.market_value_hkd(hkd_curve, usd_curve) for b in portfolio.bonds)
        if total_b_mv > 0:
            avg_cs = sum(
                b._zspread() * b.market_value_hkd(hkd_curve, usd_curve)
                for b in portfolio.bonds
            ) / total_b_mv

        earned_stats = esg.earned_rate_stats(
            bond_weight=bond_w, equity_weight=eq_w,
            cash_weight=cash_w, credit_spread=avg_cs,
        )
        if earned_stats:
            t_grid = earned_stats["time_yr"]
            fig_er = go.Figure()
            er_colors = {
                "P5": "#bfdbfe", "P25": "#60a5fa",
                "P50": "#2563eb", "P75": "#60a5fa", "P95": "#bfdbfe",
            }
            for key in ["P5", "P25", "P50", "P75", "P95"]:
                vals = earned_stats.get(key, [])
                if len(vals) == 0:
                    continue
                fig_er.add_trace(go.Scatter(
                    x=t_grid, y=vals * 100,
                    mode="lines",
                    name=key,
                    line=dict(
                        color=er_colors[key],
                        width=3 if key == "P50" else 1.5,
                        dash="solid" if key == "P50" else "dot",
                    ),
                    fill="tonexty" if key in ("P25", "P75") else None,
                    fillcolor="rgba(37,99,235,0.07)",
                ))
            fig_er.update_layout(
                xaxis_title="Time (yr)", yaxis_title="Earned Rate (%)",
                height=300, margin=dict(l=0, r=0, t=10, b=0),
            )
            st.plotly_chart(fig_er, use_container_width=True)

            # 统计摘要
            p50 = earned_stats.get("P50", np.array([]))
            if len(p50) > 0:
                c1, c2, c3 = st.columns(3)
                c1.metric("1yr Earned Rate (P50)", f"{p50[min(11, len(p50)-1)]*100:.2f}%")
                c2.metric("5yr Avg Earned Rate (P50)", f"{np.mean(p50[:min(60, len(p50))])*100:.2f}%")
                c3.metric("10yr Avg Earned Rate (P50)", f"{np.mean(p50[:min(120, len(p50))])*100:.2f}%")

        # 组合权重说明
        with st.expander("📌 Earned Rate 计算假设"):
            st.markdown(f"""
| 参数 | 值 |
|------|----|
| 债券权重 | {bond_w*100:.1f}% |
| 股票权重 | {eq_w*100:.1f}% |
| 现金权重 | {cash_w*100:.1f}% |
| 组合平均信用利差 | {avg_cs*100:.2f}% |
| 公式 | `earned = bond_w × (rfr + cs) + eq_w × eq_return + cash_w × rfr` |

*注：earned rate 为简化估算，实际实现须考虑 HTM 摊余成本、FVOCI 浮动、资产滚动再投资等因素。*
            """)

# ────────────────────────────────────────────────────────────────────────
# Tab 5: Cash Flow Projection
# ────────────────────────────────────────────────────────────────────────
with tab5:
    st.subheader("💰 Asset Cash Flow Projection（资产现金流时间轴）")

    cfp = CashFlowProjection(
        bonds=portfolio.bonds,
        equities=portfolio.equities,
        cash_pos=portfolio.cash,
        valuation_date=val_date,
    )

    # ── 用户输入负债现金流（可选）────────────────────────────────────
    with st.expander("📌 输入负债现金流（可选，用于错配分析）", expanded=False):
        st.markdown(
            "逐年输入预期负债现金流出（保单赔付 + 满期 + 退保），单位 M HKD。"
            "留空则跳过错配分析。"
        )
        liab_input_str = st.text_area(
            "格式：year:amount，每行一条，例如：\n2026:15\n2027:20\n2028:18",
            height=120,
            placeholder="2026:15\n2027:20\n2028:18",
        )
        liab_cf: dict = {}
        if liab_input_str.strip():
            for line in liab_input_str.strip().splitlines():
                try:
                    yr_s, amt_s = line.split(":")
                    liab_cf[int(yr_s.strip())] = float(amt_s.strip()) * 1e6
                except ValueError:
                    pass

    # ── 年度现金流汇总 ────────────────────────────────────────────────
    summary_df = cfp.annual_summary(hkd_curve, usd_curve, liab_cf or None)

    if summary_df.empty:
        st.warning("无法生成现金流投影，请检查持仓数据。")
    else:
        # ── 堆叠柱图：各类现金流来源 ──────────────────────────────────
        st.subheader("年度资产现金流构成（M HKD）")
        cf_cols = ["Coupon", "Principal", "Dividend", "Cash Income"]
        cf_colors = {
            "Coupon":       "#2563eb",
            "Principal":    "#7c3aed",
            "Dividend":     "#16a34a",
            "Cash Income":  "#f59e0b",
        }
        fig_cf = go.Figure()
        for col in cf_cols:
            if col in summary_df.columns:
                fig_cf.add_trace(go.Bar(
                    name=col,
                    x=summary_df["Year"].astype(str),
                    y=summary_df[col],
                    marker_color=cf_colors[col],
                ))
        # 叠加负债现金流折线（若有）
        if "Liability CF" in summary_df.columns:
            fig_cf.add_trace(go.Scatter(
                name="Liability CF",
                x=summary_df["Year"].astype(str),
                y=summary_df["Liability CF"],
                mode="lines+markers",
                line=dict(color="#dc2626", width=2.5, dash="dot"),
                marker=dict(size=7),
            ))
        fig_cf.update_layout(
            barmode="stack",
            xaxis_title="Year", yaxis_title="Cash Flow (M HKD)",
            height=360, margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(orientation="h", y=-0.18),
        )
        st.plotly_chart(fig_cf, use_container_width=True)

        # ── 现金流错配（若有负债数据）────────────────────────────────
        if "CF Gap" in summary_df.columns:
            st.subheader("现金流错配分析（Asset CF − Liability CF）")
            fig_gap = go.Figure(go.Bar(
                x=summary_df["Year"].astype(str),
                y=summary_df["CF Gap"],
                marker_color=[
                    "#16a34a" if v >= 0 else "#dc2626"
                    for v in summary_df["CF Gap"]
                ],
                text=[f"{v:+.1f}M" for v in summary_df["CF Gap"]],
                textposition="outside",
            ))
            fig_gap.add_hline(y=0, line_color="#64748b", line_dash="dot")
            fig_gap.update_layout(
                xaxis_title="Year", yaxis_title="Gap (M HKD)",
                height=280, margin=dict(l=0, r=0, t=10, b=0),
            )
            st.plotly_chart(fig_gap, use_container_width=True)
            st.markdown(
                '<div class="warn-box">📌 正值 = 当年资产流入 > 负债流出（再投资风险）；'
                '负值 = 资产流入不足（流动性风险）。</div>',
                unsafe_allow_html=True,
            )

        # ── 数值汇总表 ────────────────────────────────────────────────
        st.subheader("年度现金流明细表（M HKD）")
        st.dataframe(summary_df.set_index("Year"), use_container_width=True)

        # ── Maturity Ladder ───────────────────────────────────────────
        st.subheader("债券到期分布（Maturity Ladder）")
        ladder_df = cfp.maturity_ladder(hkd_curve, usd_curve)
        col_lad, col_lad2 = st.columns([2, 1], gap="medium")
        with col_lad:
            fig_lad = px.bar(
                ladder_df, x="Year", y="Principal (M HKD)",
                text="% of Total",
                color="Principal (M HKD)",
                color_continuous_scale="Blues",
            )
            fig_lad.update_traces(texttemplate="%{text}%", textposition="outside")
            fig_lad.update_layout(
                height=280, margin=dict(l=0, r=0, t=10, b=0),
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig_lad, use_container_width=True)
        with col_lad2:
            st.dataframe(ladder_df, use_container_width=True)

        # ── 凸度汇总（与 Tab 2 呼应）────────────────────────────────
        st.subheader("债券凸度分布（Convexity）")
        convexity_data = []
        for b in portfolio.bonds:
            convexity_data.append({
                "Name":           b.name[:30],
                "Mod Dur (yr)":   round(b.modified_duration(hkd_curve, usd_curve), 2),
                "Convexity (yr²)": round(b.convexity(hkd_curve, usd_curve), 2),
                "MV (M HKD)":     round(b.market_value_hkd(hkd_curve, usd_curve) / 1e6, 2),
                "Rating":         b.rating_sp,
            })
        df_conv = pd.DataFrame(convexity_data)
        fig_conv = px.scatter(
            df_conv, x="Mod Dur (yr)", y="Convexity (yr²)",
            size="MV (M HKD)", color="Rating",
            hover_name="Name",
            color_discrete_sequence=px.colors.qualitative.Set2,
            size_max=35,
        )
        fig_conv.add_hline(y=0, line_dash="dot", line_color="#94a3b8",
                           annotation_text="负凸度区域（负债端典型）")
        fig_conv.update_layout(
            height=300, margin=dict(l=0, r=0, t=10, b=0),
        )
        st.plotly_chart(fig_conv, use_container_width=True)
        st.caption(
            "💡 资产端债券均为正凸度（曲线上方），而含退保期权的保险负债通常呈负凸度——"
            "即使 Duration Match，大幅利率变动时仍会出现 Gap 扩大。"
        )
