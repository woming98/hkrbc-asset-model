"""
HKRBC PCR 资产端风险资本计算
依据：Cap. 41R Insurance (Valuation and Capital) Rules，Schedule 7
涵盖：
  1. 利率风险（Interest Rate Risk）
  2. 信用利差风险（Credit Spread Risk）
  3. 股票风险（Equity Risk）
  4. 房地产风险（Property Risk）
  5. 货币风险（Currency Risk）
  6. 交易对手违约风险（Counterparty Default Risk）

注意：本模型中的风险系数为近似值，正式使用前须核对 Cap. 41R 官方附表。
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List
import numpy as np

from .portfolio  import Portfolio
from .yield_curve import YieldCurve, DEFAULT_HKD_CURVE, DEFAULT_USD_CURVE


# ══════════════════════════════════════════════════════════════════════════
# 1. 利率风险冲击（平行位移，单位 bp）
# ══════════════════════════════════════════════════════════════════════════
IR_SHOCK_UP_BP   = 200.0   # 上行冲击
IR_SHOCK_DOWN_BP = -100.0  # 下行冲击


# ══════════════════════════════════════════════════════════════════════════
# 2. 信用利差风险：评级 → 冲击幅度（bp）
# 参考：HKRBC Schedule 7 Part 3（近似）
# ══════════════════════════════════════════════════════════════════════════
_SPREAD_SHOCK_BP: Dict[str, float] = {
    "AAA":  70,  "AA+":  80,  "AA":   90,  "AA-": 100,
    "A+":  110,  "A":   130,  "A-":  150,
    "BBB+": 180, "BBB": 220,  "BBB-": 270,
    "BB+":  330, "BB":  400,  "BB-":  470,
    "B+":   550, "B":   650,
    "CCC":  1100, "NR":  220,
}


def _spread_shock(rating: str) -> float:
    """返回评级对应的信用利差冲击（bp）。"""
    return _SPREAD_SHOCK_BP.get(rating, 220.0)


# ══════════════════════════════════════════════════════════════════════════
# 3. 货币风险冲击（非 HKD 头寸，双向冲击取最大）
# ══════════════════════════════════════════════════════════════════════════
_FX_SHOCK: Dict[str, float] = {
    "HKD": 0.000,  # 本币，无风险
    "USD": 0.005,  # 联系汇率，极低
    "CNY": 0.050,
    "EUR": 0.125,
    "GBP": 0.125,
    "JPY": 0.125,
    "MOP": 0.005,
}


# ══════════════════════════════════════════════════════════════════════════
# 4. 交易对手违约风险参数（评级 → PD × LGD，年化，近似）
# ══════════════════════════════════════════════════════════════════════════
_COUNTERPARTY_FACTOR: Dict[str, float] = {
    "AAA":  0.0001 * 0.45,
    "AA":   0.0003 * 0.45,
    "A":    0.0008 * 0.45,
    "BBB":  0.0025 * 0.50,
    "BB":   0.0100 * 0.55,
    "B":    0.0300 * 0.65,
    "CCC":  0.1000 * 0.75,
    "NR":   0.0025 * 0.50,
}


def _counterparty_factor(rating: str) -> float:
    # 对含 +/- 的评级做降级处理（取主评级）
    base = rating.replace("+", "").replace("-", "")
    # 先尝试带符号，再尝试主评级
    return _COUNTERPARTY_FACTOR.get(rating, _COUNTERPARTY_FACTOR.get(base, 0.00125))


# ══════════════════════════════════════════════════════════════════════════
# 主引擎
# ══════════════════════════════════════════════════════════════════════════
@dataclass
class HKRBCRiskEngine:
    portfolio: Portfolio

    def run(
        self,
        hkd_curve: YieldCurve = DEFAULT_HKD_CURVE,
        usd_curve: YieldCurve = DEFAULT_USD_CURVE,
    ) -> Dict[str, float]:
        """
        计算所有资产端 PCR 风险资本（HKD，M）。
        返回各子模块数值及汇总。
        """
        ir    = self.interest_rate_risk(hkd_curve, usd_curve)
        cs    = self.credit_spread_risk(hkd_curve, usd_curve)
        eq    = self.equity_risk()
        fx    = self.currency_risk(hkd_curve, usd_curve)
        cpd   = self.counterparty_default_risk(hkd_curve, usd_curve)

        # 简化聚合：各模块平方和开根（HKRBC 规定部分模块有相关系数）
        # 正式模型需用 Schedule 7 相关系数矩阵
        diversified = float(np.sqrt(ir**2 + cs**2 + eq**2 + fx**2)) + cpd

        return {
            "IR Risk (M HKD)":          round(ir   / 1e6, 3),
            "Credit Spread Risk (M HKD)": round(cs / 1e6, 3),
            "Equity Risk (M HKD)":      round(eq   / 1e6, 3),
            "FX Risk (M HKD)":          round(fx   / 1e6, 3),
            "Counterparty Default (M HKD)": round(cpd / 1e6, 3),
            "Total Asset Risk Capital (M HKD)": round(diversified / 1e6, 3),
        }

    # ── 1. 利率风险 ────────────────────────────────────────────────────────
    def interest_rate_risk(
        self, hkd_curve: YieldCurve, usd_curve: YieldCurve
    ) -> float:
        """
        对组合所有债券分别施加 +200bp / -100bp 平行冲击，
        取两个方向损失的最大值作为资本需求。
        """
        base_mv = sum(b.market_value_hkd(hkd_curve, usd_curve) for b in self.portfolio.bonds)

        # 上行冲击
        up_mv = sum(
            b.market_value_hkd(hkd_curve.shift(IR_SHOCK_UP_BP), usd_curve.shift(IR_SHOCK_UP_BP))
            for b in self.portfolio.bonds
        )
        loss_up = max(base_mv - up_mv, 0.0)

        # 下行冲击
        dn_mv = sum(
            b.market_value_hkd(hkd_curve.shift(IR_SHOCK_DOWN_BP), usd_curve.shift(IR_SHOCK_DOWN_BP))
            for b in self.portfolio.bonds
        )
        loss_dn = max(base_mv - dn_mv, 0.0)

        return max(loss_up, loss_dn)

    def ir_stress_detail(
        self, hkd_curve: YieldCurve, usd_curve: YieldCurve
    ) -> Dict[str, float]:
        """逐 scenario 的债券组合市值变化。"""
        base = sum(b.market_value_hkd(hkd_curve, usd_curve) for b in self.portfolio.bonds)
        result = {"Base MV": base / 1e6}
        for shift in [-200, -100, -50, 0, 50, 100, 150, 200, 300]:
            mv = sum(
                b.market_value_hkd(hkd_curve.shift(shift), usd_curve.shift(shift))
                for b in self.portfolio.bonds
            )
            result[f"{shift:+d}bp"] = mv / 1e6
        return result

    # ── 2. 信用利差风险 ───────────────────────────────────────────────────
    def credit_spread_risk(
        self, hkd_curve: YieldCurve, usd_curve: YieldCurve
    ) -> float:
        """
        资本 = Σ_bonds (MV × Modified Duration × Spread Shock × 0.0001)
        政府债 / AAA 债 利差冲击更小。
        """
        total = 0.0
        for b in self.portfolio.bonds:
            if b.bond_type.upper() in ("GOV", "GOVERNMENT", "SOVEREIGN"):
                shock_bp = 20.0   # 主权债信用利差冲击极小
            else:
                shock_bp = _spread_shock(b.rating_sp)
            md = b.modified_duration(hkd_curve, usd_curve)
            mv = b.market_value_hkd(hkd_curve, usd_curve)
            total += mv * md * shock_bp * 0.0001
        return total

    def cs_risk_by_rating(
        self, hkd_curve: YieldCurve, usd_curve: YieldCurve
    ) -> Dict[str, float]:
        """按评级分组的信用利差资本（M HKD）。"""
        result: Dict[str, float] = {}
        for b in self.portfolio.bonds:
            r = b.rating_sp or "NR"
            shock_bp = 20.0 if b.bond_type.upper() in ("GOV", "GOVERNMENT", "SOVEREIGN") else _spread_shock(r)
            md = b.modified_duration(hkd_curve, usd_curve)
            mv = b.market_value_hkd(hkd_curve, usd_curve)
            capital = mv * md * shock_bp * 0.0001 / 1e6
            result[r] = result.get(r, 0.0) + capital
        return result

    # ── 3. 股票风险 ───────────────────────────────────────────────────────
    def equity_risk(self) -> float:
        return sum(e.hkrbc_capital() for e in self.portfolio.equities)

    # ── 4. 货币风险 ───────────────────────────────────────────────────────
    def currency_risk(
        self, hkd_curve: YieldCurve, usd_curve: YieldCurve
    ) -> float:
        """
        各货币净头寸 × 对应 FX 冲击。
        HKD 为本币，无货币风险。
        """
        ccy_mv: Dict[str, float] = {}
        for b in self.portfolio.bonds:
            ccy_mv[b.currency] = ccy_mv.get(b.currency, 0.0) + b.market_value_hkd(hkd_curve, usd_curve)
        for e in self.portfolio.equities:
            ccy_mv[e.currency] = ccy_mv.get(e.currency, 0.0) + e.market_value_hkd()
        for c in self.portfolio.cash:
            ccy_mv[c.currency] = ccy_mv.get(c.currency, 0.0) + c.market_value_hkd()

        total = 0.0
        for ccy, mv in ccy_mv.items():
            shock = _FX_SHOCK.get(ccy, 0.125)
            total += abs(mv) * shock
        return total

    # ── 5. 交易对手违约风险 ───────────────────────────────────────────────
    def counterparty_default_risk(
        self, hkd_curve: YieldCurve, usd_curve: YieldCurve
    ) -> float:
        """
        简化计算：资本 = Σ_bonds (面值 HKD × PD × LGD)
        PD/LGD 参数已内置于 _counterparty_factor（年化期望损失率）。
        """
        total = 0.0
        for b in self.portfolio.bonds:
            face_hkd = b.face_value * b._fx_rate
            factor   = _counterparty_factor(b.rating_sp)
            total   += face_hkd * factor
        return total

    def counterparty_detail(
        self, hkd_curve: YieldCurve, usd_curve: YieldCurve
    ) -> list:
        """逐只债券的违约风险资本明细。"""
        rows = []
        for b in self.portfolio.bonds:
            face_hkd = b.face_value * b._fx_rate
            factor   = _counterparty_factor(b.rating_sp)
            capital  = face_hkd * factor
            rows.append({
                "Name":          b.name,
                "Rating":        b.rating_sp,
                "Face (M HKD)":  round(face_hkd / 1e6, 2),
                "PD×LGD (%)":    round(factor * 100, 4),
                "Capital (K HKD)": round(capital / 1000, 1),
            })
        return rows
