"""
债券定价模块
支持：固定利率债券、浮动利率债券（HIBOR/SOFR + spread）、
     可赎回债券（Callable）、Make Whole Call（MWC）债券
计算：市值、修正久期、DV01、关键利率久期（KRD）、CS01、MWC 赎回价格
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date
from typing import Optional, Dict
import numpy as np

from .yield_curve import YieldCurve, DEFAULT_HKD_CURVE, DEFAULT_USD_CURVE, FX_TO_HKD


# ── 各信用评级对应的 z-spread 近似值（用于定价）─────────────────────────
_RATING_ZSPREAD: dict[str, float] = {
    "AAA":  0.0020, "AA+": 0.0032, "AA":  0.0040, "AA-": 0.0052,
    "A+":   0.0065, "A":   0.0080, "A-":  0.0095,
    "BBB+": 0.0130, "BBB": 0.0160, "BBB-": 0.0200,
    "BB+":  0.0290, "BB":  0.0370, "BB-": 0.0440,
    "B+":   0.0560, "B":   0.0650,
    "CCC":  0.1000, "NR":  0.0100,
}


def _gov_zspread(bond_type: str, rating: str) -> float:
    """政府债券利差接近 0；其余按评级。"""
    if bond_type.upper() in ("GOV", "GOVERNMENT", "SOVEREIGN", "SUPRANATIONAL"):
        return 0.0
    return _RATING_ZSPREAD.get(rating, 0.0100)


def _pv_bullet(coupon_per_period: float, ytm_per_period: float, n_periods: int) -> float:
    """
    子弹型债券现值（每面值 1 单位）。
    使用标准 PV 公式，整期假设。
    """
    c = coupon_per_period
    y = ytm_per_period
    if n_periods <= 0:
        return 1.0
    if abs(y) < 1e-12:
        return c * n_periods + 1.0
    pv_coupons = c * (1 - (1 + y) ** (-n_periods)) / y
    pv_face    = (1 + y) ** (-n_periods)
    return pv_coupons + pv_face


@dataclass
class Bond:
    """
    单只债券。face_value 以原始货币计，market_value_hkd() 自动换算。
    """
    # ── 基本属性 ──────────────────────────────────────────────────────────
    bond_id:        str
    name:           str
    isin:           str
    bond_type:      str           # GOV / CORP
    coupon_rate:    float         # 年票息率，小数
    coupon_freq:    int           # 每年付息次数：1 / 2 / 4
    issue_date:     date
    maturity_date:  date
    currency:       str           # HKD / USD / ...
    face_value:     float         # 原始货币面值
    accounting_type: str          # HTM / FVTPL / FVOCI

    # ── 信用评级 ──────────────────────────────────────────────────────────
    rating_sp:      str = "NR"    # S&P 评级

    # ── 浮动利率 ──────────────────────────────────────────────────────────
    is_floating:       bool  = False
    float_spread_bp:   float = 0.0   # 息差 bp
    float_reference:   str   = ""    # HIBOR / SOFR / LIBOR

    # ── 可赎回 / Make Whole Call ──────────────────────────────────────────
    maturity_type:      str            = "Bullet"  # Bullet / Callable / MWC
    first_callable_date: Optional[date] = None
    mwc_spread_bp:      float          = 0.0       # MWC 国债 + spread (bp)

    # ── 估值基准日 ────────────────────────────────────────────────────────
    valuation_date: date = field(default_factory=lambda: date(2024, 12, 31))

    # ── 内部缓存 ──────────────────────────────────────────────────────────
    _fx_rate: float = field(init=False, repr=False)

    def __post_init__(self):
        self._fx_rate = FX_TO_HKD.get(self.currency, 1.0)

    # ── 期限辅助 ──────────────────────────────────────────────────────────
    def years_to_maturity(self, from_date: Optional[date] = None) -> float:
        d = from_date or self.valuation_date
        return max((self.maturity_date - d).days / 365.25, 0.0)

    def years_to_call(self, from_date: Optional[date] = None) -> float:
        d = from_date or self.valuation_date
        if self.first_callable_date and self.maturity_type in ("Callable", "MWC"):
            return max((self.first_callable_date - d).days / 365.25, 0.0)
        return self.years_to_maturity(from_date)

    # ── 当前票息率（浮动债考虑参考利率）────────────────────────────────────
    def current_coupon(self, hkd_curve: YieldCurve, usd_curve: YieldCurve) -> float:
        if not self.is_floating:
            return self.coupon_rate
        # 根据参考利率取曲线上对应期限利率
        ref_tenor = 0.25 if "HIBOR" in self.float_reference.upper() else 0.5
        curve = hkd_curve if self.currency == "HKD" else usd_curve
        ref_rate = curve.rate_at(ref_tenor)
        return ref_rate + self.float_spread_bp / 10_000

    def _curve_for(self, hkd_curve: YieldCurve, usd_curve: YieldCurve) -> YieldCurve:
        return hkd_curve if self.currency == "HKD" else usd_curve

    def _zspread(self) -> float:
        return _gov_zspread(self.bond_type, self.rating_sp)

    # ── 定价核心 ──────────────────────────────────────────────────────────
    def price(self, hkd_curve: YieldCurve, usd_curve: YieldCurve) -> float:
        """每单位面值的全价（dirty price）≈ 净价（简化：忽略应计利息）。"""
        tenor  = self.years_to_maturity()
        coupon = self.current_coupon(hkd_curve, usd_curve)
        curve  = self._curve_for(hkd_curve, usd_curve)
        ytm    = curve.rate_at(tenor) + self._zspread()

        f = self.coupon_freq
        n = max(1, round(tenor * f))
        return _pv_bullet(coupon / f, ytm / f, n)

    def market_value_hkd(self, hkd_curve: YieldCurve, usd_curve: YieldCurve) -> float:
        """HKD 市值 = 净价 × 面值 × 汇率。"""
        return self.price(hkd_curve, usd_curve) * self.face_value * self._fx_rate

    # ── 久期 / DV01 / KRD / CS01 ─────────────────────────────────────────
    def modified_duration(
        self, hkd_curve: YieldCurve, usd_curve: YieldCurve, bump_bp: float = 1.0
    ) -> float:
        """平行 ±bump_bp 重新定价，数值修正久期（年）。"""
        p0  = self.price(hkd_curve, usd_curve)
        p_u = self.price(hkd_curve.shift(bump_bp), usd_curve.shift(bump_bp))
        p_d = self.price(hkd_curve.shift(-bump_bp), usd_curve.shift(-bump_bp))
        if abs(p0) < 1e-10:
            return 0.0
        return (p_d - p_u) / (2 * p0 * bump_bp / 10_000)

    def dv01_hkd(self, hkd_curve: YieldCurve, usd_curve: YieldCurve) -> float:
        """DV01：利率上行 1bp，HKD 市值变化（正值 = 价格下降）。"""
        p0  = self.price(hkd_curve, usd_curve)
        p_u = self.price(hkd_curve.shift(1.0), usd_curve.shift(1.0))
        return (p0 - p_u) * self.face_value * self._fx_rate

    def krd_hkd(self, hkd_curve: YieldCurve, usd_curve: YieldCurve) -> Dict[float, float]:
        """
        关键利率久期贡献（HKD）：每个关键期限点 ±1bp 位移，重新定价。
        返回 {tenor: HKD DV01 contribution}。
        """
        p0   = self.price(hkd_curve, usd_curve)
        mv   = self.face_value * self._fx_rate
        curve = self._curve_for(hkd_curve, usd_curve)
        krd: Dict[float, float] = {}

        for i, tenor in enumerate(curve.tenors):
            bumped_hkd = hkd_curve.key_rate_shift(i, 1.0)
            bumped_usd = usd_curve.key_rate_shift(i, 1.0)
            p_u = self.price(bumped_hkd, bumped_usd)
            # KRD 贡献（HKD）= (p0 - p_up) * face_value * fx
            krd[tenor] = (p0 - p_u) * mv
        return krd

    def cs01_hkd(self, hkd_curve: YieldCurve, usd_curve: YieldCurve) -> float:
        """
        CS01：信用利差扩大 1bp，HKD 市值变化。
        近似公式：MD × MV × 0.0001
        """
        md = self.modified_duration(hkd_curve, usd_curve)
        mv = self.market_value_hkd(hkd_curve, usd_curve)
        return md * mv * 0.0001

    def convexity(
        self, hkd_curve: YieldCurve, usd_curve: YieldCurve, bump_bp: float = 1.0
    ) -> float:
        """
        数值凸度（年²）：
            C = (P_up + P_down - 2×P0) / (P0 × bump²)
        凸度越高，利率大幅波动时价格跌幅越小（对投资者有利）。
        负凸度见于嵌入退保期权的负债端。
        """
        p0  = self.price(hkd_curve, usd_curve)
        p_u = self.price(hkd_curve.shift(bump_bp), usd_curve.shift(bump_bp))
        p_d = self.price(hkd_curve.shift(-bump_bp), usd_curve.shift(-bump_bp))
        if abs(p0) < 1e-10:
            return 0.0
        bump = bump_bp / 10_000
        return (p_u + p_d - 2 * p0) / (p0 * bump ** 2)

    # ── Make Whole Call 赎回价格 ─────────────────────────────────────────
    def mwc_call_price(
        self, hkd_gov_curve: YieldCurve, usd_gov_curve: YieldCurve
    ) -> Optional[float]:
        """
        MWC 赎回价格（每单位面值）：
        = PV(所有剩余现金流 @ 国债利率 + MWC spread)
        发行人须以此价格赎回，保护投资者不因被赎回而受损。
        若 MWC价格 > 面值，发行人赎回成本高 → 不太可能提前赎回。
        """
        if self.maturity_type != "MWC":
            return None
        tenor  = self.years_to_maturity()
        coupon = self.coupon_rate          # MWC 用固定票息
        gov_curve = self._curve_for(hkd_gov_curve, usd_gov_curve)
        discount_rate = gov_curve.rate_at(tenor) + self.mwc_spread_bp / 10_000
        f = self.coupon_freq
        n = max(1, round(tenor * f))
        return _pv_bullet(coupon / f, discount_rate / f, n)

    # ── 汇总展示 ──────────────────────────────────────────────────────────
    def to_display_dict(self, hkd_curve: YieldCurve, usd_curve: YieldCurve) -> dict:
        mv = self.market_value_hkd(hkd_curve, usd_curve)
        md = self.modified_duration(hkd_curve, usd_curve)
        dv = self.dv01_hkd(hkd_curve, usd_curve)
        mwc = self.mwc_call_price(hkd_curve, usd_curve)
        coupon_label = (
            f"FLOAT {self.float_reference}+{self.float_spread_bp:.0f}bp"
            if self.is_floating
            else f"{self.current_coupon(hkd_curve, usd_curve)*100:.2f}%"
        )
        return {
            "ID":               self.bond_id,
            "Name":             self.name,
            "Type":             self.bond_type,
            "Ccy":              self.currency,
            "Coupon":           coupon_label,
            "Maturity":         self.maturity_date.strftime("%Y-%m-%d"),
            "Rating":           self.rating_sp,
            "Acctg":            self.accounting_type,
            "Call Type":        self.maturity_type,
            "Face (M HKD)":     round(self.face_value * self._fx_rate / 1e6, 2),
            "MV (M HKD)":       round(mv / 1e6, 3),
            "Mod Dur (yr)":     round(md, 2),
            "Convexity (yr²)":  round(self.convexity(hkd_curve, usd_curve), 2),
            "DV01 (HKD)":       round(dv),
            "MWC Price":        round(mwc, 4) if mwc else "N/A",
        }
