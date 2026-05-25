"""
股票 / REITs 定价模块
支持：HK 上市股票、发达市场股票、新兴市场股票、非上市股权、REITs
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict
from .yield_curve import FX_TO_HKD


# ── HKRBC 股票风险冲击（Cap. 41R Schedule 7 近似值）────────────────────
EQUITY_SHOCK: Dict[str, float] = {
    "HK_LISTED":   0.23,
    "DEVELOPED":   0.32,
    "EMERGING":    0.40,
    "UNLISTED":    0.49,
    "REIT":        0.25,
}


@dataclass
class Equity:
    """单只股票或 REIT 持仓。"""
    asset_id:    str
    name:        str
    asset_class: str    # EQUITY / REIT
    market_type: str    # HK_LISTED / DEVELOPED / EMERGING / UNLISTED
    shares:      float
    price:       float  # 原始货币
    currency:    str    # HKD / USD / ...
    beta:        float  = 1.0
    dividend_yield: float = 0.03

    _fx_rate: float = field(init=False, repr=False)

    def __post_init__(self):
        self._fx_rate = FX_TO_HKD.get(self.currency, 1.0)

    def market_value_hkd(self) -> float:
        """HKD 市值。"""
        return self.shares * self.price * self._fx_rate

    def stressed_value_hkd(self, custom_shock: float | None = None) -> float:
        """
        压力情景下 HKD 市值。
        custom_shock: 负数表示价格下跌，例如 -0.23 表示跌 23%。
        若未指定，使用 HKRBC 标准冲击。
        """
        shock = custom_shock if custom_shock is not None else -EQUITY_SHOCK.get(self.market_type, 0.32)
        return self.market_value_hkd() * (1 + shock)

    def hkrbc_capital(self) -> float:
        """HKRBC 股票风险资本 = 市值 × 冲击率。"""
        shock = EQUITY_SHOCK.get(self.market_type, 0.32)
        return self.market_value_hkd() * shock

    def to_display_dict(self) -> dict:
        mv = self.market_value_hkd()
        return {
            "ID":             self.asset_id,
            "Name":           self.name,
            "Class":          self.asset_class,
            "Market":         self.market_type,
            "Ccy":            self.currency,
            "Shares":         f"{self.shares:,.0f}",
            "Price":          self.price,
            "MV (M HKD)":     round(mv / 1e6, 3),
            "Beta":           self.beta,
            "HKRBC Capital":  round(self.hkrbc_capital() / 1e6, 3),
        }
