"""
现金 / 货币市场存款模块
"""
from __future__ import annotations
from dataclasses import dataclass, field
from .yield_curve import FX_TO_HKD


@dataclass
class Cash:
    """现金或货币市场存款。"""
    asset_id:  str
    name:      str
    amount:    float   # 原始货币金额
    currency:  str
    rate:      float   # 年利率，小数

    _fx_rate: float = field(init=False, repr=False)

    def __post_init__(self):
        self._fx_rate = FX_TO_HKD.get(self.currency, 1.0)

    def market_value_hkd(self) -> float:
        return self.amount * self._fx_rate

    def accrued_income_hkd(self, days: int = 365) -> float:
        """按天数计算应计利息（HKD）。"""
        return self.market_value_hkd() * self.rate * days / 365

    def to_display_dict(self) -> dict:
        return {
            "ID":          self.asset_id,
            "Name":        self.name,
            "Ccy":         self.currency,
            "Amount":      f"{self.amount:,.0f}",
            "Rate":        f"{self.rate*100:.2f}%",
            "MV (M HKD)":  round(self.market_value_hkd() / 1e6, 3),
        }
