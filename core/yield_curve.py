"""
收益率曲线模块
支持关键利率点插值、平行位移和单点位移（用于 KRD 计算）
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List
import numpy as np


KEY_TENORS = [0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0]


@dataclass
class YieldCurve:
    """
    分段线性插值收益率曲线。
    rates 单位：小数（0.04 = 4%）
    """
    tenors: List[float]
    rates: List[float]

    def rate_at(self, tenor: float) -> float:
        """在任意期限插值，超出范围外推（水平延伸）。"""
        return float(np.interp(tenor, self.tenors, self.rates))

    def shift(self, parallel_bp: float) -> YieldCurve:
        """平行位移，单位 bp，返回新曲线。"""
        s = parallel_bp / 10_000
        return YieldCurve(
            tenors=list(self.tenors),
            rates=[r + s for r in self.rates],
        )

    def key_rate_shift(self, tenor_idx: int, shift_bp: float) -> YieldCurve:
        """
        对第 tenor_idx 个关键利率点进行 ±1bp 位移，
        相邻关键利率点之间线性过渡，其余不变。
        这是计算 KRD 的标准做法。
        """
        new_rates = list(self.rates)
        new_rates[tenor_idx] += shift_bp / 10_000
        return YieldCurve(tenors=list(self.tenors), rates=new_rates)

    def to_dict(self) -> dict:
        return {t: r for t, r in zip(self.tenors, self.rates)}


# ── 2024Q4 港币（HKD）默认曲线（近似值，基于 IA Schedule 4）────────────
DEFAULT_HKD_CURVE = YieldCurve(
    tenors=KEY_TENORS,
    rates=[0.0452, 0.0435, 0.0405, 0.0388, 0.0370, 0.0375, 0.0390, 0.0405, 0.0415, 0.0425],
)

# ── 2024Q4 美元（USD）默认曲线（近似值，基于 US Treasury）────────────────
DEFAULT_USD_CURVE = YieldCurve(
    tenors=KEY_TENORS,
    rates=[0.0530, 0.0512, 0.0472, 0.0453, 0.0430, 0.0424, 0.0420, 0.0430, 0.0435, 0.0440],
)

# ── FX 汇率（基准：兑 HKD）──────────────────────────────────────────────
FX_TO_HKD: dict[str, float] = {
    "HKD": 1.0,
    "USD": 7.78,
    "CNY": 1.07,
    "EUR": 8.45,
    "GBP": 9.82,
    "JPY": 0.051,
    "MOP": 0.97,
}
