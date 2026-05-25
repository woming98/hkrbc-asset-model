"""
ESG 情景加载器
读取 hkrbc-esg 项目输出的 esg_scenarios.csv，
提取利率路径和投资回报率统计，供资产模型使用。

CSV 列：scenario, time_yr, rfr_short, disc_factor,
        eq_total_return, credit_spread, fx_rate,
        prop_return, cpi_index, inflation_rate
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd


class ESGLoader:
    """加载并解析 hkrbc-esg 的情景文件。"""

    def __init__(self, csv_path: str):
        self.path = Path(csv_path)
        self._df: pd.DataFrame | None = None

    def load(self) -> bool:
        """加载 CSV，失败返回 False。"""
        try:
            self._df = pd.read_csv(self.path)
            required = {"scenario", "time_yr", "rfr_short", "disc_factor",
                        "eq_total_return", "credit_spread"}
            missing = required - set(self._df.columns)
            if missing:
                self._df = None
                return False
            return True
        except Exception:
            self._df = None
            return False

    @property
    def is_loaded(self) -> bool:
        return self._df is not None

    @property
    def n_scenarios(self) -> int:
        return int(self._df["scenario"].nunique()) if self.is_loaded else 0

    @property
    def time_grid(self) -> np.ndarray:
        """唯一时间点（年）。"""
        return np.sort(self._df["time_yr"].unique()) if self.is_loaded else np.array([])

    # ── 利率路径 ──────────────────────────────────────────────────────────
    def rate_paths(self) -> np.ndarray:
        """
        返回 shape (n_scenarios, n_timepoints) 的短期利率矩阵。
        """
        if not self.is_loaded:
            return np.array([])
        pivot = self._df.pivot_table(
            index="scenario", columns="time_yr", values="rfr_short"
        )
        return pivot.values

    def rate_quantiles(
        self, quantiles=(0.05, 0.25, 0.50, 0.75, 0.95)
    ) -> Dict[float, np.ndarray]:
        """各分位数的利率路径。"""
        paths = self.rate_paths()
        if paths.size == 0:
            return {}
        return {q: np.quantile(paths, q, axis=0) for q in quantiles}

    # ── 投资收益（资产 earned rate 模拟）──────────────────────────────────
    def earned_rate_stats(
        self,
        bond_weight:   float = 0.72,
        equity_weight: float = 0.12,
        cash_weight:   float = 0.16,
        credit_spread: float = 0.0080,  # 假设组合平均信用利差
    ) -> Dict[str, np.ndarray]:
        """
        简化 earned rate 模拟：
            earned_rate(t,s) ≈ bond_weight  × (rfr_short(t,s) + credit_spread)
                              + equity_weight × equity_return_ann(t,s)
                              + cash_weight  × rfr_short(t,s)

        返回各分位数 earned rate 随时间的变化序列。
        """
        if not self.is_loaded:
            return {}

        pivot_r = self._df.pivot_table(
            index="scenario", columns="time_yr", values="rfr_short"
        )
        pivot_e = self._df.pivot_table(
            index="scenario", columns="time_yr", values="eq_total_return"
        )

        # 股票年化回报（从指数增长率估算）
        eq_idx   = pivot_e.values                  # shape (n_scen, n_t)
        eq_ann   = np.diff(np.log(eq_idx + 1e-12), axis=1, prepend=0) * 12  # 月频近似

        rfr = pivot_r.values
        earned = (
            bond_weight   * (rfr + credit_spread)
            + equity_weight * eq_ann
            + cash_weight   * rfr
        )

        quantiles = [0.05, 0.25, 0.50, 0.75, 0.95]
        return {
            "time_yr": pivot_r.columns.values,
            **{f"P{int(q*100)}": np.quantile(earned, q, axis=0) for q in quantiles},
        }

    def credit_spread_stats(self) -> Dict[str, np.ndarray]:
        """信用利差路径的分位数。"""
        if not self.is_loaded or "credit_spread" not in self._df.columns:
            return {}
        pivot = self._df.pivot_table(
            index="scenario", columns="time_yr", values="credit_spread"
        )
        return {
            "time_yr": pivot.columns.values,
            **{f"P{int(q*100)}": np.quantile(pivot.values, q, axis=0)
               for q in (0.05, 0.25, 0.50, 0.75, 0.95)},
        }
