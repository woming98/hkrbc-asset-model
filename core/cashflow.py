"""
现金流投影模块
生成资产组合的预期现金流时间轴：
  - 债券：票息（每期）+ 本金（到期或 callable date）
  - 股票 / REITs：股息收入（按年）
  - 现金：利息收入（按年）

按年汇总，支持与用户定义的负债现金流对比，
用于识别现金流错配（reinvestment risk / liquidity risk）。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date
from typing import List, Dict
import numpy as np
import pandas as pd

from .bond    import Bond
from .equity  import Equity
from .cash    import Cash
from .yield_curve import YieldCurve


@dataclass
class CashFlowProjection:
    """
    持仓组合的现金流投影（HKD，按年度）。
    """
    bonds:    List[Bond]
    equities: List[Equity]
    cash_pos: List[Cash]
    valuation_date: date

    def _bond_cashflows(
        self, hkd_curve: YieldCurve, usd_curve: YieldCurve
    ) -> pd.DataFrame:
        """
        逐只债券生成所有未来期次的现金流。
        返回 DataFrame：columns = [year, bond_id, name, type, coupon_hkd, principal_hkd]
        """
        rows = []
        for b in self.bonds:
            coupon = b.current_coupon(hkd_curve, usd_curve)
            f      = b.coupon_freq
            tenor  = b.years_to_maturity()
            n      = max(1, round(tenor * f))
            fv_hkd = b.face_value * b._fx_rate

            # 对于 Callable/MWC：现金流截止到 first_callable_date（保守处理）
            effective_tenor = b.years_to_call() if b.maturity_type in ("Callable", "MWC") else tenor
            n_eff = max(1, round(effective_tenor * f))

            for i in range(1, n_eff + 1):
                cf_year = self.valuation_date.year + (i / f)
                year_bucket = int(np.ceil(cf_year))   # 向上取整到年度
                coupon_cf = coupon / f * fv_hkd
                # 最后一期：加上本金
                principal_cf = fv_hkd if i == n_eff else 0.0
                rows.append({
                    "year":          year_bucket,
                    "bond_id":       b.bond_id,
                    "name":          b.name[:28],
                    "cf_type":       b.bond_type,
                    "coupon_hkd":    coupon_cf,
                    "principal_hkd": principal_cf,
                    "total_hkd":     coupon_cf + principal_cf,
                })
        return pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["year", "bond_id", "name", "cf_type",
                     "coupon_hkd", "principal_hkd", "total_hkd"]
        )

    def _equity_cashflows(self) -> pd.DataFrame:
        """
        股票 / REITs 按年股息收入。
        """
        if not self.equities:
            return pd.DataFrame(columns=["year", "dividend_hkd"])
        max_year = max(
            b.maturity_date.year for b in self.bonds
        ) if self.bonds else self.valuation_date.year + 10
        rows = []
        for yr in range(self.valuation_date.year + 1, max_year + 1):
            total_div = sum(
                e.market_value_hkd() * e.dividend_yield for e in self.equities
            )
            rows.append({"year": yr, "dividend_hkd": total_div})
        return pd.DataFrame(rows)

    def _cash_cashflows(self) -> pd.DataFrame:
        """
        现金 / 货币市场按年利息。
        """
        if not self.cash_pos:
            return pd.DataFrame(columns=["year", "cash_income_hkd"])
        max_year = max(
            b.maturity_date.year for b in self.bonds
        ) if self.bonds else self.valuation_date.year + 10
        rows = []
        for yr in range(self.valuation_date.year + 1, max_year + 1):
            total_int = sum(c.accrued_income_hkd(365) for c in self.cash_pos)
            rows.append({"year": yr, "cash_income_hkd": total_int})
        return pd.DataFrame(rows)

    def annual_summary(
        self,
        hkd_curve: YieldCurve,
        usd_curve: YieldCurve,
        liab_cf: Dict[int, float] | None = None,
    ) -> pd.DataFrame:
        """
        按年汇总所有现金流（M HKD）。
        liab_cf: {year: amount_hkd}，可选负债现金流。
        返回宽表，适合绘图。
        """
        bond_df = self._bond_cashflows(hkd_curve, usd_curve)
        eq_df   = self._equity_cashflows()
        cash_df = self._cash_cashflows()

        # 确定年度范围
        years = sorted(set(
            bond_df["year"].tolist() if not bond_df.empty else []
        ))
        if not years:
            return pd.DataFrame()

        result = []
        for yr in years:
            b_rows = bond_df[bond_df["year"] == yr]
            coupon_sum    = b_rows["coupon_hkd"].sum()    / 1e6
            principal_sum = b_rows["principal_hkd"].sum() / 1e6

            eq_row   = eq_df[eq_df["year"] == yr]["dividend_hkd"].sum()   / 1e6 if not eq_df.empty else 0.0
            cash_row = cash_df[cash_df["year"] == yr]["cash_income_hkd"].sum() / 1e6 if not cash_df.empty else 0.0

            total_asset = coupon_sum + principal_sum + eq_row + cash_row
            liab_val = (liab_cf.get(yr, 0.0) / 1e6) if liab_cf else None

            row = {
                "Year":          yr,
                "Coupon":        round(coupon_sum, 2),
                "Principal":     round(principal_sum, 2),
                "Dividend":      round(eq_row, 2),
                "Cash Income":   round(cash_row, 2),
                "Total Asset CF": round(total_asset, 2),
            }
            if liab_val is not None:
                row["Liability CF"] = round(liab_val, 2)
                row["CF Gap"]       = round(total_asset - liab_val, 2)
            result.append(row)

        return pd.DataFrame(result)

    def maturity_ladder(
        self, hkd_curve: YieldCurve, usd_curve: YieldCurve
    ) -> pd.DataFrame:
        """
        到期分布（Maturity Ladder）：按年汇总到期本金（M HKD）。
        用于分析再投资风险集中度。
        """
        bond_df = self._bond_cashflows(hkd_curve, usd_curve)
        if bond_df.empty:
            return pd.DataFrame(columns=["Year", "Principal (M HKD)", "% of Total"])
        ladder = (
            bond_df.groupby("year")["principal_hkd"]
            .sum()
            .reset_index()
            .rename(columns={"year": "Year", "principal_hkd": "Principal (M HKD)"})
        )
        ladder["Principal (M HKD)"] = ladder["Principal (M HKD)"] / 1e6
        total = ladder["Principal (M HKD)"].sum()
        ladder["% of Total"] = (ladder["Principal (M HKD)"] / total * 100).round(1) if total > 0 else 0
        return ladder

    def bond_cf_detail(
        self, hkd_curve: YieldCurve, usd_curve: YieldCurve
    ) -> pd.DataFrame:
        """逐只债券的年度现金流明细（M HKD）。"""
        bond_df = self._bond_cashflows(hkd_curve, usd_curve)
        if bond_df.empty:
            return pd.DataFrame()
        bond_df["total_hkd"] = bond_df["total_hkd"] / 1e6
        return (
            bond_df.groupby(["year", "name"])["total_hkd"]
            .sum()
            .reset_index()
            .pivot(index="name", columns="year", values="total_hkd")
            .fillna(0)
            .round(2)
        )
