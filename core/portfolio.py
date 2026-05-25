"""
组合聚合层
从 CSV 数据文件加载持仓，计算加权久期、DV01、KRD Profile、资产配置等。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import List, Dict
import pandas as pd
import numpy as np

from .bond   import Bond
from .equity import Equity
from .cash   import Cash
from .yield_curve import YieldCurve, DEFAULT_HKD_CURVE, DEFAULT_USD_CURVE, KEY_TENORS


def _parse_date(s) -> date:
    if pd.isna(s) or s == "":
        return None
    if isinstance(s, (date, datetime)):
        return s if isinstance(s, date) else s.date()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(str(s).strip(), fmt).date()
        except ValueError:
            continue
    return None


@dataclass
class Portfolio:
    bonds:    List[Bond]   = field(default_factory=list)
    equities: List[Equity] = field(default_factory=list)
    cash:     List[Cash]   = field(default_factory=list)

    valuation_date: date = field(default_factory=lambda: date(2024, 12, 31))

    # ── 加载 ──────────────────────────────────────────────────────────────
    @classmethod
    def from_csv(
        cls,
        bonds_path:    str,
        equities_path: str,
        cash_path:     str,
        val_date:      date = date(2024, 12, 31),
    ) -> "Portfolio":
        bonds    = cls._load_bonds(bonds_path, val_date)
        equities = cls._load_equities(equities_path)
        cash_pos = cls._load_cash(cash_path)
        return cls(bonds=bonds, equities=equities, cash=cash_pos, valuation_date=val_date)

    @staticmethod
    def _load_bonds(path: str, val_date: date) -> List[Bond]:
        df = pd.read_csv(path, dtype=str).fillna("")
        bonds = []
        for _, row in df.iterrows():
            b = Bond(
                bond_id         = row["bond_id"],
                name            = row["name"],
                isin            = row["isin"],
                bond_type       = row["bond_type"],
                coupon_rate     = float(row["coupon_rate"]),
                coupon_freq     = int(row["coupon_freq"]),
                issue_date      = _parse_date(row["issue_date"]),
                maturity_date   = _parse_date(row["maturity_date"]),
                currency        = row["currency"],
                face_value      = float(row["face_value"]),
                accounting_type = row["accounting_type"],
                rating_sp       = row.get("rating_sp", "NR") or "NR",
                is_floating     = str(row.get("is_floating", "N")).upper() in ("Y", "YES", "TRUE", "1"),
                float_spread_bp = float(row.get("float_spread_bp") or 0),
                float_reference = row.get("float_reference", ""),
                maturity_type   = row.get("maturity_type", "Bullet") or "Bullet",
                first_callable_date = _parse_date(row.get("first_callable_date", "")),
                mwc_spread_bp   = float(row.get("mwc_spread_bp") or 0),
                valuation_date  = val_date,
            )
            bonds.append(b)
        return bonds

    @staticmethod
    def _load_equities(path: str) -> List[Equity]:
        df = pd.read_csv(path, dtype=str).fillna("")
        result = []
        for _, row in df.iterrows():
            e = Equity(
                asset_id     = row["asset_id"],
                name         = row["name"],
                asset_class  = row["asset_class"],
                market_type  = row["market_type"],
                shares       = float(row["shares"]),
                price        = float(row["price"]),
                currency     = row["currency"],
                beta         = float(row.get("beta") or 1.0),
                dividend_yield = float(row.get("dividend_yield") or 0.03),
            )
            result.append(e)
        return result

    @staticmethod
    def _load_cash(path: str) -> List[Cash]:
        df = pd.read_csv(path, dtype=str).fillna("")
        result = []
        for _, row in df.iterrows():
            c = Cash(
                asset_id = row["asset_id"],
                name     = row["name"],
                amount   = float(row["amount"]),
                currency = row["currency"],
                rate     = float(row["rate"]),
            )
            result.append(c)
        return result

    # ── 市值汇总 ──────────────────────────────────────────────────────────
    def total_mv_hkd(self, hkd_curve: YieldCurve, usd_curve: YieldCurve) -> float:
        bond_mv = sum(b.market_value_hkd(hkd_curve, usd_curve) for b in self.bonds)
        eq_mv   = sum(e.market_value_hkd() for e in self.equities)
        cash_mv = sum(c.market_value_hkd() for c in self.cash)
        return bond_mv + eq_mv + cash_mv

    def mv_breakdown(self, hkd_curve: YieldCurve, usd_curve: YieldCurve) -> Dict[str, float]:
        """按大类资产拆分市值（M HKD）。"""
        bond_mv = sum(b.market_value_hkd(hkd_curve, usd_curve) for b in self.bonds)
        eq_mv   = sum(e.market_value_hkd() for e in self.equities
                      if e.asset_class == "EQUITY")
        reit_mv = sum(e.market_value_hkd() for e in self.equities
                      if e.asset_class == "REIT")
        cash_mv = sum(c.market_value_hkd() for c in self.cash)
        return {
            "Bonds":    bond_mv / 1e6,
            "Equity":   eq_mv   / 1e6,
            "REITs":    reit_mv / 1e6,
            "Cash/MM":  cash_mv / 1e6,
        }

    def mv_by_rating(self, hkd_curve: YieldCurve, usd_curve: YieldCurve) -> Dict[str, float]:
        result: Dict[str, float] = {}
        for b in self.bonds:
            r = b.rating_sp or "NR"
            result[r] = result.get(r, 0.0) + b.market_value_hkd(hkd_curve, usd_curve) / 1e6
        return result

    def mv_by_currency(self, hkd_curve: YieldCurve, usd_curve: YieldCurve) -> Dict[str, float]:
        result: Dict[str, float] = {}
        for b in self.bonds:
            result[b.currency] = result.get(b.currency, 0.0) + b.market_value_hkd(hkd_curve, usd_curve) / 1e6
        for e in self.equities:
            result[e.currency] = result.get(e.currency, 0.0) + e.market_value_hkd() / 1e6
        for c in self.cash:
            result[c.currency] = result.get(c.currency, 0.0) + c.market_value_hkd() / 1e6
        return result

    # ── 久期指标 ──────────────────────────────────────────────────────────
    def weighted_duration(self, hkd_curve: YieldCurve, usd_curve: YieldCurve) -> float:
        """债券组合加权修正久期（仅债券，现金久期≈0，股票不适用）。"""
        total_mv = sum(b.market_value_hkd(hkd_curve, usd_curve) for b in self.bonds)
        if total_mv < 1e-6:
            return 0.0
        return sum(
            b.modified_duration(hkd_curve, usd_curve) * b.market_value_hkd(hkd_curve, usd_curve)
            for b in self.bonds
        ) / total_mv

    def total_dv01_hkd(self, hkd_curve: YieldCurve, usd_curve: YieldCurve) -> float:
        return sum(b.dv01_hkd(hkd_curve, usd_curve) for b in self.bonds)

    def krd_profile_hkd(
        self, hkd_curve: YieldCurve, usd_curve: YieldCurve
    ) -> Dict[float, float]:
        """
        组合 KRD Profile（HKD）：各关键期限点的 DV01 贡献合计。
        """
        agg: Dict[float, float] = {t: 0.0 for t in KEY_TENORS}
        for b in self.bonds:
            krd = b.krd_hkd(hkd_curve, usd_curve)
            for tenor, contrib in krd.items():
                if tenor in agg:
                    agg[tenor] += contrib
        return agg

    def total_cs01_hkd(self, hkd_curve: YieldCurve, usd_curve: YieldCurve) -> float:
        return sum(b.cs01_hkd(hkd_curve, usd_curve) for b in self.bonds)

    # ── 组合展示 ──────────────────────────────────────────────────────────
    def bonds_df(self, hkd_curve: YieldCurve, usd_curve: YieldCurve) -> pd.DataFrame:
        rows = [b.to_display_dict(hkd_curve, usd_curve) for b in self.bonds]
        return pd.DataFrame(rows)

    def equities_df(self) -> pd.DataFrame:
        rows = [e.to_display_dict() for e in self.equities]
        return pd.DataFrame(rows)

    def cash_df(self) -> pd.DataFrame:
        rows = [c.to_display_dict() for c in self.cash]
        return pd.DataFrame(rows)
