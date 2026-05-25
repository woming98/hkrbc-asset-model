# HKRBC Asset Model

**香港风险资本（HKRBC）资产端分析模型 · Python + Streamlit**

> 覆盖 ALM 分析、PCR 资产风险资本压测、投资收益随机投影。
> 与 [hkrbc-esg](https://github.com/woming98/hkrbc-notes) 项目无缝集成，读取 ESG 利率路径。

---

## 功能

| 模块 | 内容 |
|------|------|
| **Portfolio Overview** | 持仓表、资产配置饼图、评级/货币/会计分类分布 |
| **ALM Metrics** | 加权修正久期、Duration Gap、KRD Profile、利率压力测试 |
| **PCR Capital** | IR / 信用利差 / 股票 / 货币 / 交易对手违约风险资本（Cap. 41R） |
| **Investment Return** | 对接 ESG 情景，earned rate 分位数随机投影 |

---

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 启动 Dashboard
streamlit run app.py

# 3. （可选）连接 ESG 情景
# 在左侧勾选 "Load ESG Scenarios"，路径指向 hkrbc-esg/output/esg_scenarios.csv
```

---

## 项目结构

```
hkrbc-asset-model/
├── core/
│   ├── yield_curve.py      # 收益率曲线（线性插值、平行/关键利率位移）
│   ├── bond.py             # 债券定价（固定/浮动/Callable/MWC）
│   ├── equity.py           # 股票 / REITs
│   ├── cash.py             # 现金 / 货币市场
│   ├── portfolio.py        # 组合聚合（久期、DV01、KRD、CS01）
│   └── hkrbc_risk.py       # PCR 风险资本（Cap. 41R Schedule 7）
├── esg_connector/
│   └── loader.py           # 读取 hkrbc-esg 情景输出
├── data/
│   ├── bonds.csv           # Mock 债券持仓（虚构数据）
│   ├── equities.csv        # Mock 股票持仓
│   └── cash.csv            # Mock 现金持仓
├── app.py                  # Streamlit Dashboard
└── requirements.txt
```

---

## 关键模型说明

### 债券定价
```
P = Σ(C/f) / (1 + ytm/f)^t  +  1 / (1 + ytm/f)^n
ytm = risk_free_rate(tenor) + z_spread(rating)
```

### Make Whole Call（MWC）定价
```
MWC_Price = PV(所有剩余现金流 @ gov_rate + MWC_spread)
发行人须以 max(par, MWC_Price) 赎回，保护投资者不因被赎回受损。
```

### 信用利差风险资本（近似）
```
Capital = Σ_bonds (MV × ModDur × SpreadShock_bp × 0.0001)
SpreadShock: AAA=70bp, AA=90bp, A=130bp, BBB=220bp, BB=400bp
```

---

## 免责声明

- 本项目为学习和参考用途，Mock 数据为完全虚构。
- 风险系数为 Cap. 41R Schedule 7 近似值，正式使用须核对官方附表。
- 不构成投资建议。

---

## 参考

- [Cap. 41R Insurance (Valuation and Capital) Rules](https://www.elegislation.gov.hk/hk/cap!41R)
- [IA HKRBC 资源页](https://www.ia.org.hk/en/legislative_framework/hkrbc/index.html)
- [hkrbc-esg ESG Generator](https://github.com/woming98/hkrbc-esg)
