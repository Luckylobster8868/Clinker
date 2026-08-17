# ClinkerOptimizer — XGBoost-Based Cost & Emissions Optimizer for Cement Kilns

## Overview

ClinkerOptimizer is a machine learning system that predicts and minimizes the variable cost of clinker production in cement manufacturing. Using an XGBoost regression model trained on kiln operating data, it recommends optimal settings for heat consumption (HC) and Alternative Fuel & Raw material (AFR) substitution rate — cutting production costs and CO₂ emissions simultaneously.

**Key Result:** Recommended operating point reduces variable cost from **Rs 1,906/ton → Rs 1,369/ton**, saving **Rs 53.68 crore/year** (at 1 million tonnes/year capacity) while avoiding **41,953 tonnes of CO₂/year**.

---

## Problem Statement

Cement clinker production is energy-intensive. The two primary controllable levers are:

- **Heat Consumption (HC):** Thermal efficiency of the kiln (kcal/kg clinker)
- **AFR Substitution Rate:** Fraction of heat supplied by waste/alternative fuels instead of coal

Current operations run at HC = 720 kcal/kg and AFR = 15%, where fuel costs account for ~39.5% of total variable cost. The optimizer finds the Pareto-optimal operating point across cost and emissions.

---

## ML Model

### Model Selection (Chart 6)

Two models were benchmarked — **XGBoost was selected** as it wins on all three metrics:

| Metric | Random Forest | XGBoost |
|---|---|---|
| Test R² | 0.9633 | **0.9817** |
| RMSE (Rs/ton) | 27.77 | **19.72** |
| CV R² (5-Fold) | 0.9623 ± high variance | **0.9801 ± 0.0013** |

XGBoost offers higher accuracy, lower prediction error, and tighter cross-validation stability.

### Features (Inputs)

| Feature | Description |
|---|---|
| `heat_consumption` | Kiln heat consumption (kcal/kg clinker) |
| `afr_rate` | AFR substitution rate (% of heat from waste fuel) |
| `coal_kg_per_ton` | Coal consumption (kg/ton clinker) |
| `afr_kg_per_ton` | AFR consumption (kg/ton clinker) |
| `power_cost` | Electricity cost component (Rs/ton) |
| `raw_material_cost` | Raw material cost component (Rs/ton) |
| `maintenance_cost` | Maintenance cost component (Rs/ton) |

### Target (Output)

- `total_variable_cost` — Total variable cost of clinker production (Rs/ton)

---

## Results

### Cost Breakdown (Chart 1)

| Component | Current | Recommended |
|---|---|---|
| Fuel (Coal + AFR) | 39.5% | 23.1% |
| Power (Electricity) | 34.4% | 43.7% |
| Raw Materials | 17.6% | 22.3% |
| Maintenance | 8.6% | 10.9% |
| **Total (Rs/ton)** | **1,906** | **1,369** |

Fuel share drops dramatically due to higher AFR substitution replacing expensive coal.

### Cost vs AFR Substitution (Chart 2)

At the target heat efficiency (HC = 648 kcal/kg), increasing AFR from 15% → 35% drives variable cost down to ~Rs 1,369/ton. The current operating point (HC = 720, AFR = 15%) sits on the higher-cost curve at Rs 1,906/ton.

### CO₂ Emissions (Chart 3)

- Total CO₂ drops from **743.8 → 701.9 kg/ton clinker**
- ~70–74% of emissions are **fixed** (limestone calcination) and cannot be controlled
- The controllable ~26–30% (fuel combustion) is reduced by switching to AFR
- Higher AFR rate reduces combustion CO₂ while also cutting fuel costs — a genuine **win-win**

### Summary of Key Changes (Chart 4)

| Parameter | Current | Recommended | Change |
|---|---|---|---|
| Heat Consumption | 720 kcal/kg | 620 kcal/kg | −100 |
| AFR Rate | 15% | 35% | +20 pp |
| Coal | 78 kg/ton | 47 kg/ton | −31 kg/ton |
| AFR | 31 kg/ton | 62 kg/ton | +31 kg/ton |
| **Total Variable Cost** | **Rs 1,906/ton** | **Rs 1,369/ton** | **−Rs 537/ton** |

### Annual Savings (at 1 million tonnes/year)

- Variable Cost Saving: **Rs 53.68 crore/year**
- Fuel Cost Saving: **Rs 40.58 crore/year**
- CO₂ Avoided: **41,953 tonnes/year**

---

## Repository Structure

```
ClinkerOptimizer/
├── ClinkerOptimizer_XGB.py      # Main script: training, optimization, charts
├── clinker_ieee_xgboost.docx    # IEEE-format research paper
├── README.md                    # This file
└── charts/
    ├── chart1_cost_breakdown.png
    ├── chart2_cost_vs_afr.png
    ├── chart3_co2_emissions.png
    ├── chart4_summary.png
    ├── chart5_3d_tradeoff.png
    └── chart6_model_comparison.png
```

---

## Usage

```bash
pip install xgboost scikit-learn pandas numpy matplotlib
python ClinkerOptimizer_XGB.py
```

The script will:
1. Generate synthetic training data based on cement kiln physics
2. Train and compare Random Forest vs XGBoost models
3. Run the optimizer to find the minimum-cost operating point
4. Output all 6 charts and print the annual savings summary

---

## Citation

If you use this work, please cite the accompanying IEEE paper:

> *XGBoost-Based Optimization of Clinker Production Cost and CO₂ Emissions in Cement Manufacturing*, IEEE format, 2026.

---

## License

MIT License. See `LICENSE` for details.
