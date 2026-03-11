# Demand Forecaster (XGBoost)

XGBoost-based weekly demand forecasting pipeline. Predicts `units_sold` at the SKU-store-week level using lagged demand signals, rolling statistics, pricing, and store attributes.

## Data

Input: `data/weekly_demand.parquet`

Weekly SKU-level demand data with columns:

| Column | Description |
|---|---|
| `sku_id` | Product identifier |
| `week_date` | Week start date |
| `units_sold` | Target variable |
| `price` | Current selling price |
| `promotion_discount` | Active discount (0 if none) |
| `supplier_lead_time` | Days from order to delivery |
| `store_size_sqft` | Store floor area |
| `competitor_price` | Nearest competitor price |
| `temperature_avg` | Weekly average temperature |
| `product_category` | Product category label |
| `region` | Geographic region |
| `store_type` | Store format (e.g. express, superstore) |

## Features

- Lag features: 1-week, 4-week, 13-week, 52-week lagged demand
- Rolling statistics: 4-week average demand, 4-week rolling std deviation
- Categorical encodings for product_category, region, store_type

## Usage

```bash
python -m pipeline.run_training --config config.yaml
```

## Configuration

Model hyperparameters, data paths, feature lists, and output settings are in `config.yaml`.

## Output

- Trained model: `output/best_model.json`
- Training log: `last_run.log` (most recent training run output)
