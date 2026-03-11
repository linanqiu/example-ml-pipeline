# Demand Forecaster

Predicts next-day product demand from historical sales data using an LSTM neural network. Used by both the production scheduling team (daily retraining jobs) and researchers experimenting with new feature sets.

## Data

Input: `data/daily_sales.csv` with columns:

| Column | Description |
|--------|-------------|
| date | YYYY-MM-DD |
| product_id | Product identifier |
| quantity_sold | Units sold (target) |
| price | Unit price |
| promotion_active | 0/1 flag |
| temperature | Daily avg temp (F) |
| day_of_week | 0=Mon, 6=Sun |

The pipeline creates sliding windows of 7 days to predict the next day's demand.

## Running

```bash
python -m demand_forecaster.run_training
# or
python run_training.py
```

Configuration is in `config.yaml`. Override defaults by editing that file directly.

## Output

- Model checkpoints saved to `checkpoints/`
- Best model written to `best_model.pt`
- Training logs written to `training.log`

See `last_run.log` for output from the most recent production training run.
