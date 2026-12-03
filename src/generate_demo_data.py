# Synthetic data for the model selection notebook.
# No original CRM data or statistics are used here.

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 2000

created_at = pd.date_range('2020-01-01', periods=n, freq='D')
rooms = rng.integers(1, 5, n)
district = rng.choice(['District A', 'District B', 'District C'], n)
market_price = pd.Series(district).map({
    'District A': 150000, 'District B': 200000, 'District C': 250000
}).to_numpy()
price_ratio = rng.uniform(.7, 1.4, n)
price_for_m = (market_price * price_ratio).round()
agent_tenure = rng.integers(0, 1800, n)
ren_state = rng.choice(['Basic', 'Good', 'New'], n)

# Artificial relationship between features and target.
# This is only for checking the training pipeline.
logit = -2 + 3 * (1 - price_ratio) + .25 * (rooms == 2) \
    + .0005 * agent_tenure + .4 * (ren_state == 'New')
probability = 1 / (1 + np.exp(-logit))

model_t0 = pd.DataFrame({
    'object_id': np.arange(1, n + 1),
    'created_at': created_at,
    'rooms': rooms,
    'landlord_type': rng.choice(['Private', 'Company'], n),
    'agent_id': rng.integers(1, 51, n),
    'agent_tenure_days': agent_tenure,
    'object_type': rng.choice(['Apartment', 'House'], n),
    'price_for_m': price_for_m,
    'price_for_m_num': price_for_m,
    'price_ratio_local': price_ratio,
    'year_of_build': rng.integers(1970, 2021, n),
    'district_name': district,
    'ren_state': ren_state,
    'month': created_at.month,
    'weekday': created_at.weekday,
    'target': rng.binomial(1, probability)
})

# Save locally, inside the project directory.
data_path = Path(__file__).resolve().parents[1] / 'data'
data_path.mkdir(exist_ok=True)
model_t0.to_parquet(data_path / 'model_t0.parquet', index=False)
print('Synthetic objects:', len(model_t0))
