# Synthetic source tables for the final models. All records are artificial.
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 1200
n_agents = 45
forecast_date = pd.Timestamp('2026-12-03')
created_at = pd.Timestamp('2024-01-01 12:00') + pd.to_timedelta(rng.integers(0, 1065, n), unit='D')
agent_id = rng.integers(1, n_agents + 1, n)
rooms = rng.integers(1, 4, n)
price_for_m = rng.integers(100000, 300000, n)
price = price_for_m * (30 + rooms * 20)
p_sale = np.clip(.45 - (price_for_m - 150000) / 600000, .15, .65)
sale = rng.random(n) < p_sale
sale_date = created_at + pd.to_timedelta(rng.integers(7, 151, n), unit='D')
stop_date = created_at + pd.to_timedelta(rng.integers(30, 211, n), unit='D')
converted = sale & (sale_date < forecast_date)
withdrawn = ~sale & (stop_date < forecast_date)
status = np.select([converted, withdrawn], ['Сделка состоялась', 'Срыв'], default='Активный')
status_date = pd.Series(created_at).where(~converted, sale_date).where(~withdrawn, stop_date)
ids = np.arange(1, n + 1)
objects = pd.DataFrame({'object_id': ids, 'rooms': rooms,
    'landlord_type': rng.choice(['Private', 'Company'], n), 'agent_id': agent_id,
    'agent': [f'Demo Agent {i}' for i in agent_id], 'newb_tytle': None,
    'object_type': rng.choice(['Apartment', 'House'], n), 'price_for_m': price_for_m,
    'year_of_build': rng.integers(1970, 2024, n), 'created_at': created_at,
    'adv_start_date': created_at, 'status_date': status_date, 'status': status})
renovation_data = pd.DataFrame({'object_id': ids, 'ren_state': rng.choice(['Basic', 'Good', 'New'], n)})
districts = pd.DataFrame({'object_id': ids, 'district_name': rng.choice(['District A', 'District B', 'District C'], n)})
deals = pd.DataFrame({'deal_id': ids[converted], 'object_id': ids[converted], 'deal_fact_at': sale_date[converted]})
deals_agents = pd.DataFrame({'deal_id': ids[converted], 'agents_id': agent_id[converted]})
aisd = pd.DataFrame({'deal_id': deals['deal_id'], 'deal_date': deals['deal_fact_at'],
                     'needs': 'Продать', 'need': 'пр', 'new_building': None})
agents_first = pd.DataFrame({'agent_id': np.arange(1, n_agents + 1), 'surname': 'Demo',
    'name': 'Agent', 'fathers_name': [str(i) for i in range(1, n_agents + 1)],
    'user_created_at': pd.Timestamp('2021-01-01') + pd.to_timedelta(rng.integers(0, 750, n_agents), unit='D')})
agent_names = [f'Demo Agent {i}' for i in agents_first['agent_id']]
agents_res = pd.DataFrame({'agent_fio': agent_names, 'hr_created_user_at': agents_first['user_created_at']})
agents = pd.DataFrame({'ФИО': agent_names, 'Дата приема/перевода': agents_first['user_created_at'],
                       'дата увольнения ': pd.Series(pd.NaT, index=range(n_agents), dtype='datetime64[ns]')})

# Generate events before the object leaves the portfolio.
price_rows, bid_rows, comm_rows = [], [], []
for i in range(n):
    end = sale_date[i] if converted[i] else stop_date[i] if withdrawn[i] else forecast_date
    days = max(1, (end - created_at[i]).days)
    for d in range(0, days + 1, 14):
        value = int(price[i] * max(.8, 1 - .01 * (d // 14)))
        price_rows.append((ids[i], value, created_at[i].normalize() + pd.Timedelta(days=d),
                           0 if d == 0 else int(price[i] * .01), int(d > 0)))
    for d in rng.integers(0, days, rng.integers(1, 5)):
        bid_rows.append((ids[i], len(bid_rows) + 1, created_at[i] + pd.Timedelta(days=int(d))))
    for d in rng.integers(0, days, rng.integers(2, 15)):
        comm_rows.append((ids[i], len(comm_rows) + 1, created_at[i] + pd.Timedelta(days=int(d)),
                          rng.choice(['Web', 'Phone', 'Email', 'Referral', 'Other'])))
prices = pd.DataFrame(price_rows, columns=['ID', 'price', 'date_of_change', 'price_dif', 'price_lower'])
bids = pd.DataFrame(bid_rows, columns=['object_id', 'bid_id', 'bid_created_at'])
comm_counter = pd.DataFrame(comm_rows, columns=['object_id', 'communication_id', 'event_at', 'adv_channel'])

# Keep demo tables separate from local CRM data and the first demo.
data_path = Path(__file__).resolve().parents[1] / 'data' / 'demo_final'
data_path.mkdir(parents=True, exist_ok=True)
for name in ['objects', 'renovation_data', 'bids', 'deals', 'deals_agents',
             'agents_first', 'agents_res', 'comm_counter', 'aisd', 'districts', 'prices', 'agents']:
    globals()[name].to_parquet(data_path / f'{name}.parquet', index=False)
print('Synthetic objects:', len(objects), 'Synthetic agents:', len(agents))
