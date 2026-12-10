from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV_PATH = PROJECT_ROOT / 'data' / 'JC-202609-citibike-tripdata.csv'
OUTPUT_CSV_PATH = PROJECT_ROOT / 'data' / 'processed_hourly.csv'
REQUIRED_COLUMNS = ['started_at', 'start_station_id', 'start_station_name', 'start_lat', 'start_lng']


def preprocess(raw_path=RAW_CSV_PATH, output_path=OUTPUT_CSV_PATH):
    trips = pd.read_csv(raw_path, usecols=REQUIRED_COLUMNS, dtype={'start_station_id': str})
    trips['started_at'] = pd.to_datetime(trips['started_at'], errors='coerce')
    trips = trips.dropna(subset=REQUIRED_COLUMNS).copy()
    trips['hour'] = trips['started_at'].dt.floor('h')
    hours = pd.date_range(trips['hour'].min(), trips['hour'].max(), freq='h')
    # Split after dropping the first hour (unknown lag), as in train_model.py.
    usable_hours = hours[1:]
    cutoff = usable_hours[int(len(usable_hours) * 0.8)]
    history = trips[trips['hour'] < cutoff]
    stations = history.groupby('start_station_id').agg(
        start_station_name=('start_station_name', lambda s: s.mode().iloc[0]),
        start_lat=('start_lat', 'mean'),
        start_lng=('start_lng', 'mean'),
    )
    counts = trips.groupby(['start_station_id', 'hour']).size()
    grid = pd.MultiIndex.from_product([stations.index, hours], names=['start_station_id', 'hour'])
    hourly = counts.reindex(grid, fill_value=0).rename('trip_count').reset_index()
    hourly = hourly.merge(stations.reset_index(), on='start_station_id', validate='many_to_one')
    hourly = hourly.sort_values(['start_station_id', 'hour'])
    hourly['hour_of_day'] = hourly['hour'].dt.hour
    hourly['day_of_week'] = hourly['hour'].dt.dayofweek
    hourly['is_weekend'] = (hourly['day_of_week'] >= 5).astype(int)
    hourly['lag_1h'] = hourly.groupby('start_station_id')['trip_count'].shift(1)
    hourly = hourly.dropna(subset=['lag_1h']).copy()
    hourly['lag_1h'] = hourly['lag_1h'].astype(int)
    hourly = hourly.reset_index(drop=True)
    assert not hourly.duplicated(['start_station_id', 'hour']).any()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(output_path, index=False)
    print(f'Stations: {len(stations)}')
    print(f'Hours per station: {len(usable_hours)}')
    print(f'Train/test cutoff: {cutoff}')
    print(f'Shape: {hourly.shape}')
    print(f'Zero-demand rows: {(hourly.trip_count == 0).sum()}')
    print(f'Saved to: {output_path}')
    return hourly


if __name__ == '__main__':
    preprocess()
