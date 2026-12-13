import pandas as pd


def add_time_features(df):
    df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'], utc=True)
    df['hour'] = df['pickup_datetime'].dt.hour
    df['day_of_week'] = df['pickup_datetime'].dt.dayofweek
    return df.drop('pickup_datetime', axis=1)