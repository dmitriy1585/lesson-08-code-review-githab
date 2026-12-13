import pandas as pd

def load_data(path):
    data = pd.read_csv(path)
    # Убираем служебный индекс и идентификатор поездки — это не признаки
    data = data.drop(columns=[c for c in ('Unnamed: 0', 'key') if c in data.columns])
    # Убираем строки с пропущенными значениями
    data = data.dropna()
    return data

def split_data(data):
    from sklearn.model_selection import train_test_split
    features = data.drop('fare_amount', axis=1)
    target = data['fare_amount']
    return train_test_split(features, target, test_size=0.2, random_state=42)
