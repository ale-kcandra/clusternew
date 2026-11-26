import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import RobustScaler

# загружаем и подготавливаем данные
def prepare_data(filename):
    df = pd.read_csv(filename)
    numeric_df = df.select_dtypes(include=['number'])  # берем только числа
    scaler = RobustScaler()  # выравниваем масштаб
    X_scaled = scaler.fit_transform(numeric_df)
    return df, scaler, X_scaled

# ищем лучшее число кластеров
def find_best_k(X_scaled):
    best_k = 2
    prev_inertia = None  # пока ничего не запомнили
    
    for k in range(2, 11):  # проверяем от 2 до 10
        km = KMeans(n_clusters=k, random_state=10, n_init=10)
        km.fit(X_scaled)
        inertia = km.inertia_
        
        if prev_inertia is None:
            # на первом шаге просто запоминаем
            prev_inertia = inertia
            best_k = k
        else:
            # считаем насколько упала ошибка в процентах
            drop_percent = (prev_inertia - inertia) / prev_inertia * 100
            
            if drop_percent > 20:  # если упала сильно, идем дальше
                prev_inertia = inertia
                best_k = k
            else:
                break  # если слабо, значит хватит
                
    return best_k

# запускаем kmeans с нужным числом
def run_kmeans(df, X_scaled, n_clusters):
    kmeans = KMeans(n_clusters=n_clusters, random_state=10, n_init=10)
    df['cluster'] = kmeans.fit_predict(X_scaled)

# рисуем график
def show_chart(df):
    plt.figure(figsize=(8, 6))
    # проверяем что нужные колонки вообще есть
    if 'feature_1' in df.columns and 'feature_2' in df.columns:
        # используем самую яркую схему 'Set1' и делаем точки покрупнее
        plt.scatter(df['feature_1'], df['feature_2'], c=df['cluster'], cmap='Set1', alpha=0.9, s=40)
        plt.xlabel('feature 1')
        plt.ylabel('feature 2')
        plt.title('разбиение данных на кластеры')
        plt.show()
    else:
        print("нет колонок feature_1 и feature_2, график не построить")

# сам запуск
if __name__ == "__main__":
    df, scaler, X_scaled = prepare_data('dataset.csv')
    
    k = find_best_k(X_scaled)  # ищем лучшее k
    print(f"выбрано кластеров: {k}")
    
    run_kmeans(df, X_scaled, k)
    print(df['cluster'].value_counts())  # сколько в каждом кластере
    
    show_chart(df)