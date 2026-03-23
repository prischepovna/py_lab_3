import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Настройка стиля
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# ШАГ 1: ЗАГРУЗКА ДАННЫХ
# ============================================================================
print("="*60)
print("ШАГ 1: ЗАГРУЗКА ДАННЫХ Sephora Reviews")
print("="*60)

# УКАЖИТЕ ПУТЬ К ВАШЕМУ ФАЙЛУ!
file_path = 'reviews_0-250.csv'  

try:
    # Загружаем только нужные колонки для экономии памяти
    df = pd.read_csv(file_path, usecols=['submission_time', 'rating', 'author_id', 'product_name', 'brand_name'])
    print(f"✅ Файл успешно загружен!")
    print(f"Размер датасета: {df.shape}")
    print(f"Колонки: {df.columns.tolist()}")
except Exception as e:
    print(f" Ошибка загрузки: {e}")
    # Создаем демо-данные для примера, если файл не найден
    print("\n Создаю демонстрационные данные...")
    dates = pd.date_range(start='2018-01-01', end='2023-12-01', freq='D')
    np.random.seed(42)
    n_samples = 5000
    random_dates = np.random.choice(dates, n_samples)
    ratings = np.random.choice([1,2,3,4,5], n_samples, p=[0.05, 0.1, 0.15, 0.3, 0.4])
    
    df = pd.DataFrame({
        'submission_time': random_dates,
        'rating': ratings,
        'author_id': [f'user_{i}' for i in range(n_samples)],
        'product_name': np.random.choice(['Product A', 'Product B', 'Product C'], n_samples),
        'brand_name': np.random.choice(['Brand X', 'Brand Y', 'Brand Z'], n_samples)
    })
    print(" Демо-данные созданы.")

# ============================================================================
# ШАГ 2: ПРЕОБРАЗОВАНИЕ ВО ВРЕМЕННОЙ РЯД
# ============================================================================
print("\n" + "="*60)
print("ШАГ 2: СОЗДАНИЕ ВРЕМЕННОГО РЯДА")
print("="*60)

# Преобразуем submission_time в datetime
df['submission_time'] = pd.to_datetime(df['submission_time'])

# Показываем диапазон дат
print(f"Диапазон дат: с {df['submission_time'].min()} по {df['submission_time'].max()}")
print(f"Всего отзывов: {len(df)}")

# Группируем по месяцам и считаем средний рейтинг
# Устанавливаем submission_time как индекс
df.set_index('submission_time', inplace=True)

# Сортируем индекс по дате
df.sort_index(inplace=True)

# Создаем временной ряд среднемесячного рейтинга
monthly_ratings = df['rating'].resample('M').mean().dropna()

# Также создадим ряд с количеством отзывов (для дополнительного анализа)
monthly_counts = df['rating'].resample('M').count()

print(f"\nВременной ряд создан. Количество наблюдений: {len(monthly_ratings)}")
print(f"Период: с {monthly_ratings.index[0].strftime('%Y-%m')} по {monthly_ratings.index[-1].strftime('%Y-%m')}")

# Базовая статистика
print(f"\nСтатистика среднемесячного рейтинга:")
print(f"Среднее: {monthly_ratings.mean():.3f}")
print(f"Стандартное отклонение: {monthly_ratings.std():.3f}")
print(f"Минимум: {monthly_ratings.min():.3f}")
print(f"Максимум: {monthly_ratings.max():.3f}")

# Визуализация
fig, axes = plt.subplots(2, 1, figsize=(14, 10))

# График среднего рейтинга
axes[0].plot(monthly_ratings.index, monthly_ratings.values, marker='o', linestyle='-', markersize=4, color='blue')
axes[0].set_title('Среднемесячный рейтинг продуктов Sephora')
axes[0].set_xlabel('Дата')
axes[0].set_ylabel('Средний рейтинг')
axes[0].grid(True, alpha=0.3)

# График количества отзывов
axes[1].bar(monthly_counts.index, monthly_counts.values, color='green', alpha=0.7, width=20)
axes[1].set_title('Количество отзывов по месяцам')
axes[1].set_xlabel('Дата')
axes[1].set_ylabel('Количество отзывов')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ============================================================================
# ШАГ 3: АНАЛИЗ ВРЕМЕННОГО РЯДА
# ============================================================================
print("\n" + "="*60)
print("ШАГ 3: АНАЛИЗ ВРЕМЕННОГО РЯДА")
print("="*60)

def check_stationarity(timeseries, title):
    """Проверка стационарности ряда с помощью ADF-теста"""
    print(f"\n--- {title} ---")
    
    # Расчет скользящего среднего и стандартного отклонения
    rolmean = timeseries.rolling(window=12).mean()
    rolstd = timeseries.rolling(window=12).std()

    # Визуализация
    plt.figure(figsize=(12, 6))
    plt.plot(timeseries.index, timeseries, color='blue', label='Исходный ряд', alpha=0.7)
    plt.plot(rolmean.index, rolmean, color='red', label='Скользящее среднее (12 мес)', linewidth=2)
    plt.plot(rolstd.index, rolstd, color='green', label='Скользящее std (12 мес)', linewidth=2)
    plt.legend(loc='best')
    plt.title(f'Скользящее среднее и стандартное отклонение: {title}')
    plt.grid(True, alpha=0.3)
    plt.show()

    # ADF тест
    adf_result = adfuller(timeseries.dropna(), autolag='AIC')
    print(f'ADF Statistic: {adf_result[0]:.6f}')
    print(f'p-value: {adf_result[1]:.6f}')
    print(f'Критические значения:')
    for key, value in adf_result[4].items():
        print(f'\t{key}: {value:.3f}')

    if adf_result[1] < 0.05:
        print(" Ряд стационарен (p-value < 0.05) - можно использовать для прогнозирования")
    else:
        print(" Ряд нестационарен (p-value >= 0.05) - требуется преобразование")

    return adf_result

# Проверяем исходный ряд
adf_original = check_stationarity(monthly_ratings, "Среднемесячный рейтинг")

# Если ряд нестационарен, пробуем взять разность
if adf_original[1] >= 0.05:
    print("\n Пробуем взять первую разность для стабилизации ряда...")
    monthly_ratings_diff = monthly_ratings.diff().dropna()
    check_stationarity(monthly_ratings_diff, "Ряд после взятия первой разности")

# ============================================================================
# ШАГ 4: АВТОКОРРЕЛЯЦИЯ (для определения параметров ARIMA)
# ============================================================================
print("\n" + "="*60)
print("ШАГ 4: АНАЛИЗ АВТОКОРРЕЛЯЦИИ")
print("="*60)

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

# ACF график
plot_acf(monthly_ratings.dropna(), lags=20, ax=axes[0])
axes[0].set_title('Автокорреляционная функция (ACF)')

# PACF график
plot_pacf(monthly_ratings.dropna(), lags=20, ax=axes[1])
axes[1].set_title('Частная автокорреляционная функция (PACF)')

plt.tight_layout()
plt.show()

# ============================================================================
# ШАГ 5: МЕТОД ХОЛЬТА-УИНТЕРСА
# ============================================================================
print("\n" + "="*60)
print("ШАГ 5: ПРОГНОЗИРОВАНИЕ МЕТОДОМ ХОЛЬТА-УИНТЕРСА")
print("="*60)

# Разделение на train/test (последние 20% данных для теста)
test_size = int(len(monthly_ratings) * 0.2)
train_size = len(monthly_ratings) - test_size

train = monthly_ratings[:train_size]
test = monthly_ratings[train_size:]

print(f"Обучающая выборка: {len(train)} наблюдений ({train.index[0].strftime('%Y-%m')} - {train.index[-1].strftime('%Y-%m')})")
print(f"Тестовая выборка: {len(test)} наблюдений ({test.index[0].strftime('%Y-%m')} - {test.index[-1].strftime('%Y-%m')})")

# Обучение модели Holt-Winters
try:
    hw_model = ExponentialSmoothing(
        train,
        seasonal_periods=12,  # Годовая сезонность
        trend='add',
        seasonal='add',
        initialization_method='estimated'
    ).fit()
    
    print(f"\nПараметры модели HW:")
    print(f"Alpha (сглаживание уровня): {hw_model.params['smoothing_level']:.4f}")
    print(f"Beta (сглаживание тренда): {hw_model.params['smoothing_trend']:.4f}")
    print(f"Gamma (сглаживание сезонности): {hw_model.params['smoothing_seasonal']:.4f}")
    
    # Прогноз
    hw_forecast = hw_model.forecast(len(test))
    
    # Оценка качества
    hw_mse = mean_squared_error(test, hw_forecast)
    hw_rmse = np.sqrt(hw_mse)
    hw_r2 = r2_score(test, hw_forecast)
    hw_mape = np.mean(np.abs((test.values - hw_forecast.values) / test.values)) * 100
    
    print(f"\n📊 Метрики качества HW:")
    print(f"MSE: {hw_mse:.6f}")
    print(f"RMSE: {hw_rmse:.6f}")
    print(f"R²: {hw_r2:.6f}")
    print(f"MAPE: {hw_mape:.2f}%")
    
    # Интерпретация R²
    if hw_r2 > 0.7:
        print(" R² > 0.7 - модель хорошо описывает данные")
    elif hw_r2 > 0.5:
        print(" R² > 0.5 - модель удовлетворительно описывает данные")
    else:
        print(" R² < 0.5 - модель плохо описывает данные")
    
except Exception as e:
    print(f"❌ Ошибка при обучении HW модели: {e}")
    # Создаем заглушку для продолжения
    hw_forecast = pd.Series([train.mean()] * len(test), index=test.index)
    hw_mse = hw_rmse = hw_r2 = hw_mape = 0

# ============================================================================
# ШАГ 6: МОДЕЛЬ ARIMA (вместо Prophet)
# ============================================================================
print("\n" + "="*60)
print("ШАГ 6: ПРОГНОЗИРОВАНИЕ С ПОМОЩЬЮ ARIMA")
print("="*60)

# Если ряд нестационарен, берем разность
if adf_original[1] >= 0.05:
    train_for_arima = train.diff().dropna()
    d_param = 1
else:
    train_for_arima = train
    d_param = 0

try:
    # Простая модель ARIMA(1, d, 1) - можно подбирать параметры
    arima_model = ARIMA(train, order=(1, d_param, 1))
    arima_fitted = arima_model.fit()
    
    print(f"\nПараметры модели ARIMA(1,{d_param},1):")
    print(arima_fitted.summary().tables[1])
    
    # Прогноз
    arima_forecast = arima_fitted.forecast(len(test))
    arima_forecast = pd.Series(arima_forecast, index=test.index)
    
    # Оценка качества
    arima_mse = mean_squared_error(test, arima_forecast)
    arima_rmse = np.sqrt(arima_mse)
    arima_r2 = r2_score(test, arima_forecast)
    arima_mape = np.mean(np.abs((test.values - arima_forecast.values) / test.values)) * 100
    
    print(f"\n Метрики качества ARIMA:")
    print(f"MSE: {arima_mse:.6f}")
    print(f"RMSE: {arima_rmse:.6f}")
    print(f"R²: {arima_r2:.6f}")
    print(f"MAPE: {arima_mape:.2f}%")
    
except Exception as e:
    print(f" Ошибка при обучении ARIMA: {e}")
    arima_forecast = pd.Series([train.mean()] * len(test), index=test.index)
    arima_mse = arima_rmse = arima_r2 = arima_mape = 0

# ============================================================================
# ШАГ 7: ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ
# ============================================================================
print("\n" + "="*60)
print("ШАГ 7: ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ")
print("="*60)

fig, axes = plt.subplots(2, 2, figsize=(16, 10))

# График 1: Сравнение прогнозов
axes[0, 0].plot(train.index, train, label='Обучающая выборка', color='blue', linewidth=2, alpha=0.7)
axes[0, 0].plot(test.index, test, label='Реальные значения (тест)', color='green', linewidth=2)
axes[0, 0].plot(test.index, hw_forecast, label='Хольта-Уинтерса', color='red', linestyle='--', linewidth=2)
axes[0, 0].plot(test.index, arima_forecast, label='ARIMA', color='orange', linestyle=':', linewidth=2)
axes[0, 0].set_title('Сравнение прогнозов')
axes[0, 0].set_xlabel('Дата')
axes[0, 0].set_ylabel('Средний рейтинг')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# График 2: Остатки HW
axes[0, 1].plot(test.index, test - hw_forecast, marker='o', linestyle='-', markersize=4, color='red', alpha=0.7)
axes[0, 1].axhline(y=0, color='black', linestyle='-', linewidth=1)
axes[0, 1].axhline(y=(test - hw_forecast).mean(), color='red', linestyle='--', label=f'Среднее: {(test - hw_forecast).mean():.4f}')
axes[0, 1].fill_between(test.index, 
                        (test - hw_forecast).mean() - 2*(test - hw_forecast).std(),
                        (test - hw_forecast).mean() + 2*(test - hw_forecast).std(),
                        alpha=0.2, color='gray')
axes[0, 1].set_title('Остатки модели Хольта-Уинтерса')
axes[0, 1].set_xlabel('Дата')
axes[0, 1].set_ylabel('Остатки')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# График 3: Остатки ARIMA
axes[1, 0].plot(test.index, test - arima_forecast, marker='o', linestyle='-', markersize=4, color='orange', alpha=0.7)
axes[1, 0].axhline(y=0, color='black', linestyle='-', linewidth=1)
axes[1, 0].axhline(y=(test - arima_forecast).mean(), color='red', linestyle='--', label=f'Среднее: {(test - arima_forecast).mean():.4f}')
axes[1, 0].fill_between(test.index,
                        (test - arima_forecast).mean() - 2*(test - arima_forecast).std(),
                        (test - arima_forecast).mean() + 2*(test - arima_forecast).std(),
                        alpha=0.2, color='gray')
axes[1, 0].set_title('Остатки модели ARIMA')
axes[1, 0].set_xlabel('Дата')
axes[1, 0].set_ylabel('Остатки')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# График 4: Сравнение метрик
metrics_df = pd.DataFrame({
    'Метод': ['Хольта-Уинтерса', 'ARIMA'],
    'RMSE': [hw_rmse, arima_rmse],
    'R²': [hw_r2, arima_r2]
})
metrics_df_melted = pd.melt(metrics_df, id_vars=['Метод'], var_name='Метрика', value_name='Значение')

sns.barplot(data=metrics_df_melted, x='Метрика', y='Значение', hue='Метод', ax=axes[1, 1])
axes[1, 1].set_title('Сравнение метрик качества')
axes[1, 1].set_ylabel('Значение')
axes[1, 1].legend()

plt.tight_layout()
plt.show()

# ============================================================================
# ШАГ 8: ИТОГОВОЕ СРАВНЕНИЕ И ВЫВОДЫ
# ============================================================================
print("\n" + "="*60)
print("ШАГ 8: ИТОГОВОЕ СРАВНЕНИЕ МЕТОДОВ")
print("="*60)

comparison = pd.DataFrame({
    'Метод': ['Хольта-Уинтерса', 'ARIMA'],
    'MSE': [hw_mse, arima_mse],
    'RMSE': [hw_rmse, arima_rmse],
    'R²': [hw_r2, arima_r2],
    'MAPE (%)': [hw_mape, arima_mape]
})

print("\nСравнительная таблица метрик:")
print(comparison.to_string(index=False))

# Определяем лучший метод
if hw_rmse < arima_rmse:
    best_method = "Хольта-Уинтерса"
    best_rmse = hw_rmse
else:
    best_method = "ARIMA"
    best_rmse = arima_rmse

print(f"\n Лучший метод по RMSE: {best_method} (RMSE = {best_rmse:.6f})")

# Интерпретация результатов
print("\n ВЫВОДЫ:")
print("1. Метод Хольта-Уинтерса хорошо работает с данными, имеющими сезонность.")
print("2. Модели ARIMA подходят для рядов с автокорреляцией.")
print(f"3. Коэффициент детерминации R² = {max(hw_r2, arima_r2):.3f} означает, что")

if max(hw_r2, arima_r2) > 0.7:
    print("   модель объясняет более 70% дисперсии - отличный результат!")
elif max(hw_r2, arima_r2) > 0.5:
    print("   модель объясняет более 50% дисперсии - удовлетворительный результат.")
elif max(hw_r2, arima_r2) > 0.3:
    print("   модель объясняет более 30% дисперсии - слабый результат.")
else:
    print("   модель объясняет менее 30% дисперсии - требуется улучшение модели.")

# Прогноз на будущее (с помощью лучшей модели)
print("\n ПРОГНОЗ НА БУДУЩЕЕ:")
if best_method == "ARIMA" and 'arima_fitted' in locals():
    try:
        future_arima = arima_fitted.forecast(6)
        future_dates = pd.date_range(start=monthly_ratings.index[-1] + pd.DateOffset(months=1), periods=6, freq='M')
        print("\nПрогноз среднего рейтинга на следующие 6 месяцев (ARIMA):")
        for date, value in zip(future_dates, future_arima):
            print(f"{date.strftime('%Y-%m')}: {value:.3f}")
    except:
        print("Не удалось сделать прогноз ARIMA")
        
elif best_method == "Хольта-Уинтерса" and 'hw_model' in locals():
    try:
        future_hw = hw_model.forecast(6)
        future_dates = pd.date_range(start=monthly_ratings.index[-1] + pd.DateOffset(months=1), periods=6, freq='M')
        print("\nПрогноз среднего рейтинга на следующие 6 месяцев (Хольта-Уинтерса):")
        for date, value in zip(future_dates, future_hw):
            print(f"{date.strftime('%Y-%m')}: {value:.3f}")
    except:
        print("Не удалось сделать прогноз HW")

print("\n" + "="*60)
print(" АНАЛИЗ ЗАВЕРШЕН")
print("="*60)
