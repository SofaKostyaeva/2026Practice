import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math

np.random.seed(42)
generated_data = np.random.randint(-10000, 10001, size=1000)
original_series = pd.Series(generated_data, name='original_values')

print("Первые 10 элементов сгенерированной Series:")
print(original_series.head(10))
print(f"\nОбщее количество элементов: {len(original_series)}")
print(f"Тип данных: {original_series.dtype}")
print(f"Диапазон значений: от {original_series.min()} до {original_series.max()}")

output_filename = 'generated_data.csv'
original_series.to_csv(output_filename, header=True)

import os
if os.path.exists(output_filename):
    file_size = os.path.getsize(output_filename)
    print(f"Файл '{output_filename}' успешно сохранён. Размер: {file_size} байт")

loaded_series = pd.read_csv(output_filename, index_col=0)
loaded_series = loaded_series.squeeze()
print("\nПервые 5 элементов после загрузки из CSV:")
print(loaded_series.head())

missing_count = original_series.isnull().sum()
print(f"\nКоличество пропущенных значений: {missing_count}")

duplicate_count = original_series.duplicated().sum()
print(f"Количество дублирующихся значений: {duplicate_count}")

print(f"Тип данных элементов Series: {original_series.dtype}")

expected_min, expected_max = -10000, 10000
outliers = original_series[(original_series < expected_min) | (original_series > expected_max)]
print(f"Количество значений вне заданного диапазона: {len(outliers)}")

print("\nСтатистика после проверки данных:")
print(original_series.describe())

data_series = original_series
print("\n=== Сведения о Dataset ===")
print(f"Тип объекта: {type(data_series)}")
print(f"Количество элементов: {len(data_series)}")
print(f"Тип данных элементов: {data_series.dtype}")
print(f"Первые 5 элементов:\n{data_series.head()}")
print(f"Последние 5 элементов:\n{data_series.tail()}")

min_value = data_series.min()
print(f"\nМинимальное значение в наборе данных: {min_value}")
min_value_python = min(data_series)
print(f"Минимальное значение (функция min Python): {min_value_python}")

duplicate_count = data_series.duplicated().sum()
print(f"Количество дублирующихся элементов (повторных вхождений): {duplicate_count}")
unique_count = data_series.nunique()
print(f"Количество уникальных значений: {unique_count}")
print(f"Из них повторяющихся (логическая проверка): {len(data_series) - unique_count}")
duplicated_values = data_series[data_series.duplicated()].unique()[:5]
print(f"Примеры повторяющихся значений: {duplicated_values}")

max_value = data_series.max()
print(f"\nМаксимальное значение в наборе данных: {max_value}")
max_index = data_series.idxmax()
print(f"Индекс максимального элемента: {max_index} (значение: {data_series[max_index]})")
data_with_outlier = pd.concat([data_series, pd.Series([20000])])
print(f"Максимум после добавления выброса 20000: {data_with_outlier.max()}")

total_sum = data_series.sum()
print(f"\nСумма всех элементов: {total_sum}")
mean_via_sum = total_sum / len(data_series)
print(f"Среднее арифметическое (через сумму): {mean_via_sum}")
print(f"Среднее арифметическое (через .mean()): {data_series.mean()}")
sum_of_squares = (data_series ** 2).sum()
print(f"Сумма квадратов: {sum_of_squares}")

std_dev_pop = data_series.std(ddof=0)
print(f"Среднеквадратическое отклонение (генеральное, ddof=0): {std_dev_pop:.4f}")

plt.figure(figsize=(12, 5), dpi=100)
plt.plot(data_series.index, data_series.values, 
         color='#1f77b4', linewidth=0.8, alpha=0.7, label='Исходные данные')
plt.axhline(y=0, color='red', linestyle='--', linewidth=0.8, alpha=0.6, label='Нулевая отметка')
plt.title('Линейный график сгенерированных случайных данных\n(1000 точек, диапазон -10000…10000)', 
          fontsize=14, fontweight='bold')
plt.xlabel('Индекс элемента', fontsize=12)
plt.ylabel('Значение', fontsize=12)
plt.grid(True, linestyle=':', alpha=0.4)
plt.legend(loc='upper right')
plt.tight_layout()
plt.show()

rounded_series = data_series.apply(lambda x: round(x, -2))
print("\n=== Статистика округления ===")
print(f"Исходный диапазон: [{data_series.min()}, {data_series.max()}]")
print(f"Округлённый диапазон: [{rounded_series.min()}, {rounded_series.max()}]")
print(f"Уникальных округлённых значений: {rounded_series.nunique()}")

plt.figure(figsize=(12, 5), dpi=100)
n, bins, patches = plt.hist(rounded_series, bins=40, edgecolor='black', 
                            color='#2ca02c', alpha=0.7, rwidth=0.9)
mean_rounded = rounded_series.mean()
median_rounded = rounded_series.median()
plt.axvline(mean_rounded, color='red', linestyle='--', linewidth=1.5, label=f'Среднее ({mean_rounded:.0f})')
plt.axvline(median_rounded, color='blue', linestyle='--', linewidth=1.5, label=f'Медиана ({median_rounded:.0f})')
plt.title('Гистограмма распределения значений после округления до сотен', fontsize=14, fontweight='bold')
plt.xlabel('Округлённые значения (сотни)', fontsize=12)
plt.ylabel('Частота', fontsize=12)
plt.grid(True, axis='y', linestyle=':', alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()

df = pd.DataFrame({'original': data_series})
sorted_asc = data_series.sort_values().reset_index(drop=True)
sorted_desc = data_series.sort_values(ascending=False).reset_index(drop=True)
df['sorted_ascending'] = sorted_asc
df['sorted_descending'] = sorted_desc

print("\n=== Информация о DataFrame ===")
print(df.info())
print("\nПервые 10 строк DataFrame:")
print(df.head(10))
print(f"\nМинимум в 'sorted_ascending': {df['sorted_ascending'].iloc[0]} (должен быть {data_series.min()})")
print(f"Максимум в 'sorted_ascending': {df['sorted_ascending'].iloc[-1]} (должен быть {data_series.max()})")
print(f"Минимум в 'sorted_descending': {df['sorted_descending'].iloc[-1]} (должен быть {data_series.min()})")
print(f"Максимум в 'sorted_descending': {df['sorted_descending'].iloc[0]} (должен быть {data_series.max()})")
print("\nСтатистика по DataFrame:")
print(df.describe())

plt.figure(figsize=(12, 6), dpi=100)
plt.plot(df['sorted_ascending'], label='По возрастанию', color='#d62728', linewidth=1.2, alpha=0.8)
plt.plot(df['sorted_descending'], label='По убыванию', color='#9467bd', linewidth=1.2, alpha=0.8)
plt.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
plt.axhline(y=data_series.mean(), color='orange', linestyle='--', linewidth=1, 
            label=f'Среднее ({data_series.mean():.0f})')
plt.axhline(y=data_series.median(), color='green', linestyle=':', linewidth=1, 
            label=f'Медиана ({data_series.median():.0f})')
plt.fill_between(range(len(df)), df['sorted_ascending'], df['sorted_descending'], 
                 color='gray', alpha=0.1)
plt.title('Сравнение отсортированных рядов (возрастание и убывание)', 
          fontsize=14, fontweight='bold')
plt.xlabel('Позиция в отсортированном списке (0 = минимум/максимум)', fontsize=12)
plt.ylabel('Значение', fontsize=12)
plt.grid(True, linestyle=':', alpha=0.4)
plt.legend(loc='best')
plt.tight_layout()
plt.show()

correlation = df['sorted_ascending'].corr(df['sorted_descending'])
print(f"\nКоэффициент корреляции Пирсона между возрастающим и убывающим рядами: {correlation}")