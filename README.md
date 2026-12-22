# LDPC design

Генерация протографов LDPC-кодов алгоритмом PEG (Progressive Edge Growth)
и расчёт эволюции плотности (Density Evolution, DE) для декодирования методом
распространения доверия (BP) в двоичном канале со стираниями (BEC) и декодерами
Gallager A и B в двоичном симметричном канале (BSC).

## Быстрый старт

Из корня проекта подключи сабмодули и установи зависимости. Генератор использует
реализацию PEG из сабмодуля `ldpc-for-flash-memory`.

```sh
git submodule update --init --recursive
python -m pip install -r requirements.txt
```

### Построить матрицу протографа

```sh
python ldpc_protograph/ldpc_de_bec/generate_protograph.py
```

Размер и степень столбцов задаются в начале файла
[`generate_protograph.py`](ldpc_protograph/ldpc_de_bec/generate_protograph.py).

| Параметр | Значение | По умолчанию |
| --- | --- | ---: |
| `K` | Число строк (проверочных узлов) | 5 |
| `N` | Число столбцов (переменных узлов) | 10 |
| `L` | Число единиц в каждом столбце, от `1` до `K` | 3 |

С текущими параметрами скрипт создаёт файл
`ldpc_protograph/ldpc_de_bec/data/protograph/peg_5x10_l3.txt`. Матрица сохраняется
как текст с пробелами между элементами.

### Подобрать протограф и сравнить кривые

Для подбора и построения графиков установи зависимости BEC и Matplotlib.

```sh
python -m pip install -r ldpc_protograph/ldpc_de_bec/requirements.txt matplotlib
python ldpc_protograph/ldpc_de_bec/optimize_protograph.py --rows 5 --cols 10
```

Когда в `data/protograph/` появятся `optimaz_5x10.txt` и `peg_5x10_l3.txt`,
запусти ячейки [analisis_podb.ipynb](ldpc_protograph/ldpc_de_bec/analisis_podb.ipynb)
сверху вниз. Для экспериментальной части нужен `g++` или `clang++` с поддержкой C++17.
В [analysis.ipynb](ldpc_protograph/ldpc_de_bec/analysis.ipynb) имена исходных матриц
также задаются в ячейке настроек.

Пути ниже указаны относительно `ldpc_protograph/ldpc_de_bec/`. Файлы `.gitkeep`
сохраняют структуру каталогов в Git. Матрицы, чекпоинты и результаты остаются локально.

| Каталог | Содержимое |
| --- | --- |
| `data/protograph/` | Исходные и подобранные матрицы `.txt`, чекпоинты подбора `.npz` |
| `data/theory/` | Теоретические кривые с двумя столбцами, `epsilon` и средней вероятностью стирания |
| `data/experiment/` | Число масок и сумма остаточных стираний для каждого числа стёртых битов `k` |
| `data/experiment/monte_carlo/` | Кривые, полученные прямым моделированием канала |

### Запустить Density Evolution для BEC

Запусти Python из корня проекта и загрузи матрицу, созданную на предыдущем шаге.

```python
import numpy as np

from ldpc_protograph.ldpc_de_bec.density_evolution import DensityEvolution

H = np.loadtxt("ldpc_protograph/ldpc_de_bec/data/protograph/peg_5x10_l3.txt", ndmin=2)
de = DensityEvolution(epsilon=0.5, protograph=H, iterations=50)
p, q = de.de()

print(p.shape, q.shape)  # (5, 10) (5, 10)
```

## Входные данные и результаты DE для BEC

- `protograph` — непустая двумерная матрица `H` со значениями от `0` до `1`
  и хотя бы одним ненулевым элементом. Значения `0` и `1` задают отсутствие
  и наличие ребра. Дробное значение задаёт независимую вероятность наличия
  ребра в релаксированном протографе.
- `epsilon` — вероятность стирания символа в канале, от `0` до `1`.
- `iterations` — неотрицательное целое число итераций BP, по умолчанию `50`.

`de()` возвращает результат последней итерации массивами формы `H`.

| Массив | Значение элемента `[i, j]` |
| --- | --- |
| `p` | Апостериорная вероятность стирания символа `j`, повторённая на всех его рёбрах. |
| `q` | Вероятность стирания в сообщении от проверочного узла `i` к переменному узлу `j`. |

Позиции `H[i, j] = 0` заполнены служебными нулями. Для изолированного символа
вероятность стирания равна `epsilon`. При `iterations=0` массив `p` содержит
`epsilon` на рёбрах, а `q` равно `None`.

Вычисления выполняются в логарифмах. Вызов `de.de(return_logs=True)` возвращает
натуральные логарифмы вероятностей, где нулевой вероятности соответствует `-inf`.
При `return_edge_messages=True` третьим массивом возвращаются итоговые сообщения
от переменных узлов к проверочным.

## Density Evolution для Gallager A и B в BSC

```python
import torch

from ldpc_protograph.ldpc_de_bsc.density_evolution import GallagerA, GallagerB

H = torch.full((2, 2), 0.5, dtype=torch.float64, requires_grad=True)
ber_a = GallagerA(H, tau=0.1, iterations=2).de()  # [0.1, 0.053, 0.04590625]
ber_b = GallagerB(H, tau=0.1, iterations=2).de()  # [0.1, 0.072, 0.06034375]
```

Итоговый BER находится в `ber_a[-1]` или `ber_b[-1]`. Если веса заданы
тензором с `requires_grad=True`, градиент по ним можно получить через PyTorch.

```python
gradient, = torch.autograd.grad(ber_a[-1], H)
```

Каждый вес `H[c, v]` задаёт независимую вероятность присутствия ребра.
`tau` — вероятность ошибки канала от `0` до `0.5`. Метод `de()` возвращает
тензор среднего BER по символам после каждой из `iterations` итераций,
начиная с `tau` до декодирования. Списки и массивы NumPy можно передавать
как раньше. Для вещественных тензоров сохраняются тип и устройство входа.

Gallager A меняет принятый бит, если есть хотя бы одна присутствующая проверка
и все присутствующие проверки с ним не согласны. Gallager B выбирает порог
переключения с минимальной вероятностью ошибки среди значений от единицы до
числа учитываемых рёбер с ненулевым весом. Изолированный символ сохраняет
принятое значение в обоих случаях.

У Gallager B градиент соответствует выбранному порогу при фиксированном
наборе рёбер с положительным весом. В точках смены порога или набора рёбер
эта зависимость может быть негладкой.

### Оптимизация протографа для Gallager A (`ldpc_protograph/ldpc_de_bsc/gallager_a/`)

Скрипты, блокноты и локальные результаты оптимизации для Gallager A вынесены в
каталог [`ldpc_protograph/ldpc_de_bsc/gallager_a/`](ldpc_protograph/ldpc_de_bsc/gallager_a/):
- [optimization.ipynb](ldpc_protograph/ldpc_de_bsc/gallager_a/optimization.ipynb) — градиентный спуск с `clip` по весам рёбер.
- [basin_hopping.ipynb](ldpc_protograph/ldpc_de_bsc/gallager_a/basin_hopping.ipynb) — basin-hopping с локальным Adam и проекцией весов на `[0, 1]`.
- [basin_hopping_logit.ipynb](ldpc_protograph/ldpc_de_bsc/gallager_a/basin_hopping_logit.ipynb) — basin-hopping с локальным Adam по логитам рёбер (`parameterization="logit"`).

В блокнотах для basin-hopping можно задать начальную матрицу, число цепочек
и параметры мутации и отжига. Все цепочки стартуют из лучшей пары весов и
двоичной матрицы, найденной общим начальным запуском Adam. На каждом раунде
переворачиваются случайные рёбра, затем Adam уточняет кандидата по логарифму BER
релаксированной матрицы. Для решения о переходе используется BER двоичной
матрицы. Лучший найденный протограф сохраняется отдельно от текущих состояний
цепочек.

Параметр `workers` задаёт число параллельных процессов. При `adam_steps=0`
получается поиск с переворотами и отжигом без локального спуска. API доступен
через `ldpc_protograph.ldpc_de_bsc.gallager_a.optimize_basin_hopping.optimize_protograph`.

### CLI-утилиты для BSC

- **Оптимизация протографа градиентным спуском** (`optimize_protograph.py`):

```sh
python -m ldpc_protograph.ldpc_de_bsc.gallager_a.optimize_protograph path/to/protograph.txt \
  --tau 0.045 --iterations 50 --steps 100 --output-dir data/optimization
```

- **Расчёт кривой BER по DE для двоичного протографа** (`ber_curve.py`, сохраняет TSV с колонками `tau`, `ber`, `n_iterations`):

```sh
python -m ldpc_protograph.ldpc_de_bsc.gallager_a.ber_curve path/to/protograph.txt \
  --tau-range 0.020 0.066 --points 461 --iterations 50 --output data/ber_curve.tsv
```

### Оптимизация протографа для Gallager B (`ldpc_protograph/ldpc_de_bsc/gallager_b/`)

Для Gallager B используется отдельный каталог [`ldpc_protograph/ldpc_de_bsc/gallager_b/`](ldpc_protograph/ldpc_de_bsc/gallager_b/):
- [continuation_basin_hopping.ipynb](ldpc_protograph/ldpc_de_bsc/gallager_b/continuation_basin_hopping.ipynb) (и модуль `optimize_continuation_basin_hopping.py`) — basin-hopping с $\tau$-continuation и локальным Adam (основной оптимизатор для Gallager B).
- `ber_curve.py` — CLI-утилита расчёта кривой BER по DE (`python -m ldpc_protograph.ldpc_de_bsc.gallager_b.ber_curve`).
- [find_thresholds.ipynb](ldpc_protograph/ldpc_de_bsc/gallager_b/find_thresholds.ipynb) (и CLI `find_thresholds.py`) — подбор оптимальных порогов DE для готовой двоичной матрицы под целевой BER (`target_ber`, по умолчанию `1e-6`) или при заданном `tau`.

```sh
python -m ldpc_protograph.ldpc_de_bsc.gallager_b.find_thresholds path/to/protograph.txt \
  --iterations 20 --target-ber 1e-6
```
