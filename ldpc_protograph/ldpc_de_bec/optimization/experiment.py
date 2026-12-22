"""Запуск C++17 из ноутбуков BEC. Сохраняет каждую точку сетки LR отдельно.

Имя каталога зависит от начальных весов, параметров и исходников C++.
Графики читают готовые числа из NPZ. При изменении сетки ε пересчитываются
только кривые, а при увеличении лимита перебора повторно используются веса.
"""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
import json
import os
import shutil
import subprocess

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator
import numpy as np

if __package__ == "optimization":
    from density_evolution import binary_log_ber
else:
    from ..density_evolution import binary_log_ber


SOURCE = Path(__file__).resolve().parent
DATA = SOURCE.parent / "data"


def _save(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            writer(stream)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _cached(path, compute):
    if not path.exists():
        values = compute()
        _save(path, lambda stream: np.savez_compressed(stream, **values))
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def _key(settings):
    return sha256(json.dumps(settings, sort_keys=True, allow_nan=False).encode()).hexdigest()[:16]


class Experiment:
    def __init__(self, method, *, rows, cols, epsilon, iterations, seed, learning_rates,
                 initial_matrix=None, max_candidates=4096, **options):
        if method not in ("gd", "basin"):
            raise ValueError("Метод должен быть gd или basin")
        if min(rows, cols, iterations, max_candidates) < 1 or not 0 < epsilon <= 1:
            raise ValueError("Проверьте размер, глубину DE, лимит перебора и ε")
        if not 0 <= seed < 2**32:
            raise ValueError("Задайте seed от 0 до 2**32 − 1")
        self.rates = tuple(dict.fromkeys(map(float, learning_rates)))
        if not self.rates or not all(0 < lr < np.inf for lr in self.rates):
            raise ValueError("Задайте хотя бы одно положительное конечное значение LR")
        self.method, self.epsilon, self.iterations = method, epsilon, iterations
        self.limit = max_candidates
        if initial_matrix is None:
            rng = np.random.default_rng(seed)
            initial = np.clip(rng.normal(0.5, 0.1, (rows, cols)), 0, 1)
        elif isinstance(initial_matrix, (str, Path)):
            initial = np.loadtxt(initial_matrix, ndmin=2)
        else:
            initial = np.array(initial_matrix, dtype=float)
        if initial.shape != (rows, cols) or not np.all((0 <= initial) & (initial <= 1)):
            raise ValueError(f"Нужна матрица {rows} × {cols} с весами в [0, 1]")
        self.initial = initial
        self.start = (initial >= 0.5).astype(int)
        self.settings = dict(method=method, rows=rows, cols=cols, seed=seed,
                             epsilon=epsilon, iterations=iterations, **options)
        if method == "gd":
            names = ("epsilon_start", "epsilon_step", "target_ber", "max_epochs", "patience")
        else:
            names = ("rounds", "chains", "adam_steps", "start_flips", "end_flips",
                     "start_temperature", "end_temperature", "parameterization")
            if options.get("parameterization") not in ("clip", "logit"):
                raise ValueError("Выберите clip или logit")
        if set(options) != set(names):
            raise ValueError(f"Проверьте параметры {set(options) ^ set(names)}")
        for key in ("rows", "cols", "iterations", "seed", "rounds", "chains", "adam_steps",
                    "start_flips", "end_flips", "max_epochs", "patience"):
            if key in self.settings and type(self.settings[key]) is not int:
                raise ValueError(f"{key} должен быть целым числом")
        if type(max_candidates) is not int or max_candidates >= 2**64:
            raise ValueError("max_candidates должен быть положительным целым числом до 2**64")
        self.arguments = [options[name] for name in names]
        if method == "basin":
            self.arguments.insert(-1, seed)
        files = ["experiment.cpp", "trainable_density_evolution.hpp",
                 "optimize_protograph.hpp", "basin_hooping.hpp"]
        version = sha256(b"".join((SOURCE / name).read_bytes() for name in files)).hexdigest()
        self.settings.update(source=version, initial_sha256=sha256(initial.tobytes()).hexdigest())
        self.directory = DATA / "optimization" / "notebooks" / method / _key(self.settings)
        self._build = None

    def _compile(self):
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler and os.name == "nt":
            compiler = shutil.which("g++", path="C:/msys64/ucrt64/bin")
        if not compiler:
            raise RuntimeError("Для нового расчёта нужен g++ или clang++ с поддержкой C++17")
        self._build = TemporaryDirectory()
        self._exe = Path(self._build.name) / ("run.exe" if os.name == "nt" else "run")
        self._env = os.environ.copy()
        self._env["PATH"] = str(Path(compiler).parent) + os.pathsep + self._env.get("PATH", "")
        cmd = [compiler, "-std=c++17", "-O3", str(SOURCE / "experiment.cpp"), "-o", str(self._exe)]
        process = subprocess.run(cmd, env=self._env, capture_output=True, text=True, errors="replace")
        if process.returncode:
            self._build.cleanup()
            self._build = None
            raise RuntimeError(process.stderr)

    def _run(self, mode, matrix, *args):
        if self._build is None:
            self._compile()
        values = [mode, *matrix.shape, self.iterations, self.epsilon, *matrix.flat, *args]
        process = subprocess.run([str(self._exe)], input=" ".join(map(str, values)) + "\n",
                                 env=self._env, capture_output=True, text=True)
        if process.returncode:
            raise RuntimeError(f"C++ · {mode} · {process.stderr.strip()}")
        return np.fromstring(process.stdout, sep=" ")

    def _train(self, lr):
        values = self._run("train", self.initial, lr, *self.arguments)
        size = self.initial.size
        return dict(weights=values[:size].reshape(self.initial.shape),
                    history=values[size:].reshape(-1, 4))

    def _candidate(self, lr):
        shape, size = self.initial.shape, self.initial.size
        if self.method == "gd":
            saved = _cached(self.directory / f"weights_{lr}.npz", lambda: self._train(lr))
            weights = saved["weights"]
            count = 2 ** int(np.count_nonzero((weights > 0) & (weights < 1)))
            if count > self.limit:
                # Полный перебор явно отличаем от оценки округлённой матрицы.
                binary = (weights >= 0.5).astype(int)
                score = self._run("curve", binary, 1, self.epsilon)[0]
                selection = "округление"
            else:
                result = self._run("select", weights, self.limit)
                binary, score = result[:size].reshape(shape), result[size]
                selection = f"перебор · {count}"
            return dict(**saved, binary=binary, score=score, selection=selection)
        values = self._run("basin", self.initial, lr, *self.arguments)
        binary, score = values[:size].reshape(shape), values[size]
        weights = values[size+1:2*size+1].reshape(shape)
        current, best = values[2*size+1:].reshape(2, self.settings["chains"], self.settings["rounds"] + 1)
        return dict(weights=weights, binary=binary, score=score, current=current, best=best,
                    selection="лучший в цепях")

    def _path(self, lr):
        suffix = f"_{self.limit}" if self.method == "gd" else ""
        return self.directory / f"lr_{lr}{suffix}.npz"

    def status(self):
        done = sum(self._path(lr).is_file() for lr in self.rates)
        rows, cols = self.initial.shape
        print(f"{rows} × {cols}   ·   ε = {self.epsilon:g}   ·   {self.iterations} итераций DE"
              f"   ·   сохранено {done} из {len(self.rates)} вариантов LR")

    def search(self):
        results = []
        for lr in self.rates:
            path = self._path(lr)
            if not path.exists():
                print(f"Расчёт C++  ·  LR = {lr:g}", flush=True)
            data = _cached(path, lambda: dict(**self._candidate(lr), lr=lr, initial=self.initial,
                                              settings=json.dumps(self.settings, sort_keys=True)))
            if not np.isin(data["binary"], [0, 1]).all() or np.isnan(data["score"]):
                raise ValueError(f"Некорректный результат в {path}")
            results.append(data)
        return results

    def winner(self):
        return min(self.search(), key=lambda item: float(item["score"]))

    def verify(self):
        result = self.winner()
        matrix = result["binary"].astype(int)
        score = binary_log_ber(matrix, self.epsilon, self.iterations)
        np.testing.assert_allclose(score, result["score"], rtol=1e-9, atol=1e-11)
        start = binary_log_ber(self.start, self.epsilon, self.iterations)
        return start, score

    def report(self):
        rows = ["| Начальный LR | log₁₀(BER) | Рёбра | Выбор матрицы |",
                "| ---: | ---: | ---: | :--- |"]
        winner = self.winner()
        for result in self.search():
            rate = f"{float(result['lr']):g}"
            if result["lr"] == winner["lr"]:
                rate = f"**{rate}**"
            score = float(result["score"]) / np.log(10)
            selection = str(result["selection"])
            if selection == "округление":
                count = int(result["history"][-1, 3])
                selection += f" · 2^{count} > {self.limit}"
            rows.append(f"| {rate} | {score:.8g} | {int(result['binary'].sum())} | {selection} |")
        return "\n".join(rows)

    def curve(self, grid):
        matrix = self.winner()["binary"].astype(int)
        grid = np.asarray(grid, dtype=float)
        if grid.ndim != 1 or grid.size < 2 or not np.all((grid >= 0) & (grid <= 1)) or not np.all(np.diff(grid) > 0):
            raise ValueError("Нужна возрастающая сетка ε в [0, 1]")
        grid = np.union1d(grid, [self.epsilon])
        path = self.directory / ("curve_" + _key([matrix.tolist(), grid.tolist()]) + ".npz")

        def calculate():
            start = self._run("curve", self.start, grid.size, *grid)
            final = self._run("curve", matrix, grid.size, *grid)
            return dict(epsilon=grid, start=start, final=final)

        return _cached(path, calculate)

    def export(self):
        self.verify()
        result = self.winner()
        matrix = result["binary"].astype(int)
        rows, cols = matrix.shape
        key = _key([self.settings, self.rates, self.limit, matrix.tolist()])
        prefix = "optimaz" if self.method == "gd" else "basin_hopping"
        name = f"{prefix}_{rows}x{cols}_eps{self.epsilon:g}_{key[:10]}.txt"
        target = DATA / "protograph" / name
        _save(target, lambda stream: np.savetxt(stream, matrix, fmt="%d"))
        return target



INK = "#13304A"
TEAL = "#007D73"
ORANGE = "#CB5538"
MUTED = "#62788B"


def _axes(title, ylabel, xlabel):
    fig, ax = plt.subplots(figsize=(9.4, 3.65), layout="constrained", facecolor="white")
    ax.set_facecolor("white")
    ax.set_title(title, loc="left", color=INK, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTED, length=0, pad=6)
    ax.grid(axis="y", color="#DFE7EC")
    ax.set_axisbelow(True)
    return ax


def _log10(values):
    with np.errstate(divide="ignore"):
        return np.log10(values)


def plot_progress(experiment):
    winner = experiment.winner()
    lr = float(winner["lr"])
    if experiment.method == "gd":
        epsilon, rate, residual, fractional = winner["history"].T
        epochs = np.arange(1, len(rate) + 1)
        ax = _axes(f"Обучение весов   ·   начальный LR {lr:g}", "log₁₀(BER) для весов", "Принятая эпоха")
        ax.plot(epochs, _log10(residual / 2), color=TEAL, lw=1.8, label="Оценка на дробных весах")
        for epoch in epochs[1:][np.diff(epsilon) != 0]:
            ax.axvline(epoch, color=MUTED, ls=":", lw=1)
        right = ax.twinx()
        right.spines[:].set_visible(False)
        right.tick_params(colors=ORANGE, length=0, pad=6)
        right.set_ylabel("Дробных весов", color=ORANGE)
        right.yaxis.set_major_locator(MaxNLocator(integer=True))
        right.plot(epochs, fractional, color=ORANGE, alpha=0.75, lw=1.2)
        right.set_ylim(bottom=0)
        print(f"Последняя эпоха · ε = {epsilon[-1]:g} · LR = {rate[-1]:.5g} · дробных весов {int(fractional[-1])}")
    else:
        ax = _axes(f"Лучший результат в каждой цепи   ·   LR {lr:g}", "log₁₀(BER)", "Раунд")
        for i, scores in enumerate(winner["best"]):
            color = (TEAL, ORANGE, INK, "#8062AA")[i % 4]
            ax.step(np.arange(scores.size), scores / np.log(10), where="post",
                    label=f"Цепь {i+1}", lw=2, color=color, linestyle=("-", "--", "-.", ":")[i % 4])
        ax.legend(frameon=False, labelcolor=INK, ncol=min(4, len(winner["best"])))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.show()


def plot_matrix(experiment):
    result = experiment.winner()
    binary = result["binary"].astype(int)
    rows, cols = binary.shape
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained", facecolor="white")
    for ax, matrix, title in zip(axes, (experiment.start, binary), ("Старт после округления", "Выбранный протограф")):
        ax.imshow(matrix, cmap=ListedColormap(["#EAF0F4", TEAL]), vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"{title}  ·  {matrix.sum()} рёбер", color=INK, fontsize=11, weight="bold", pad=12)
        ax.spines[:].set_visible(False)
        ax.tick_params(which="both", length=0, colors=MUTED)
        ax.set_xlabel("Бит", color=INK)
        ax.set_ylabel("Проверка", color=INK)
        for axis, count in [(ax.xaxis, cols), (ax.yaxis, rows)]:
            ticks = np.arange(0, count, max(1, int(np.ceil(count / 15))))
            axis.set_ticks(ticks, labels=ticks + 1)
            if count <= 60:
                axis.set_ticks(np.arange(0.5, count - 1), minor=True)
        ax.grid(which="minor", color="white", lw=1.6)
        if rows <= 10 and cols <= 16:
            for i, j in zip(*matrix.nonzero()):
                ax.text(j, i, "1", color="white", ha="center", va="center", weight="bold")
    plt.show()
    print("Степени проверок", binary.sum(axis=1))
    print("Степени битов   ", binary.sum(axis=0))
    isolated = np.flatnonzero(binary.sum(axis=0) == 0) + 1
    if isolated.size:
        print("Биты без проверок", isolated)


def plot_curve(experiment, grid, lower=-15):
    curve = experiment.curve(grid)
    x = curve["epsilon"]
    ax = _axes(f"Сравнение при {experiment.iterations} итерациях DE", "log₁₀(BER)", "Вероятность стирания ε")
    for name, label, color in [("start", "Старт", MUTED), ("final", "После подбора", TEAL)]:
        y = curve[name] / np.log(10)
        ax.plot(x, y, color=color, lw=2.3, label=label)
        value = y[x == experiment.epsilon][0]
        if value >= lower:
            ax.scatter(experiment.epsilon, value, s=60, color=color, edgecolor="white", zorder=4)
    ax.set_ylim(lower, 0)
    ax.axvline(experiment.epsilon, color=ORANGE, ls="--", lw=1.4, label=f"ε = {experiment.epsilon:g}")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", labelcolor=INK)
    plt.show()
