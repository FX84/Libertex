#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Анализ сделок из CSV-отчёта Libertex, экспортированного из личного кабинета.
Скрипт:
- читает CSV с историей сделок;
- нормализует данные (типы, даты, числовые значения);
- считает базовую и расширенную статистику;
- выводит агрегаты в консоль;
- по желанию сохраняет агрегированные отчёты в отдельные CSV-файлы.
"""

import argparse
from pathlib import Path
from datetime import datetime

import pandas as pd


# --------- Парсинг аргументов командной строки ---------


def parse_args() -> argparse.Namespace:
    """Разбор аргументов CLI."""
    parser = argparse.ArgumentParser(
        description="Анализ CSV-отчёта сделок Libertex."
    )

    parser.add_argument(
        "-f",
        "--file",
        required=True,
        help="Путь к CSV-файлу с выгрузкой сделок (из личного кабинета Libertex).",
    )

    parser.add_argument(
        "-d",
        "--delimiter",
        default=",",
        help="Разделитель CSV (по умолчанию ','). Для ';' укажи -d ';'.",
    )

    parser.add_argument(
        "-e",
        "--encoding",
        default="utf-8",
        help="Кодировка файла (по умолчанию utf-8).",
    )

    parser.add_argument(
        "-o",
        "--out-dir",
        default=None,
        help="Директория для сохранения агрегированных CSV (по умолчанию не сохранять).",
    )

    parser.add_argument(
        "--date-from",
        default=None,
        help="Фильтр по дате начала (формат YYYY-MM-DD, по CloseTime).",
    )

    parser.add_argument(
        "--date-to",
        default=None,
        help="Фильтр по дате окончания (формат YYYY-MM-DD, по CloseTime, включительно).",
    )

    parser.add_argument(
        "-s",
        "--symbol",
        default=None,
        help="Фильтр по конкретному тикеру (например, BTCUSD).",
    )

    parser.add_argument(
        "--show-trades",
        action="store_true",
        help="Показать несколько строк исходных сделок после обработки.",
    )

    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Выводить дополнительную отладочную информацию.",
    )

    return parser.parse_args()


# --------- Загрузка и нормализация данных ---------


def load_data(file_path: str, delimiter: str, encoding: str, verbose: bool) -> pd.DataFrame:
    """Загрузить CSV-файл в DataFrame."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл не найден: {path}")

    if verbose:
        print(f"[INFO] Загрузка файла: {path} (delimiter='{delimiter}', encoding='{encoding}')")

    try:
        df = pd.read_csv(path, delimiter=delimiter, encoding=encoding)
    except UnicodeDecodeError as e:
        raise RuntimeError(f"Ошибка кодировки при чтении файла: {e}")
    except Exception as e:
        raise RuntimeError(f"Ошибка при чтении CSV: {e}")

    if df.empty:
        raise RuntimeError("Файл загружен, но он пустой (нет строк).")

    if verbose:
        print(f"[INFO] Загружено строк: {len(df)}")
        print(f"[INFO] Колонки: {list(df.columns)}")

    return df


def check_required_columns(df: pd.DataFrame):
    """Проверить наличие обязательных колонок."""
    required_cols = ["Symbol", "Volume", "Profit", "OpenTime", "CloseTime"]
    missing = [col for col in required_cols if col not in df.columns]

    if missing:
        raise ValueError(
            f"Отсутствуют обязательные колонки: {', '.join(missing)}. "
            f"Проверь формат CSV-выгрузки из личного кабинета Libertex."
        )


def normalize_dtypes(df: pd.DataFrame, verbose: bool) -> pd.DataFrame:
    """Нормализовать типы данных и добавить вычисляемые поля."""
    check_required_columns(df)

    # Создаём копию, чтобы не портить исходный DataFrame
    df = df.copy()

    # Комиссия и своп могут отсутствовать в отчёте
    if "Commission" not in df.columns:
        df["Commission"] = 0.0
        if verbose:
            print("[WARN] Колонка 'Commission' отсутствует, заполнено нулями.")

    if "Swap" not in df.columns:
        df["Swap"] = 0.0
        if verbose:
            print("[WARN] Колонка 'Swap' отсутствует, заполнено нулями.")

    # Приведение числовых колонок
    numeric_cols = ["Volume", "Profit", "Commission", "Swap"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Удаляем строки, где нет ключевых значений
    before_drop = len(df)
    df = df.dropna(subset=["Volume", "Profit"])
    after_drop = len(df)
    if verbose and before_drop != after_drop:
        print(f"[INFO] Удалено строк с некорректными Volume/Profit: {before_drop - after_drop}")

    # Заполняем NaN в Commission/Swap нулями
    df["Commission"] = df["Commission"].fillna(0.0)
    df["Swap"] = df["Swap"].fillna(0.0)

    # Приведение времени
    for tcol in ["OpenTime", "CloseTime"]:
        df[tcol] = pd.to_datetime(df[tcol], errors="coerce")

    before_drop_time = len(df)
    df = df.dropna(subset=["OpenTime", "CloseTime"])
    after_drop_time = len(df)
    if verbose and before_drop_time != after_drop_time:
        print(f"[INFO] Удалено строк с некорректными датами: {before_drop_time - after_drop_time}")

    # Нормализация направления сделки, если колонка есть
    if "Direction" in df.columns:
        df["Direction"] = df["Direction"].astype(str).str.upper().str.strip()

    # Вычисляемые поля
    df["NetProfit"] = df["Profit"] - df["Commission"] + df["Swap"]
    df["Duration"] = df["CloseTime"] - df["OpenTime"]
    df["CloseDate"] = df["CloseTime"].dt.date  # удобно для агрегации по дням

    if verbose:
        print("[INFO] Типы данных после нормализации:")
        print(df.dtypes)

    return df


def apply_filters(
    df: pd.DataFrame,
    date_from: str | None,
    date_to: str | None,
    symbol: str | None,
    verbose: bool,
) -> pd.DataFrame:
    """Применить фильтры по дате и тикеру."""
    df = df.copy()

    if date_from:
        try:
            dt_from = datetime.strptime(date_from, "%Y-%m-%d").date()
        except ValueError:
            raise ValueError("Неверный формат date-from. Используй YYYY-MM-DD.")
        df = df[df["CloseDate"] >= dt_from]
        if verbose:
            print(f"[INFO] Фильтр по дате от {dt_from}: осталось строк {len(df)}")

    if date_to:
        try:
            dt_to = datetime.strptime(date_to, "%Y-%m-%d").date()
        except ValueError:
            raise ValueError("Неверный формат date-to. Используй YYYY-MM-DD.")
        df = df[df["CloseDate"] <= dt_to]
        if verbose:
            print(f"[INFO] Фильтр по дате до {dt_to}: осталось строк {len(df)}")

    if symbol:
        df = df[df["Symbol"] == symbol]
        if verbose:
            print(f"[INFO] Фильтр по символу {symbol}: осталось строк {len(df)}")

    return df


# --------- Печать статистики ---------


def print_overall_stats(df: pd.DataFrame):
    """Вывести общую статистику по сделкам."""
    total_trades = len(df)
    profitable = (df["NetProfit"] > 0).sum()
    loss = (df["NetProfit"] < 0).sum()
    flat = (df["NetProfit"] == 0).sum()

    total_profit = df["Profit"].sum()
    total_net = df["NetProfit"].sum()
    total_commission = df["Commission"].sum()

    avg_net = total_net / total_trades if total_trades > 0 else 0.0
    max_profit = df["NetProfit"].max() if total_trades > 0 else 0.0
    min_profit = df["NetProfit"].min() if total_trades > 0 else 0.0

    print("=== Общая статистика ===")
    print(f"Сделок всего: {total_trades}")
    print(f"Прибыльных: {profitable}, убыточных: {loss}, нулевых: {flat}")
    print(f"Суммарный Profit: {total_profit:.2f}")
    print(f"Суммарный NetProfit: {total_net:.2f}")
    print(f"Суммарная комиссия: {total_commission:.2f}")
    print(f"Средний NetProfit на сделку: {avg_net:.2f}")
    print(f"Максимальная прибыль по сделке: {max_profit:.2f}")
    print(f"Максимальный убыток по сделке: {min_profit:.2f}")
    print()


def print_symbol_stats(df: pd.DataFrame, top_n: int = 10):
    """Вывести статистику по инструментам (тикерам)."""
    if df.empty:
        print("Нет данных для статистики по инструментам.")
        return

    grouped = df.groupby("Symbol")

    stats = pd.DataFrame({
        "Trades": grouped["NetProfit"].count(),
        "NetProfit": grouped["NetProfit"].sum(),
        "WinTrades": grouped.apply(lambda g: (g["NetProfit"] > 0).sum()),
    })

    stats["WinRate"] = stats["WinTrades"] / stats["Trades"] * 100.0
    stats = stats.sort_values("NetProfit", ascending=False)

    print(f"=== PnL по инструментам (топ-{top_n}) ===")
    print(
        stats[["Trades", "WinRate", "NetProfit"]]
        .head(top_n)
        .to_string(formatters={"WinRate": "{:.1f}".format, "NetProfit": "{:.2f}".format})
    )
    print()


def print_daily_stats(df: pd.DataFrame, top_n: int = 5):
    """Вывести статистику по дням (лучшие и худшие дни)."""
    if df.empty:
        print("Нет данных для статистики по дням.")
        return

    grouped = df.groupby("CloseDate")
    daily = pd.DataFrame({
        "Trades": grouped["NetProfit"].count(),
        "NetProfit": grouped["NetProfit"].sum(),
    }).sort_values("NetProfit", ascending=False)

    print(f"=== Топ-{top_n} дней по прибыли ===")
    print(
        daily.head(top_n).to_string(
            formatters={"NetProfit": "{:.2f}".format}
        )
    )
    print()

    print(f"=== Топ-{top_n} дней по убыткам ===")
    print(
        daily.tail(top_n).sort_values("NetProfit").to_string(
            formatters={"NetProfit": "{:.2f}".format}
        )
    )
    print()


# --------- Сохранение агрегатов ---------


def save_aggregates(df: pd.DataFrame, out_dir: str, verbose: bool):
    """Сохранить агрегированные отчёты в CSV."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Общая статистика (одна строка)
    total_trades = len(df)
    overall = {
        "TotalTrades": total_trades,
        "ProfitableTrades": int((df["NetProfit"] > 0).sum()),
        "LosingTrades": int((df["NetProfit"] < 0).sum()),
        "FlatTrades": int((df["NetProfit"] == 0).sum()),
        "TotalProfit": float(df["Profit"].sum()),
        "TotalNetProfit": float(df["NetProfit"].sum()),
        "TotalCommission": float(df["Commission"].sum()),
    }
    overall_df = pd.DataFrame([overall])
    overall_file = out_path / "summary_overall.csv"
    overall_df.to_csv(overall_file, index=False)

    # По инструментам
    grouped = df.groupby("Symbol")
    symbol_stats = pd.DataFrame({
        "Trades": grouped["NetProfit"].count(),
        "NetProfit": grouped["NetProfit"].sum(),
        "WinTrades": grouped.apply(lambda g: (g["NetProfit"] > 0).sum()),
    })
    symbol_stats["WinRate"] = symbol_stats["WinTrades"] / symbol_stats["Trades"] * 100.0
    symbol_stats = symbol_stats.sort_values("NetProfit", ascending=False)

    symbol_file = out_path / "summary_by_symbol.csv"
    symbol_stats.to_csv(symbol_file, index=True)

    # По дням
    grouped_day = df.groupby("CloseDate")
    daily_stats = pd.DataFrame({
        "Trades": grouped_day["NetProfit"].count(),
        "NetProfit": grouped_day["NetProfit"].sum(),
    }).sort_values("CloseDate")

    daily_file = out_path / "summary_by_day.csv"
    daily_stats.to_csv(daily_file, index=True)

    if verbose:
        print(f"[INFO] Сохранён summary_overall.csv -> {overall_file}")
        print(f"[INFO] Сохранён summary_by_symbol.csv -> {symbol_file}")
        print(f"[INFO] Сохранён summary_by_day.csv -> {daily_file}")


# --------- Точка входа ---------


def main():
    args = parse_args()

    try:
        df = load_data(args.file, args.delimiter, args.encoding, args.verbose)
        df = normalize_dtypes(df, args.verbose)
        df = apply_filters(df, args.date_from, args.date_to, args.symbol, args.verbose)

        if df.empty:
            print("Нет сделок, удовлетворяющих заданным фильтрам.")
            return

        if args.show_trades:
            print("=== Пример обработанных сделок (первые 10 строк) ===")
            print(df.head(10))
            print()

        print_overall_stats(df)
        print_symbol_stats(df, top_n=10)
        print_daily_stats(df, top_n=5)

        if args.out_dir is not None:
            save_aggregates(df, args.out_dir, args.verbose)

    except Exception as e:
        print(f"[ERROR] {e}")


if __name__ == "__main__":
    main()