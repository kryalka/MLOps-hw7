import json
from pathlib import Path
from statistics import mean, median, quantiles


def make_tables(data):
    all_batches = data["batches"]
    groups = {}
    token_counts = []
    cache_cases = set()

    # Отдельная группа для каждого эксперимента и шага проверки кеша
    for batch in all_batches:
        config = batch["config"]
        case = batch["case"]
        step = batch["step"]
        groups.setdefault((config, case, step), []).append(batch)

        request = batch["requests"][0]
        token_counts.append((request["input_tokens"], request["output_tokens"]))
        if step > 1:
            cache_cases.add((config, case))

    # Первый элемент пары — длина входа, второй — длина выхода
    base_input, base_output = min(token_counts)
    inference_rows = []
    parallel_rows = []
    rss_rows = []
    cache_rows = []

    for (config, case, step), batches in groups.items():
        requests = []
        for batch in batches:
            requests.extend(batch["requests"])

        if (config, case) in cache_cases:
            cache_rows.append([
                config, step,
                mean_and_median(requests, "cached_tokens"),
                mean_and_median(requests, "processed_tokens"),
                mean_and_median(requests, "prefill_ms"),
                mean_and_median(requests, "ttft_ms"),
                mean_and_median(requests, "tpot_ms"),
                mean_and_median(requests, "latency_ms"),
                mean_and_median(requests, "tokens_s")
            ])

        # Для основной таблицы берём первый запрос до повторного использования кеша
        if step > 1:
            continue

        input_tokens = requests[0]["input_tokens"]
        output_tokens = requests[0]["output_tokens"]
        parallel = batches[0]["parallel"]
        inference_rows.append([
            config, case, input_tokens, output_tokens, parallel, len(requests),
            mean_and_median(requests, "ttft_ms"),
            mean_and_median(requests, "tpot_ms"),
            mean_and_median(requests, "latency_ms"),
            mean_and_median(requests, "tokens_s")
        ])

        # Оставляем базовую длину входа и выхода, чтобы сравнивать параллельные запросы на разных конфигурациях
        if input_tokens == base_input and output_tokens == base_output:
            delays = [request["latency_ms"] for request in requests]
            p50 = median(delays)
            percentiles = quantiles(delays, n=100, method="inclusive")
            p95 = percentiles[94]  # p1 стоит на позиции 0
            parallel_rows.append([
                config, parallel, len(requests), f"{p50:.2f}", f"{p95:.2f}",
                mean_and_median(batches, "throughput")
            ])

        # RSS сравниваем на коротком и длинном входе при одном запросе
        if parallel == 1 and output_tokens == base_output:
            rss_rows.append([config, case, mean_and_median(batches, "rss_mib")])

    repeats = max(batch["repeat"] for batch in all_batches)
    text = (
        "# Результаты\n\n"
        "[Модель, железо и параметры запуска](README.md#что-запускалось)\n\n"
        f"Число повторов на точку — {repeats}. В каждой паре сначала указано среднее, затем медиана.\n"
    )
    text += markdown_table("Инференс", [
        "Конфигурация", "Эксперимент", "Токены входа", "Токены выхода", "Параллельность", "Замеров",
        "TTFT, мс", "TPOT, мс", "Задержка, мс", "Выход, ток/с"
    ], inference_rows)
    text += markdown_table("Параллельные запросы", [
        "Конфигурация", "Запросов одновременно", "Замеров", "p50, мс", "p95, мс", "Суммарно, ток/с"
    ], parallel_rows)
    text += markdown_table("RSS процесса", ["Конфигурация", "Эксперимент", "Пиковый RSS, МиБ"], rss_rows)
    text += markdown_table("Кеш длинного промпта", [
        "Конфигурация", "Запрос в тройке", "Токены из кеша", "Обработано токенов",
        "Prefill, мс", "TTFT, мс", "TPOT, мс", "Задержка, мс", "Выход, ток/с"
    ], cache_rows)
    return text


def mean_and_median(rows, metric):
    values = [row[metric] for row in rows]
    return f"{mean(values):.2f} / {median(values):.2f}"


def markdown_table(title, header, rows):
    lines = ["", "## " + title, ""]
    separator = ["---"] * len(header)
    for row in [header, separator, *rows]:
        cells = [str(value) for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    with open("measurements.json", encoding="utf-8") as file:
        data = json.load(file)

    report = make_tables(data)
    Path("results.md").write_text(report, encoding="utf-8")
