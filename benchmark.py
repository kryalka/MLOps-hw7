import argparse
import json
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from threading import Barrier
from urllib.error import URLError
from urllib.request import Request, urlopen

import yaml


def run(engine, models, settings, config_dir):
    server_settings = settings["server"]
    host = server_settings["host"]
    port = str(server_settings["port"])
    server_url = f"http://{host}:{port}"

    common_flags = []
    for flag, value in server_settings["flags"].items():
        common_flags.append(flag)
        if value is not None:
            common_flags.append(str(value))

    version = subprocess.check_output([engine, "--version"], stderr=subprocess.STDOUT, text=True)
    data = {"engine": version.strip(), "platform": platform.platform(), "configs": [], "batches": []}

    for config in settings["configs"]:
        name = config["name"]
        model = models / config["file"]
        flags = ["--host", host, "--port", port, "-ngl", str(config["gpu_layers"]), *common_flags]
        data["configs"].append({ "name": name, "file": model.name, "bytes": model.stat().st_size, "args": flags})
        print(name, flush=True)

        with open("llama-server.log", "w") as log:
            server = subprocess.Popen([engine, "-m", str(model), *flags], stdout=log, stderr=log)
            try:
                wait_for_server(server, server_url)
                prompts = {}
                for label, file in settings["prompts"].items():
                    prompts[label] = prompt_tokens(server_url, config_dir / file)
                    print(" ", label, "—", len(prompts[label]), "токенов", flush=True)

                # Прогрев на базовом промпте. Его результат не записываем.
                base_prompt = settings["cases"][0]["prompt"]
                measure_request(server_url, prompts[base_prompt], settings["warmup_tokens"], 
                                0, False, Barrier(1), settings["generation"])
                run_cases(server_url, server.pid, name, prompts, data["batches"], settings)
            finally:
                server.terminate()
                server.wait()

    Path("measurements.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def run_cases(server_url, pid, config, prompts, batches, settings):
    for case in settings["cases"]:
        print(" ", case["name"], flush=True)

        prompt = prompts[case["prompt"]]
        cache_modes = case.get("prompt_cache", [False])
        for repeat in range(1, settings["repeats"] + 1):
            for step, use_cache in enumerate(cache_modes, start=1):
                result = measure_group(server_url, pid, prompt, case, use_cache, settings)
                result["config"] = config
                result["case"] = case["name"]
                result["repeat"] = repeat
                result["step"] = step
                result["parallel"] = case["parallel"]
                batches.append(result)


def wait_for_server(process, server_url):
    for _ in range(300):
        if process.poll() is not None:
            break
        try:
            # /health — служебный адрес для проверки готовности сервера
            with urlopen(server_url + "/health", timeout=1):
                return
        except (URLError, TimeoutError):
            time.sleep(0.2)
    raise RuntimeError("Сервер не запустился. Логи и причины в llama-server.log")


def post(server_url, path, payload):
    body = json.dumps(payload).encode()
    request = Request(server_url + path, body, {"Content-Type": "application/json"})
    return urlopen(request, timeout=120)


def prompt_tokens(server_url, file):
    prompt = file.read_text(encoding="utf-8").strip()
    with post(server_url, "/tokenize", {"content": prompt}) as response:
        return json.load(response)["tokens"]


def measure_request(server_url, prompt, output_tokens, slot, use_cache, start_together, generation):
    params = {
        **generation,
        "prompt": prompt,
        "n_predict": output_tokens,
        "cache_prompt": use_cache,
        "id_slot": slot,
        "stream": True,
        "return_tokens": True
    }
    start_together.wait()
    start = time.perf_counter()
    first_token = None

    # Сервер присылает токены по мере генерации и метрики в конце
    with post(server_url, "/completion", params) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            received = time.perf_counter()
            event = json.loads(line[6:])
            if first_token is None and (event["tokens"] or event["content"]):
                first_token = received
            if event["stop"]:
                break
        else:
            raise RuntimeError("Сервер не прислал финальный токен завершения генерации")

    timing = event["timings"]
    if first_token is None or event["truncated"] or timing["predicted_n"] != output_tokens:
        raise RuntimeError("Сервер выдал неполный ответ")

    expected_cached = len(prompt) - 1 if use_cache else 0
    if event["tokens_evaluated"] != len(prompt) or timing["cache_n"] != expected_cached:
        raise RuntimeError("Сервер обработал промпт не так, как ожидалось")

    row = {
        "slot": slot,
        "input_tokens": event["tokens_evaluated"],
        "output_tokens": timing["predicted_n"],
        "processed_tokens": timing["prompt_n"],
        "cached_tokens": timing["cache_n"],
        "prefill_ms": timing["prompt_ms"],
        "ttft_ms": (first_token - start) * 1000,
        "latency_ms": (received - start) * 1000,
        "tpot_ms": timing["predicted_per_token_ms"],
        "tokens_s": timing["predicted_per_second"]
    }
    return row, start, received


def measure_group(server_url, pid, prompt, case, use_cache, settings):
    parallel = case["parallel"]
    output_tokens = case["output_tokens"]
    # Запросы ждут друг друга перед стартом, по одному запросу на слот
    start_together = Barrier(parallel)
    peak_rss = 0
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        jobs = []
        for slot in range(parallel):
            job = pool.submit(measure_request, server_url, prompt, 
                              output_tokens, slot, use_cache, start_together,
                              settings["generation"])
            jobs.append(job)

        # Пока запросы выполняются, периодически снимаем RSS
        while True:
            rss_kib = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)]))
            peak_rss = max(peak_rss, rss_kib)
            _, running = wait(jobs, timeout=settings["rss_interval_seconds"])
            if not running:
                break

        requests = []
        starts = []
        ends = []
        for job in jobs:
            row, start, end = job.result()
            requests.append(row)
            starts.append(start)
            ends.append(end)

    elapsed = max(ends) - min(starts)
    return {
        "requests": requests,
        "batch_ms": elapsed * 1000,
        "throughput": parallel * output_tokens / elapsed,
        "rss_mib": peak_rss / 1024
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Снять замеры локального llama-server")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--server")
    parser.add_argument("--models", type=Path)
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config_dir = args.config.parent
    engine = args.server or settings["engine"]
    models = args.models or config_dir / settings["models_dir"]
    run(engine, models, settings, config_dir)
