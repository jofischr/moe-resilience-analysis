import time
import torch
import lm_eval
import random
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager


BENCHMARKS = {
    "arc_challenge": "acc_norm",
    "arc_easy": "acc_norm",
    "boolq": "acc",
    "hellaswag": "acc_norm",
    "mmlu": "acc",
    "openbookqa": "acc_norm",
    "rte": "acc",
    "winogrande": "acc",
}


PROMPT = ("What is a cat?")

def create_samples(seed=42):
    manager = TaskManager()
    selected = {}

    for benchmark in BENCHMARKS:
        sample_size = 10 if benchmark == "mmlu" else 100

        tasks = manager.load([benchmark])["tasks"]

        for name, task in tasks.items():
            n = min(sample_size, len(task.eval_docs))
            rng = random.Random(f"{seed}:{name}")

            selected[name] = sorted(
                rng.sample(range(len(task.eval_docs)), n)
            )

    return selected


def run_benchmark(model, tokenizer, benchmark, batch_size=1, limit=None, samples=None):
    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
    )

    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=[benchmark],
        num_fewshot=0,
        limit=limit,
        samples=samples,
        random_seed=None,
    )

    metric = BENCHMARKS[benchmark]

    if benchmark in results.get("groups", {}):
        benchmark_results = results["groups"][benchmark]
    else:
        benchmark_results = results["results"][benchmark]

    metric_key = next(
        key for key in benchmark_results if key.split(",")[0] == metric
    )

    return float(benchmark_results[metric_key])


def run_speed_benchmark(model,tokenizer,prompt=PROMPT,max_new_tokens=128,warmup=1,repetitions=3,):
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
    ).to(next(model.parameters()).device)

    pad_token_id = tokenizer.pad_token_id

    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    # warmup
    with torch.inference_mode():
        for _ in range(warmup):
            model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                min_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_token_id,
            )

    speeds = []

    with torch.inference_mode():
        for _ in range(repetitions):
            torch.cuda.synchronize()
            start = time.perf_counter()

            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                min_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_token_id,
            )

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start

            n_generated = (
                output.shape[1]
                - inputs["input_ids"].shape[1]
            )

            speeds.append(n_generated / elapsed)

    return sum(speeds) / len(speeds)