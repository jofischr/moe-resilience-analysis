import lm_eval
from lm_eval.models.huggingface import HFLM


# multiple choice benchmarks use acc_norm instead of acc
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


def run_benchmark(model, tokenizer, benchmark, batch_size=1, limit=None):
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
    )

    metric = BENCHMARKS[benchmark]

    if benchmark in results.get("groups", {}):
        benchmark_results = results["groups"][benchmark]
    else:
        benchmark_results = results["results"][benchmark]

    metric_key = next(
        key for key in benchmark_results
        if key.split(",")[0] == metric
    )

    return float(benchmark_results[metric_key])