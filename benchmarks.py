import lm_eval
from lm_eval.models.huggingface import HFLM


BENCHMARKS = [
    "arc_challenge",
    "arc_easy",
    "boolq",
    "hellaswag",
    "mmlu",
    "openbookqa",
    "rte",
    "winogrande",
]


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

    return results