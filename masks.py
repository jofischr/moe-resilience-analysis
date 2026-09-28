import gc
import torch
import random
import models
import benchmarks
import routing


def create_mask(n_masked_experts: int, n_total_experts: int):
    if n_masked_experts < 0:
        raise ValueError("n_masked_experts must be >= 0")

    if n_masked_experts > n_total_experts:
        raise ValueError(
            "n_masked_experts can't be larger than n_total_experts"
        )

    return sorted(
        random.sample(
            range(n_total_experts),
            n_masked_experts,
        )
    )

# must be unique masks, otherwise running same benchmarks again
def create_unique_masks(n_masked_experts, n_total_experts, n_masks=5):
    masks = set()

    while len(masks) < n_masks:
        mask = tuple(
            create_mask(
                n_masked_experts,
                n_total_experts,
            )
        )

        masks.add(mask)

    return [list(mask) for mask in masks]

