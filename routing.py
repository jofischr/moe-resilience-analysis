import torch


CURRENT_MASK = []


def set_mask(mask):
    global CURRENT_MASK
    CURRENT_MASK = mask


def mixtral_hook(module, inputs, output):
    if not CURRENT_MASK:
        return output

    router_logits, _, _ = output

    router_logits[:, CURRENT_MASK] = -torch.inf

    topk_logits, selected_experts = torch.topk(
        router_logits,
        module.top_k,
        dim=-1,
    )

    router_weights = torch.softmax(
        topk_logits.float(),
        dim=-1,
    )

    return router_logits, router_weights, selected_experts


def phi_hook(module, inputs, output):
    if not CURRENT_MASK:
        return output

    output[:, CURRENT_MASK] = torch.finfo(output.dtype).min

    return output


def qwen_hook(module, inputs, output):
    if not CURRENT_MASK:
        return output

    router_logits, _, _ = output

    router_probs = torch.softmax(
        router_logits.float(),
        dim=-1,
    )

    router_probs[:, CURRENT_MASK] = 0.0

    router_weights, selected_experts = torch.topk(
        router_probs,
        module.top_k,
        dim=-1,
    )

    router_weights = router_weights.to(router_logits.dtype)

    return router_logits, router_weights, selected_experts


def install_moe_hooks(model):
    model_type = model.config.model_type
    handles = []

    for module in model.modules():
        if model_type == "mixtral":
            if module.__class__.__name__ == "MixtralTopKRouter":
                handles.append(
                    module.register_forward_hook(mixtral_hook)
                )

        elif model_type == "phimoe":
            if module.__class__.__name__ == "PhiMoESparseMoeBlock":
                handles.append(
                    module.gate.register_forward_hook(phi_hook)
                )

        elif model_type == "qwen2_moe":
            if module.__class__.__name__ == "Qwen2MoeTopKRouter":
                handles.append(
                    module.register_forward_hook(qwen_hook)
                )

    if not handles:
        raise RuntimeError(
            f"no router modules found for model type: {model_type}"
        )

    return handles