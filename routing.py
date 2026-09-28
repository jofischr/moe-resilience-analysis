
import torch


CURRENT_MASK = []


def set_mask(mask):
    global CURRENT_MASK
    CURRENT_MASK = mask


def mixtral_hook(module, inputs, output):
    if not CURRENT_MASK:
        return output

    router_logits, _, _ = output

    masked_logits = router_logits.clone()
    masked_logits[:, CURRENT_MASK] = -torch.inf

    router_probs = torch.softmax(
        masked_logits.float(),
        dim=-1,
    )

    router_weights, selected_experts = torch.topk(
        router_probs,
        module.top_k,
        dim=-1,
    )

    router_weights = router_weights / router_weights.sum(
        dim=-1,
        keepdim=True,
    )

    return masked_logits, router_weights, selected_experts


def phi_hook(module, inputs, output):
    ...


def deepseek_hook(module, inputs, output):
    ...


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
            if module.__class__.__name__ == "PhimoeTopKRouter":
                handles.append(
                    module.register_forward_hook(phi_hook)
                )

        elif model_type == "deepseek_v2":
            if module.__class__.__name__ == "MoEGate":
                handles.append(
                    module.register_forward_hook(deepseek_hook)
                )

    if not handles:
        raise RuntimeError(
            f"no router modules found for model type: {model_type}"
        )

    return handles