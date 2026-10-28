import torch

CURRENT_MASK = []


def set_mask(mask):
    global CURRENT_MASK
    CURRENT_MASK = list(mask)


def moe_hook(module, inputs, output):
    if not CURRENT_MASK:
        return output

    output[..., CURRENT_MASK] = torch.finfo(output.dtype).min

    return output


def install_moe_hooks(model):
    
    block_names = {
        "mixtral": "MixtralSparseMoeBlock",
        "phimoe": "PhimoeSparseMoeBlock",
        "qwen2_moe": "Qwen2MoeSparseMoeBlock",
    }

    model_type = model.config.model_type
    if model_type not in block_names:
        raise ValueError(f"Unsupported model: {model_type}")

    block_name = block_names[model_type]
    handles = []

    for module in model.modules():
        if module.__class__.__name__ == block_name:
            handles.append(
                module.gate.register_forward_hook(moe_hook)
            )

    if not handles:
        raise RuntimeError(f"No MoE gates found for {model_type}")

    return handles