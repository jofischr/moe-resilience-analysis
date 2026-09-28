import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID_MIXTRAL = "mistralai/Mixtral-8x7B-v0.1"
MODEL_ID_PHI = "microsoft/Phi-3.5-MoE-instruct"
MODEL_ID_DEEPSEEK = "deepseek-ai/DeepSeek-V2-Lite-Chat"

def get_n_experts(model):
    if hasattr(model.config, "num_local_experts"):
        return model.config.num_local_experts

    if hasattr(model.config, "n_routed_experts"):
        return model.config.n_routed_experts

    raise ValueError("invalid model")

def load_model(model_id, trust_remote_code=False):
    
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map={"": 0},
        dtype=torch.float16,
        trust_remote_code=trust_remote_code,
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=trust_remote_code,
    )

    model.eval()

    return model, tokenizer
