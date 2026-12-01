import pytest
import torch

from minivllm.model import LlamaConfig, LlamaModel

TINY = dict(
    vocab_size=128,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=8,
    num_key_value_heads=2,
    max_position_embeddings=256,
    rms_norm_eps=1e-5,
)


@pytest.fixture(scope="session")
def hf_and_ours():
    """A tiny random Llama from transformers, and our model with the same weights."""
    from transformers import LlamaConfig as HFConfig
    from transformers import LlamaForCausalLM

    torch.manual_seed(0)
    hf = LlamaForCausalLM(HFConfig(**TINY, attn_implementation="eager")).eval()
    ours = LlamaModel(LlamaConfig(**TINY)).eval()
    state = {k.removeprefix("model."): v for k, v in hf.state_dict().items()}
    ours.load_state_dict(state, strict=False)
    return hf, ours


@pytest.fixture
def tiny_model():
    torch.manual_seed(0)
    return LlamaModel(LlamaConfig(**TINY)).eval()
