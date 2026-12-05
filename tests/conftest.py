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


QWEN_TINY = dict(
    vocab_size=128,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=8,
    num_key_value_heads=2,
    max_position_embeddings=256,
    rms_norm_eps=1e-6,
    rope_theta=1_000_000.0,
    tie_word_embeddings=True,
    use_sliding_window=False,
)


@pytest.fixture(scope="session")
def hf_and_ours_qwen2():
    """A tiny random Qwen2 from transformers, and ours built from its config.json."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    hf = Qwen2ForCausalLM(Qwen2Config(**QWEN_TINY, attn_implementation="eager")).eval()
    # Random init leaves biases at zero; make them matter.
    with torch.no_grad():
        for layer in hf.model.layers:
            for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
                proj.bias.normal_(0, 0.5)
    cfg = LlamaConfig.from_dict(hf.config.to_dict())
    ours = LlamaModel(cfg).eval()
    state = {k.removeprefix("model."): v for k, v in hf.state_dict().items()}
    result = ours.load_state_dict(state, strict=False)
    assert not result.unexpected_keys and not result.missing_keys
    return hf, ours
