"""Step 5: every tensor in the file lands in the right place, or we get a clear error."""

import pytest
import torch
from safetensors.torch import save_file
from test_model import tiny_model

from minillm.loader import load_weights


def file_tensors(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """The model's weights as Qwen publishes them: "model." names, stored as bfloat16."""
    return {
        name if name.startswith("lm_head") else f"model.{name}": weight.bfloat16().clone()
        for name, weight in model.state_dict().items()
    }


@pytest.mark.parametrize("tied", [True, False])
def test_loads_every_weight_as_float32(tmp_path, tied):
    source, target = tiny_model(tied), tiny_model(tied)
    with torch.no_grad():
        for weight in target.parameters():
            weight.zero_()  # so any weight we fail to load stays 0

    save_file(file_tensors(source), tmp_path / "model.safetensors")
    load_weights(target, tmp_path / "model.safetensors")

    for name, weight in target.state_dict().items():
        assert weight.dtype == torch.float32
        assert torch.equal(weight, source.state_dict()[name].bfloat16().float()), name
    assert (target.lm_head.weight is target.embed_tokens.weight) == tied


def test_tied_model_does_not_need_lm_head(tmp_path):
    tensors = file_tensors(tiny_model())
    del tensors["lm_head.weight"]
    save_file(tensors, tmp_path / "model.safetensors")

    load_weights(tiny_model(), tmp_path / "model.safetensors")


def test_untied_model_needs_lm_head(tmp_path):
    tensors = file_tensors(tiny_model(tied=False))
    del tensors["lm_head.weight"]
    save_file(tensors, tmp_path / "model.safetensors")

    with pytest.raises(ValueError, match="missing.*lm_head.weight"):
        load_weights(tiny_model(tied=False), tmp_path / "model.safetensors")


def test_names_a_missing_tensor(tmp_path):
    tensors = file_tensors(tiny_model())
    del tensors["model.layers.1.self_attn.q_norm.weight"]
    save_file(tensors, tmp_path / "model.safetensors")

    with pytest.raises(ValueError, match="missing.*layers.1.self_attn.q_norm.weight"):
        load_weights(tiny_model(), tmp_path / "model.safetensors")


def test_names_an_unexpected_tensor(tmp_path):
    tensors = file_tensors(tiny_model())
    tensors["model.layers.2.mlp.up_proj.weight"] = torch.zeros(1)  # only layers 0 and 1 exist
    save_file(tensors, tmp_path / "model.safetensors")

    with pytest.raises(ValueError, match="unexpected.*layers.2.mlp.up_proj.weight"):
        load_weights(tiny_model(), tmp_path / "model.safetensors")


def test_names_a_wrongly_shaped_tensor(tmp_path):
    tensors = file_tensors(tiny_model())
    # One number would broadcast to fill the whole tensor if we didn't check.
    tensors["model.norm.weight"] = torch.ones(1)
    save_file(tensors, tmp_path / "model.safetensors")

    with pytest.raises(ValueError, match="norm.weight.*1.*32"):
        load_weights(tiny_model(), tmp_path / "model.safetensors")
