"""Download a model and copy its weights into our own."""

from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from minillm.models.qwen3 import Qwen3Config, Qwen3Model

MODEL_ID = "Qwen/Qwen3-0.6B"
FILES = ["config.json", "generation_config.json", "model.safetensors", "tokenizer.json"]


def download(model_id: str = MODEL_ID) -> Path:
    """Return the folder holding the model's files, downloading any we don't have."""
    return Path(snapshot_download(model_id, allow_patterns=FILES))


def load_model(folder: Path, dtype: torch.dtype | None = None) -> Qwen3Model:
    """Build the model described by config.json and fill in its weights, on the CPU.
    dtype overrides the format in config.json. float32 rounds less than bfloat16, but
    needs twice the memory.
    """
    config = Qwen3Config.from_file(folder / "config.json")
    if dtype is None:
        dtype = getattr(torch, config.torch_dtype)  # "bfloat16" -> torch.bfloat16

    # Create the weights in dtype from the start. Building in float32 and converting
    # afterwards would briefly need the float32 model's memory.
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        model = Qwen3Model(config)
    finally:
        torch.set_default_dtype(previous)  # it's global, so always put it back

    load_weights(model, folder / "model.safetensors")
    return model.eval()


@torch.no_grad()
def load_weights(model: Qwen3Model, path: Path) -> None:
    """Copy every tensor in the file into the model, or raise if they don't line up."""
    # A tensor used in two places is listed once, under its first name. So when the
    # embedding and output tables are shared, there is no separate "lm_head.weight".
    weights = dict(model.named_parameters())

    with safe_open(path, framework="pt") as file:
        file_names = file.keys()  # looping over the file itself isn't supported
        # Our name -> the file's name
        names = {name.removeprefix("model."): name for name in file_names}
        if model.lm_head.weight is model.embed_tokens.weight:
            names.pop("lm_head.weight", None)  # the file's copy of the embedding table

        # Check everything before copying anything
        problems = [f"missing {name}" for name in weights if name not in names]
        problems += [f"unexpected {name}" for name in names if name not in weights]
        for name in [name for name in weights if name in names]:
            expected = list(weights[name].shape)
            found = list(file.get_slice(names[name]).get_shape())
            if found != expected:
                problems.append(f"{name} has shape {found}, expected {expected}")
        if problems:
            raise ValueError(f"{path} doesn't fit the model: " + "; ".join(problems))

        for name, weight in weights.items():
            weight.copy_(file.get_tensor(names[name]))  # also converts to the model's dtype
