#!/usr/bin/env python3
"""
4-bit NF4 quantization of the frozen base weights, in plain PyTorch, for CPU LoRA.

Each weight matrix is flattened and split into blocks. A block is stored as one
float32 scale (its largest absolute value) plus one 4-bit code per weight; the
code picks the nearest of the 16 NF4 levels in [-1, 1]. Two codes share a byte.

`NF4Linear` keeps only that packed form in memory. The float weight is rebuilt
for the duration of each forward and backward call and then dropped. LoRA
adapters stay in float32 and are the only trainable parameters.
"""

import gc
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
QUANTIZATION_CHOICES = ("nf4", "none")

# The 16 NF4 levels from the QLoRA paper (Dettmers et al., 2023).
NF4_LEVELS = torch.tensor(
    [
        -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
        -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
        0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
        0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
        0.7229568362236023, 1.0,
    ],
    dtype=torch.float32,
)
# A value between two midpoints belongs to the level they enclose.
_MIDPOINTS = (NF4_LEVELS[1:] + NF4_LEVELS[:-1]) / 2
# Decoding table: one byte -> the two levels it holds (low nibble first).
_BYTE_TO_LEVELS = torch.stack(
    [NF4_LEVELS[torch.arange(256) & 0xF], NF4_LEVELS[torch.arange(256) >> 4]], dim=1
)


@dataclass
class QuantizedLoraConfig:
    """Everything needed to build the model that is trained and evaluated."""

    model_name: str = DEFAULT_MODEL
    quantization: str = "nf4"          # "nf4" or "none"
    block_size: int = 64               # weights that share one scale (even)
    skip_modules: Tuple[str, ...] = ("lm_head",)
    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: Tuple[str, ...] = ("q_proj", "v_proj")

    def __post_init__(self):
        if self.quantization not in QUANTIZATION_CHOICES:
            raise ValueError(
                f"quantization must be one of {QUANTIZATION_CHOICES}, got {self.quantization!r}"
            )
        _check_block_size(self.block_size)

    def lora_config(self) -> LoraConfig:
        return LoraConfig(
            r=self.r,
            lora_alpha=self.lora_alpha,
            target_modules=list(self.target_modules),
            lora_dropout=self.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )

    def to_dict(self) -> Dict:
        return asdict(self)


def _check_block_size(block_size: int) -> None:
    if block_size < 2 or block_size % 2:
        raise ValueError(f"block_size must be a positive even number, got {block_size}")


def quantize_nf4(weight: torch.Tensor, block_size: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (packed uint8 codes, per-block float32 scales) for a float tensor."""
    _check_block_size(block_size)
    flat = weight.detach().to(torch.float32).flatten()
    if not torch.isfinite(flat).all():
        raise ValueError("cannot quantize a weight containing NaN or infinity")
    padding = -flat.numel() % block_size
    blocks = F.pad(flat, (0, padding)).view(-1, block_size)
    scales = blocks.abs().amax(dim=1)
    divisor = torch.where(scales > 0, scales, torch.ones_like(scales))
    codes = torch.bucketize(blocks / divisor[:, None], _MIDPOINTS, out_int32=True).to(torch.uint8)
    codes = codes.view(-1, 2)
    return codes[:, 0] | (codes[:, 1] << 4), scales


def dequantize_nf4(
    packed: torch.Tensor, scales: torch.Tensor, shape: Iterable[int], block_size: int = 64
) -> torch.Tensor:
    """Rebuild the approximate float32 tensor from `quantize_nf4` output."""
    shape = torch.Size(shape)
    levels = _BYTE_TO_LEVELS.index_select(0, packed.int()).view(-1, block_size)
    return levels.mul_(scales.to(torch.float32)[:, None]).view(-1)[: shape.numel()].view(shape)


class _NF4LinearFunction(torch.autograd.Function):
    """x @ W.T + b with W rebuilt on demand.

    A plain F.linear would make autograd keep every layer's float weight alive
    until the backward pass, which would undo the memory saving.
    """

    @staticmethod
    def forward(ctx, x, packed, scales, bias, shape, block_size):
        ctx.save_for_backward(packed, scales)
        ctx.shape, ctx.block_size = shape, block_size
        weight = dequantize_nf4(packed, scales, shape, block_size).to(x.dtype)
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_output):
        packed, scales = ctx.saved_tensors
        weight = dequantize_nf4(packed, scales, ctx.shape, ctx.block_size).to(grad_output.dtype)
        return grad_output @ weight, None, None, None, None, None


class NF4Linear(nn.Linear):
    """Frozen linear layer whose weight is stored as packed 4-bit NF4 codes.

    Subclasses nn.Linear so PEFT wraps it like any other linear layer. `weight`
    holds the packed bytes, so merging an adapter into it is not possible; use
    `dequantized_weight()` to get the float matrix.
    """

    def __init__(self, linear: nn.Linear, block_size: int = 64):
        nn.Module.__init__(self)
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.block_size = block_size
        packed, scales = quantize_nf4(linear.weight, block_size)
        self.weight = nn.Parameter(packed, requires_grad=False)
        self.register_buffer("weight_scales", scales)
        if linear.bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(
                linear.bias.detach().to(torch.float32).clone(), requires_grad=False
            )

    def dequantized_weight(self) -> torch.Tensor:
        shape = (self.out_features, self.in_features)
        return dequantize_nf4(self.weight, self.weight_scales, shape, self.block_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = (self.out_features, self.in_features)
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return _NF4LinearFunction.apply(
            x, self.weight, self.weight_scales, bias, shape, self.block_size
        )

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, nf4, block_size={self.block_size}"


def quantize_model(
    model: nn.Module, block_size: int = 64, skip_modules: Iterable[str] = ("lm_head",)
) -> int:
    """Replace nn.Linear layers in place with NF4Linear. Returns how many.

    `skip_modules` lists final name parts to leave alone. The output head is
    skipped by default, as is usual for 4-bit fine-tuning.
    """
    skip = set(skip_modules)
    targets = [
        (parent, name)
        for parent in model.modules()
        for name, child in parent.named_children()
        if type(child) is nn.Linear and name not in skip
    ]
    for parent, name in targets:
        setattr(parent, name, NF4Linear(getattr(parent, name), block_size))
    gc.collect()
    return len(targets)


def model_memory_bytes(model: nn.Module) -> int:
    """Bytes held by parameters and buffers, counting shared tensors once."""
    tensors = {id(t): t for t in [*model.parameters(), *model.buffers()]}
    return sum(t.numel() * t.element_size() for t in tensors.values())


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """(trainable, total) parameter counts, counting packed weights by true size."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    for module in model.modules():
        if isinstance(module, NF4Linear):
            total += module.in_features * module.out_features - module.weight.numel()
    return trainable, total


def load_tokenizer(model_name: str = DEFAULT_MODEL):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(config: Optional[QuantizedLoraConfig] = None) -> nn.Module:
    """Load the base model on CPU, quantized according to `config`."""
    config = config or QuantizedLoraConfig()
    if config.quantization == "none":
        return AutoModelForCausalLM.from_pretrained(
            config.model_name, torch_dtype=torch.float32, device_map="cpu", low_cpu_mem_usage=True
        )
    # Load in the checkpoint's own precision and quantize layer by layer, so a
    # full float32 copy of the model never exists.
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name, torch_dtype="auto", device_map="cpu", low_cpu_mem_usage=True
    )
    if not quantize_model(model, config.block_size, config.skip_modules):
        raise ValueError(f"{config.model_name} has no nn.Linear layers to quantize")
    # What is left unquantized (embeddings, norms, output head) runs in float32.
    model.float()
    model.config.torch_dtype = torch.float32
    return model


def add_lora(model: nn.Module, config: Optional[QuantizedLoraConfig] = None):
    """Freeze `model` and attach fresh trainable LoRA adapters."""
    peft_model = get_peft_model(model, (config or QuantizedLoraConfig()).lora_config())
    trainable, total = count_parameters(peft_model)
    print(
        f"trainable params: {trainable:,} || all params: {total:,} || "
        f"trainable%: {100 * trainable / total:.4f}"
    )
    return peft_model


def add_model_arguments(parser) -> None:
    """Command-line options shared by the setup, training and evaluation scripts."""
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face name or local path")
    parser.add_argument(
        "--quantization", choices=QUANTIZATION_CHOICES, default="nf4",
        help="how to store the frozen base weights (default: %(default)s)",
    )
