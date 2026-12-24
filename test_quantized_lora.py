#!/usr/bin/env python3
"""
Offline tests for NF4 quantization and LoRA training over quantized weights.
Uses a tiny randomly initialised Llama; nothing is downloaded.

Run with: python3 test_quantized_lora.py
"""

import copy
import json
import os
import tempfile
import unittest
import weakref
from unittest import mock

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import DataCollatorForSeq2Seq, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from evaluate_adapter import AdapterEvaluator
from lora_adapter_setup import LoRAAdapterSetup, tokenize_dataset
from overnight_training import setup_overnight_training
from quantized_lora import (
    NF4_LEVELS,
    NF4Linear,
    QuantizedLoraConfig,
    add_lora,
    count_parameters,
    dequantize_nf4,
    load_base_model,
    load_tokenizer,
    model_memory_bytes,
    quantize_model,
    quantize_nf4,
)

RECORDS = [
    {"instruction": "What is wind energy?", "input": "", "output": "Wind energy uses wind turbines."},
    {"instruction": "How do solar panels work?", "input": "", "output": "Solar panels convert sunlight."},
] * 8


def tiny_model(seed=0):
    torch.manual_seed(seed)
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        bos_token_id=1, eos_token_id=1, pad_token_id=1,
    )).eval()


def save_tiny_checkpoint(folder):
    """Write a tiny model and word-level tokenizer that load like a real checkpoint."""
    words = {"<unk>": 0, "</s>": 1}
    for record in RECORDS:
        text = f"Question: {record['instruction']} Answer: {record['output']}"
        for word, _ in pre_tokenizers.Whitespace().pre_tokenize_str(text):
            words.setdefault(word, len(words))
    tokenizer = Tokenizer(models.WordLevel(words, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="<unk>", eos_token="</s>", pad_token="</s>",
        model_input_names=["input_ids", "attention_mask"],
    ).save_pretrained(folder)
    tiny_model().save_pretrained(folder)


class QuantizeTest(unittest.TestCase):
    def test_error_is_within_half_the_widest_gap_of_each_block(self):
        torch.manual_seed(0)
        half_gap = (NF4_LEVELS[1:] - NF4_LEVELS[:-1]).max().item() / 2
        for scale in (1e-4, 1.0, 1e3):
            weight = torch.randn(48, 96) * scale
            packed, scales = quantize_nf4(weight)
            error = (dequantize_nf4(packed, scales, weight.shape) - weight).abs().view(-1, 64)
            self.assertTrue((error <= scales[:, None] * half_gap * (1 + 1e-5)).all())

    def test_picks_the_nearest_level(self):
        torch.manual_seed(1)
        weight = torch.rand(1, 64) * 2 - 1
        weight[0, 0] = 1.0  # makes the block scale exactly 1
        packed, scales = quantize_nf4(weight)
        nearest = NF4_LEVELS[(weight.flatten()[:, None] - NF4_LEVELS).abs().argmin(dim=1)]
        torch.testing.assert_close(dequantize_nf4(packed, scales, weight.shape)[0], nearest)

    def test_exact_levels_zeros_and_requantizing_round_trip(self):
        levels = NF4_LEVELS.repeat(4)
        packed, scales = quantize_nf4(levels * 3.0)
        torch.testing.assert_close(dequantize_nf4(packed, scales, (64,)), levels * 3.0)
        packed, scales = quantize_nf4(torch.zeros(4, 32))
        self.assertTrue(torch.equal(dequantize_nf4(packed, scales, (4, 32)), torch.zeros(4, 32)))
        once = dequantize_nf4(*quantize_nf4(torch.randn(8, 64)), (8, 64))
        torch.testing.assert_close(dequantize_nf4(*quantize_nf4(once), (8, 64)), once)

    def test_sizes_that_do_not_fill_a_block(self):
        for shape in ((3, 7), (1, 1), (5, 13), (2, 64)):
            weight = torch.randn(*shape)
            packed, scales = quantize_nf4(weight, block_size=32)
            self.assertEqual(dequantize_nf4(packed, scales, shape, 32).shape, weight.shape)
            self.assertEqual(packed.numel(), 16 * scales.numel())

    def test_uses_four_bits_plus_one_scale_per_block(self):
        packed, scales = quantize_nf4(torch.randn(128, 128))
        self.assertEqual((packed.dtype, packed.numel()), (torch.uint8, 128 * 128 // 2))
        self.assertEqual(scales.numel(), 128 * 128 // 64)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            quantize_nf4(torch.tensor([1.0, float("nan")]))
        with self.assertRaises(ValueError):
            quantize_nf4(torch.ones(4), block_size=3)
        with self.assertRaises(ValueError):
            QuantizedLoraConfig(quantization="int3")


class NF4LinearTest(unittest.TestCase):
    def test_forward_and_input_gradient_match_a_float_layer(self):
        torch.manual_seed(0)
        for bias in (True, False):
            layer = NF4Linear(nn.Linear(40, 24, bias=bias))
            x = torch.randn(2, 5, 40, requires_grad=True)
            x_ref = x.detach().clone().requires_grad_()
            out = layer(x)
            ref = F.linear(x_ref, layer.dequantized_weight(), layer.bias)
            torch.testing.assert_close(out, ref)
            out.square().sum().backward()
            ref.square().sum().backward()
            torch.testing.assert_close(x.grad, x_ref.grad)
            self.assertIsNone(layer.weight.grad)

    def test_float_weight_is_not_kept_for_the_backward_pass(self):
        import quantized_lora
        refs, original = [], quantized_lora.dequantize_nf4

        def spy(*args):
            weight = original(*args)
            refs.append(weakref.ref(weight))
            return weight

        layer = NF4Linear(nn.Linear(64, 64))
        quantized_lora.dequantize_nf4 = spy
        try:
            out = layer(torch.randn(2, 64, requires_grad=True))
        finally:
            quantized_lora.dequantize_nf4 = original
        self.assertTrue(out.requires_grad)
        self.assertEqual([r() for r in refs], [None])


class QuantizedModelTest(unittest.TestCase):
    def setUp(self):
        self.model = tiny_model()
        self.quantized = copy.deepcopy(self.model)
        self.replaced = quantize_model(self.quantized)
        self.ids = torch.randint(0, 64, (2, 12), generator=torch.Generator().manual_seed(3))

    def test_replaces_every_linear_except_the_head(self):
        self.assertEqual(self.replaced, 2 * 7)
        self.assertIs(type(self.quantized.lm_head), nn.Linear)
        self.assertEqual(count_parameters(self.quantized)[1], count_parameters(self.model)[1])

    def test_outputs_equal_a_float_model_holding_the_dequantized_weights(self):
        reference = copy.deepcopy(self.model)
        for name, module in self.quantized.named_modules():
            if isinstance(module, NF4Linear):
                reference.get_submodule(name).weight.data = module.dequantized_weight()
        with torch.no_grad():
            torch.testing.assert_close(
                self.quantized(self.ids).logits, reference(self.ids).logits, atol=1e-5, rtol=1e-5)

    def test_outputs_stay_close_to_the_original_model(self):
        with torch.no_grad():
            original = self.model(self.ids).logits
            quantized = self.quantized(self.ids).logits
        relative_error = ((quantized - original).norm() / original.norm()).item()
        self.assertGreater(relative_error, 0)
        self.assertLess(relative_error, 0.2)

    def test_memory_shrinks_as_four_bit_storage_predicts(self):
        def linear_bytes(model):
            return sum(model_memory_bytes(m) for n, m in model.named_modules()
                       if isinstance(m, nn.Linear) and n != "lm_head")
        ratio = linear_bytes(self.model) / linear_bytes(self.quantized)
        # 32 bits against 4 bits + 32/64 bits of scale = 7.11x
        self.assertAlmostEqual(ratio, 32 / 4.5, places=2)
        self.assertLess(model_memory_bytes(self.quantized), model_memory_bytes(self.model) / 2)

    def test_state_dict_round_trip(self):
        other = tiny_model(seed=9)
        quantize_model(other)
        other.load_state_dict(self.quantized.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(other(self.ids).logits, self.quantized(self.ids).logits)

    def test_only_adapters_get_gradients_and_change(self):
        torch.manual_seed(0)
        peft_model = add_lora(self.quantized, QuantizedLoraConfig(lora_dropout=0.0)).train()
        before = {n: p.detach().clone() for n, p in peft_model.named_parameters()}
        optimizer = torch.optim.SGD([p for p in peft_model.parameters() if p.requires_grad], lr=1.0)
        for _ in range(2):  # lora_A only gets a gradient once lora_B is nonzero
            optimizer.zero_grad()
            peft_model(input_ids=self.ids, labels=self.ids).loss.backward()
            optimizer.step()
        for name, param in peft_model.named_parameters():
            is_adapter = "lora_" in name
            self.assertEqual(param.requires_grad, is_adapter, name)
            self.assertEqual(param.grad is not None, is_adapter, name)
            self.assertEqual(not torch.equal(param, before[name]), is_adapter, name)

    def test_merging_into_packed_weights_fails_instead_of_corrupting(self):
        with self.assertRaises(Exception):
            add_lora(self.quantized).merge_and_unload()


class PipelineTest(unittest.TestCase):
    """The real training and evaluation entry points on a tiny checkpoint."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = lambda name: os.path.join(folder.name, name)
        save_tiny_checkpoint(self.path("model"))
        with open(self.path("data.json"), "w") as f:
            json.dump(RECORDS, f)

    def train(self, quantization, **kwargs):
        return setup_overnight_training(
            model_name=self.path("model"), quantization=quantization,
            dataset_path=self.path("data.json"), output_dir=self.path("adapter"),
            checkpoint_dir=self.path("checkpoints"), log_dir=self.path("logs"), **kwargs)

    def test_config_selects_the_storage(self):
        for quantization, expected in (("nf4", 14), ("none", 0)):
            model = load_base_model(QuantizedLoraConfig(self.path("model"), quantization))
            self.assertEqual(sum(isinstance(m, NF4Linear) for m in model.modules()), expected)
            self.assertEqual(model.lm_head.weight.dtype, torch.float32)

    def test_end_of_answer_is_a_label_and_padding_is_not(self):
        tokenizer = load_tokenizer(self.path("model"))
        rows = [{"instruction": "wind", "output": "energy"}, {"instruction": "wind", "output": "Wind energy uses wind"}]
        dataset = tokenize_dataset(rows, tokenizer)
        labels = DataCollatorForSeq2Seq(tokenizer)([dataset[0], dataset[1]])["labels"]
        for row, length in zip(labels, (len(d["input_ids"]) for d in dataset)):
            self.assertEqual(row[length - 1].item(), tokenizer.eos_token_id)
            self.assertTrue((row[length:] == -100).all())

    def test_train_then_evaluate_quantized(self):
        adapter = self.train("nf4", max_steps=2)
        logs = os.listdir(self.path("logs"))
        self.assertEqual(len(logs), 1)
        with open(os.path.join(self.path("logs"), logs[0])) as f:
            self.assertIn("train_loss", json.loads(f.readlines()[-1]))

        evaluator = AdapterEvaluator(self.path("model"), "nf4")
        evaluator.load_models(adapter)
        text = ["Question: What is wind energy? Answer: Wind energy uses wind turbines."]
        with torch.no_grad():  # make the adapter's effect unmistakable
            for name, param in evaluator.model.named_parameters():
                if "lora_B" in name:
                    param.add_(1.0)
        base = evaluator.calculate_perplexity(text, use_adapter=False)
        tuned = evaluator.calculate_perplexity(text, use_adapter=True)
        plain = load_base_model(QuantizedLoraConfig(self.path("model"), "nf4"))
        ids = evaluator.tokenizer(text[0], return_tensors="pt")["input_ids"]
        with torch.no_grad():
            expected = torch.exp(plain(ids, labels=ids).loss).item()
        self.assertAlmostEqual(base, expected, places=3)
        self.assertNotAlmostEqual(base, tuned, places=2)
        self.assertIsInstance(evaluator.generate_response("Question: What", use_adapter=True, max_length=12), str)

    def test_training_stops_at_the_time_limit(self):
        self.train("none", max_steps=50, max_hours=0)
        with open(os.path.join(self.path("logs"), os.listdir(self.path("logs"))[0])) as f:
            self.assertEqual(json.loads(f.readlines()[-1])["step"], 1)

    def test_training_failure_is_not_reported_as_success(self):
        with mock.patch("overnight_training.Trainer.train", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                self.train("nf4", max_steps=1)
        self.assertFalse(os.path.exists(self.path("adapter")))

    def test_evaluation_requires_a_trained_adapter(self):
        with self.assertRaises(FileNotFoundError):
            AdapterEvaluator(self.path("model")).load_models(self.path("missing"))

    def test_saved_adapter_reloads_onto_quantized_weights(self):
        setup = LoRAAdapterSetup(self.path("model"))
        setup.load_model_and_tokenizer()
        setup.configure_lora()
        setup.save_adapter(self.path("saved"))
        fresh = LoRAAdapterSetup(self.path("model"))
        fresh.load_adapter(self.path("saved"))
        self.assertTrue(any("lora_A" in n for n, _ in fresh.peft_model.named_parameters()))


if __name__ == "__main__":
    unittest.main()
