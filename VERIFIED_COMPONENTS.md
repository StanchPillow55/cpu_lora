# Verified Components

Checked on 2026-12-24 with Python 3.12 and the versions of torch, transformers, peft, datasets and accelerate pinned in `requirements.txt`, on an Apple M2.

| Component | Check | Result |
|---|---|---|
| `quantized_lora.py` | `test_quantized_lora.py`: rounding error bounds, forward and gradient equivalence, adapter-only gradients, memory ratio | 22 tests pass |
| `lora_adapter_setup.py` | `lora_setup_smoke_test.py` on TinyLlama with NF4 | Pass: 1,126,400 trainable of 1,101,174,784 parameters |
| `overnight_training.py` | 3 optimizer steps on TinyLlama with NF4; time limit and failure handling on a tiny model | Pass |
| `evaluate_adapter.py` | Perplexity and generation on a tiny model; one generated answer on TinyLlama | Pass |
| Smoke tests | `run_all_smoke_tests.py` | All 5 groups pass |

Not checked: a complete 8-hour run, the quality of a fully trained adapter, a complete evaluation report on TinyLlama, and Weights & Biases logging.
