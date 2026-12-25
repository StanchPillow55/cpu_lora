# CPU-Optimized LoRA Fine-Tuning

## Project Overview
This project fine-tunes a small language model (TinyLlama-1.1B) on a CPU using quantized Low-Rank Adaptation (LoRA). The frozen base weights are stored in 4-bit NF4, and only the small float32 LoRA adapters are trained.

The quantization is written in plain PyTorch (`quantized_lora.py`), so it needs no GPU and no bitsandbytes.

## Features
- **4-bit NF4 base weights**: each block of 64 weights is stored as 4-bit codes plus one scale. The float weight is rebuilt only while a layer runs, including in the backward pass.
- **LoRA adapters**: rank, alpha, dropout and target modules are set in `QuantizedLoraConfig`.
- **Time-limited training**: stops after 8 hours by default and saves the adapter; remaining time is estimated from measured speed.
- **Evaluation script**: compares the model with and without the adapter on perplexity, answer length and domain keywords.
- **Dataset**: 5,000 renewable energy Q&A records in Alpaca format, generated from templates (250 distinct question/answer pairs).
- **Tests**: offline unit tests on a tiny random model, plus smoke tests on TinyLlama.

### What quantization costs and saves
Measured on an Apple M2 (16 GB, other work running) with TinyLlama-1.1B:

| | `--quantization none` (float32) | `--quantization nf4` (default) |
|---|---|---|
| Model in memory | 4.40 GB | 1.07 GB |
| Peak process memory (load + training steps) | 6.34 GB | 3.53 GB |
| One forward + backward pass, batch of 2 x 46 tokens | 1.6 s | 2.9 s |
| Generation, per token | 0.25 s | 1.0 s |
| Perplexity on 10 dataset texts, before training | 8.80 | 8.94 |

NF4 is the choice when memory is short. If float32 fits, it is faster. The embeddings and output head are not quantized, which is why the total shrinks about 4x rather than 7x.

## Getting Started

### Prerequisites
- Python 3.10+
- Tools: git, venv, pip
- Libraries: installed from `requirements.txt` (torch, transformers, peft, datasets and others)
- The first run downloads TinyLlama (about 2.2 GB) from Hugging Face

### Setup
1. **Clone Repository**
   ```bash
   git clone https://github.com/StanchPillow55/cpu_lora.git
   cd cpu_lora
   ```
2. **Create Virtual Environment**
   ```bash
   python3 -m venv cpu_lora_env
   source cpu_lora_env/bin/activate
   ```
3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Running the Workflow
- **Complete Workflow:**
  ```bash
  python3 week2_3_workflow.py
  ```
- **Individual Steps:**
  - LoRA Adapter Setup: `python3 lora_adapter_setup.py`
  - Train Adapter: `python3 overnight_training.py`
  - Evaluate Results: `python3 evaluate_adapter.py`

All three steps accept `--quantization {nf4,none}` and `--model NAME_OR_PATH`. Training also accepts `--max-hours`, `--max-steps` (try `--max-steps 3` first) and `--wandb`, which logs to Weights & Biases and needs a W&B login. Evaluation generates 16 answers, so `--quantization none` is much quicker there if you have the memory.

## Testing and Validation
Ensure your virtual environment is active:
```bash
source cpu_lora_env/bin/activate
```
Unit tests, offline, a few seconds:
```bash
python3 test_quantized_lora.py
```
Everything, including smoke tests that load TinyLlama:
```bash
python3 run_all_smoke_tests.py
```

### Individual Component Tests
- **LoRA Setup**: `python3 lora_setup_smoke_test.py`
- **Training Pipeline**: `python3 training_smoke_test.py`
- **Evaluation Pipeline**: `python3 evaluation_smoke_test.py`

## Project Structure
```
├── LICENSE                       # MIT
├── README.md                     # Project documentation
├── VERIFIED_COMPONENTS.md        # Component verification status
├── requirements.txt              # Python dependencies
├── week2_3_requirements.txt      # Additional ML dependencies
├── .gitignore                    # Git ignore rules
├── start_cpu_lora.sh            # Quick start script
│
├── dataset_generator.py          # Dataset generation (5K renewable energy Q&A)
├── renewable_energy_dataset.json # Generated dataset
├── initial_qa_dataset.txt        # Initial Q&A examples
│
├── quantized_lora.py             # NF4 quantization, model loading and LoRA settings
├── lora_adapter_setup.py         # LoRA configuration (rank=8, α=16)
├── overnight_training.py         # CPU training with time monitoring
├── evaluate_adapter.py           # Comprehensive evaluation
├── week2_3_workflow.py          # Complete workflow orchestration
│
├── test_quantized_lora.py        # Offline unit tests
├── run_all_smoke_tests.py        # Master test runner
├── lora_setup_smoke_test.py      # LoRA configuration tests
├── training_smoke_test.py        # Training pipeline tests
├── evaluation_smoke_test.py      # Evaluation pipeline tests
└── smoke_test_fine_tuning.py     # Legacy training tests
```

## Configuration
### LoRA Parameters
- **Rank (r)**: 8
- **Alpha (α)**: 16
- **Target modules**: ["q_proj", "v_proj"]
- **Dropout**: 0.05
- **Bias**: "none"
- **Base weights**: NF4, 64 weights per block, `lm_head` left in float32
- **Task type**: CAUSAL_LM

### Training Parameters
- **Model**: TinyLlama/TinyLlama-1.1B-Chat-v1.0
- **Device**: CPU-only
- **Batch size**: 2 (CPU-optimized)
- **Learning rate**: 5e-5
- **Max training time**: 8 hours (with monitoring)

## Results and Outputs
- Initial adapter configurations: `./initial_lora_adapter/`
- Trained adapter and checkpoints: `./overnight_trained_adapter/`
- Checkpoints: `./overnight_lora_checkpoints/`
- Training logs (JSON lines): `./overnight_logs/`
- Evaluation results: `evaluation_report.txt`, `evaluation_results.json`

## Limits
- A full overnight run has not been completed with this version, so no fine-tuned quality results are claimed. A 3-step run took about 14 s per step; one epoch is 625 steps.
- The evaluation is a sanity check, not a benchmark: perplexity uses fixed sample text, and the "AlpacaEval-style" part only counts words and keywords.
- An adapter cannot be merged into the 4-bit weights. Load it onto a `--quantization none` model to merge.

## Contributions
Feel free to open issues or pull requests to contribute to this project!

## License
MIT, see [LICENSE](LICENSE).

---

**Note:** Always ensure your virtual environment is active when running scripts. Use `source cpu_lora_env/bin/activate` to activate it.
