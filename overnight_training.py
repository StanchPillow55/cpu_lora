#!/usr/bin/env python3
"""
Overnight Training Script for LoRA Adapter Fine-Tuning
Trains LoRA adapters on CPU over a frozen, 4-bit NF4 quantized base model and
stops at a time limit (8 hours by default).
"""

import argparse
import json
import os
import time
from datetime import datetime

import transformers
from packaging import version
assert version.parse(transformers.__version__) >= version.parse("4.46.0"), "This script requires transformers >= 4.46.0"
from transformers import (
    DataCollatorForSeq2Seq,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from lora_adapter_setup import tokenize_dataset
from quantized_lora import (
    DEFAULT_MODEL,
    QuantizedLoraConfig,
    add_lora,
    add_model_arguments,
    load_base_model,
    load_tokenizer,
    model_memory_bytes,
)

LEARNING_RATE = 5e-5
BATCH_SIZE = 2


class TimeMonitoringCallback(TrainerCallback):
    """Report progress from measured speed and stop at the time limit."""

    def __init__(self, max_hours=8):
        self.start_time = time.time()
        self.max_seconds = max_hours * 3600

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        elapsed = time.time() - self.start_time
        if elapsed > self.max_seconds:
            print(f"⏰ Time limit reached ({elapsed/3600:.1f}h). Stopping training...")
            control.should_training_stop = True

    def on_log(self, args, state, control, **kwargs):
        if not state.global_step:
            return
        elapsed = time.time() - self.start_time
        remaining = elapsed / state.global_step * (state.max_steps - state.global_step)
        print(
            f"📊 Step {state.global_step}/{state.max_steps}. Elapsed: {elapsed/3600:.2f}h, "
            f"estimated remaining: {remaining/3600:.2f}h (limit {self.max_seconds/3600:.1f}h)"
        )


class JsonLogCallback(TrainerCallback):
    """Append every logged metric to a JSON-lines file."""

    def __init__(self, path):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kwargs):
        with open(self.path, "a") as f:
            f.write(json.dumps({"step": state.global_step, **(logs or {})}) + "\n")


def setup_overnight_training(
    model_name=DEFAULT_MODEL,
    quantization="nf4",
    dataset_path="renewable_energy_dataset.json",
    output_dir="./overnight_trained_adapter",
    checkpoint_dir="./overnight_lora_checkpoints",
    log_dir="./overnight_logs",
    max_hours=8,
    max_steps=-1,
    use_wandb=False,
):
    """Train an adapter and return the folder it was saved to."""
    print("🌙 Overnight LoRA Fine-Tuning Setup")
    print("=" * 40)
    run_name = f"overnight-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    config = QuantizedLoraConfig(model_name=model_name, quantization=quantization)

    print(f"🔄 Loading {model_name} (base weights: {quantization})...")
    tokenizer = load_tokenizer(model_name)
    model = load_base_model(config)
    print(f"   Model memory: {model_memory_bytes(model) / 1e9:.2f} GB")

    print("🔧 Configuring LoRA adapter...")
    peft_model = add_lora(model, config)

    print("📊 Loading dataset...")
    with open(dataset_path, "r") as f:
        tokenized_dataset = tokenize_dataset(json.load(f), tokenizer)

    training_args = TrainingArguments(
        output_dir=checkpoint_dir,
        num_train_epochs=1,
        max_steps=max_steps,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=4,  # Effective batch size = 8
        learning_rate=LEARNING_RATE,
        warmup_steps=100,
        logging_steps=10,
        save_steps=500,
        save_total_limit=3,
        eval_strategy="no",
        dataloader_num_workers=0,  # Important for CPU training
        fp16=False,
        bf16=False,
        dataloader_pin_memory=False,
        use_cpu=True,
        report_to=["wandb"] if use_wandb else [],
        run_name=run_name,
    )

    if use_wandb:
        import wandb
        wandb.init(
            project="cpu-lora-renewable-energy",
            name=run_name,
            config={**config.to_dict(), "learning_rate": LEARNING_RATE, "batch_size": BATCH_SIZE},
        )

    os.makedirs(log_dir, exist_ok=True)
    trainer = Trainer(
        model=peft_model,
        args=training_args,
        data_collator=DataCollatorForSeq2Seq(tokenizer),
        train_dataset=tokenized_dataset,
        callbacks=[
            TimeMonitoringCallback(max_hours=max_hours),
            JsonLogCallback(os.path.join(log_dir, f"{run_name}.jsonl")),
        ],
    )

    start_time = datetime.now()
    print(f"🚀 Training started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    try:
        trainer.train()
        print("✅ Training finished")
    except KeyboardInterrupt:
        print("⏹️  Training interrupted by user; saving the adapter as it stands")

    peft_model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print("\n🏁 Training Summary:")
    print(f"   Steps: {trainer.state.global_step} of {trainer.state.max_steps}")
    print(f"   Duration: {datetime.now() - start_time}")
    print(f"   Adapter saved to: {output_dir}")

    if use_wandb:
        wandb.finish()
    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Train a LoRA adapter on CPU")
    add_model_arguments(parser)
    parser.add_argument("--dataset", default="renewable_energy_dataset.json")
    parser.add_argument("--output-dir", default="./overnight_trained_adapter")
    parser.add_argument("--max-hours", type=float, default=8)
    parser.add_argument("--max-steps", type=int, default=-1, help="-1 trains for one epoch")
    parser.add_argument("--wandb", action="store_true", help="also log to Weights & Biases")
    args = parser.parse_args()
    setup_overnight_training(
        model_name=args.model,
        quantization=args.quantization,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        max_hours=args.max_hours,
        max_steps=args.max_steps,
        use_wandb=args.wandb,
    )


if __name__ == "__main__":
    main()
