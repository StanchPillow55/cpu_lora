#!/usr/bin/env python3
"""
LoRA Adapter Setup for CPU-Optimized Fine-Tuning
TinyLlama-1.1B with rank=8, alpha=16, CPU-only
"""

import transformers
from packaging import version
assert version.parse(transformers.__version__) >= version.parse("4.8.0"), "This script requires transformers >= 4.8.0"
from peft import PeftModel
import argparse
import json
from datasets import Dataset
import os

from quantized_lora import (
    DEFAULT_MODEL,
    QuantizedLoraConfig,
    add_lora,
    add_model_arguments,
    load_base_model,
    load_tokenizer,
    model_memory_bytes,
)

def tokenize_dataset(data, tokenizer, max_length: int = 512) -> Dataset:
    """Tokenize Alpaca-style records for causal LM training.

    Rows are left unpadded; pad them per batch with DataCollatorForSeq2Seq, which
    masks padding but keeps the end-of-sequence label. (TinyLlama uses the same
    token for both, so masking by token id would hide every end of answer.)
    """
    dataset = Dataset.from_list(data)

    def tokenize_function(examples):
        texts = [
            f"Question: {instruction}\nAnswer: {output}{tokenizer.eos_token}"
            for instruction, output in zip(examples["instruction"], examples["output"])
        ]
        tokenized = tokenizer(texts, truncation=True, max_length=max_length)
        return {
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"],
            "labels": [list(ids) for ids in tokenized["input_ids"]],
        }

    return dataset.map(tokenize_function, batched=True, remove_columns=dataset.column_names)

class LoRAAdapterSetup:
    def __init__(self, model_name: str = DEFAULT_MODEL, quantization: str = "nf4"):
        self.config = QuantizedLoraConfig(model_name=model_name, quantization=quantization)
        self.model_name = model_name
        self.device = "cpu"
        self.model = None
        self.tokenizer = None
        self.peft_model = None
        
    def load_model_and_tokenizer(self):
        """Load the base model and tokenizer."""
        print(f"🔄 Loading model: {self.model_name}")
        
        self.tokenizer = load_tokenizer(self.model_name)
        self.model = load_base_model(self.config)
        
        print(f"   Base weights: {self.config.quantization}, "
              f"{model_memory_bytes(self.model) / 1e9:.2f} GB")
        print(f"✅ Model loaded successfully on {self.device}")
        
    def configure_lora(self):
        """Configure LoRA adapter with specified parameters."""
        print("🔧 Configuring LoRA adapter...")
        
        lora_config = self.config.lora_config()
        self.peft_model = add_lora(self.model, self.config)
        
        print("✅ LoRA adapter configured successfully")
        return lora_config
        
    def prepare_dataset(self, dataset_path: str = "renewable_energy_dataset.json"):
        """Prepare dataset for training."""
        print(f"📊 Loading dataset from {dataset_path}")
        
        # Load dataset
        with open(dataset_path, 'r') as f:
            data = json.load(f)
            
        tokenized_dataset = tokenize_dataset(data, self.tokenizer)
        
        print(f"✅ Dataset prepared: {len(tokenized_dataset)} examples")
        return tokenized_dataset
        
    def save_adapter(self, output_dir: str = "./lora_adapter"):
        """Save the LoRA adapter."""
        if self.peft_model is None:
            raise ValueError("LoRA model not configured. Run configure_lora() first.")
            
        os.makedirs(output_dir, exist_ok=True)
        self.peft_model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        print(f"✅ LoRA adapter saved to {output_dir}")
        
    def load_adapter(self, adapter_path: str = "./lora_adapter"):
        """Load a previously saved LoRA adapter."""
        print(f"🔄 Loading LoRA adapter from {adapter_path}")
        
        # Load base model first if not loaded
        if self.model is None:
            self.load_model_and_tokenizer()
            
        # Load the PEFT model
        self.peft_model = PeftModel.from_pretrained(self.model, adapter_path)
        
        print("✅ LoRA adapter loaded successfully")

def main():
    """Main function to demonstrate LoRA setup."""
    print("🚀 LoRA Adapter Setup for CPU-Optimized Fine-Tuning")
    print("=" * 55)
    
    parser = argparse.ArgumentParser(description="Create an untrained LoRA adapter")
    add_model_arguments(parser)
    parser.add_argument("--output-dir", default="./initial_lora_adapter")
    args = parser.parse_args()
    
    # Initialize setup
    lora_setup = LoRAAdapterSetup(args.model, args.quantization)
    
    # Load model and tokenizer
    lora_setup.load_model_and_tokenizer()
    
    # Configure LoRA
    lora_config = lora_setup.configure_lora()
    
    # Display configuration
    print("\n📋 LoRA Configuration:")
    print(f"  - Rank (r): {lora_config.r}")
    print(f"  - Alpha (α): {lora_config.lora_alpha}")
    print(f"  - Target modules: {lora_config.target_modules}")
    print(f"  - Dropout: {lora_config.lora_dropout}")
    print(f"  - Task type: {lora_config.task_type}")
    
    # Save initial adapter
    lora_setup.save_adapter(args.output_dir)
    
    print("\n✅ LoRA setup complete!")
    print("🎯 Ready for training with the configured adapter.")

if __name__ == "__main__":
    main()
