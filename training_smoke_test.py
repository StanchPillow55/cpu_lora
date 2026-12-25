#!/usr/bin/env python3
"""
Training Smoke Test
Isolate and verify training setup with minimal steps
"""

import json
import shutil
import sys
import tempfile
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

from lora_adapter_setup import tokenize_dataset
from quantized_lora import QuantizedLoraConfig, add_lora, load_base_model, load_tokenizer

def run_training_smoke_test():
    """Run a minimal training smoke test."""
    print("🔄 Running training smoke test...")
    
    config = QuantizedLoraConfig()
    output_dir = tempfile.mkdtemp(prefix="cpu_lora_smoke_")
    
    try:
        # Load model and tokenizer
        print("   Loading model and tokenizer...")
        tokenizer = load_tokenizer(config.model_name)
        peft_model = add_lora(load_base_model(config), config)
        
        # Load dataset (just first 10 examples for smoke test)
        print("   Loading small dataset sample...")
        with open("renewable_energy_dataset.json", 'r') as f:
            data = json.load(f)
        
        # Use only first 10 examples for quick test
        small_data = data[:10]
        tokenized_dataset = tokenize_dataset(small_data, tokenizer, max_length=128)
        
        # Setup minimal training arguments
        print("   Setting up training arguments...")
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=1,  # Just 1 epoch
            per_device_train_batch_size=1,  # Smallest batch size
            max_steps=2,  # Only 2 steps for smoke test
            logging_steps=1,
            save_steps=999999,  # Don't save checkpoints
            dataloader_num_workers=0,
            fp16=False,
            bf16=False,
            dataloader_pin_memory=False,
            report_to=[],  # No reporting for smoke test
            use_cpu=True
        )
        
        # Setup trainer
        print("   Setting up trainer...")
        trainer = Trainer(
            model=peft_model,
            args=training_args,
            data_collator=DataCollatorForSeq2Seq(tokenizer),
            train_dataset=tokenized_dataset
        )
        
        # Run minimal training
        print("   Running 2 training steps...")
        trainer.train()
        
        print("✅ Training smoke test completed successfully")
        
        return True
        
    except Exception as e:
        print(f"❌ Training smoke test failed: {e}")
        return False
    finally:
        shutil.rmtree(output_dir, ignore_errors=True)

if __name__ == "__main__":
    if run_training_smoke_test():
        print("\n🎉 Training smoke test passed!")
    else:
        print("\n❌ Training smoke test failed!")
        sys.exit(1)
