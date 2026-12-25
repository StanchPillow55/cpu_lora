#!/usr/bin/env python3
"""
LoRA Adapter Setup Smoke Test
Isolate and verify LoRA configuration and loading
"""

import sys

from quantized_lora import QuantizedLoraConfig, add_lora, load_base_model, load_tokenizer

def run_lora_smoke_test():
    """Run smoke test for LoRA setup."""
    print("🔄 Running LoRA setup smoke test...")
    
    config = QuantizedLoraConfig()
    
    # Load model and tokenizer
    try:
        load_tokenizer(config.model_name)
        model = load_base_model(config)
        print("✅ Model and tokenizer loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model or tokenizer: {e}")
        return False
    
    # Configure LoRA adapter
    try:
        lora_model = add_lora(model, config)
        print("✅ LoRA adapter configured successfully")
    except Exception as e:
        print(f"❌ Error configuring LoRA adapter: {e}")
        return False
    
    # Test LoRA model loading
    try:
        lora_model.eval()  # Set to evaluation mode for verification
        print("✅ LoRA model is ready for use")
    except Exception as e:
        print(f"❌ Error with LoRA model: {e}")
        return False

    return True

if __name__ == "__main__":
    if run_lora_smoke_test():
        print("\n🎉 LoRA setup smoke test passed!")
    else:
        print("\n❌ LoRA setup smoke test failed!")
        sys.exit(1)

