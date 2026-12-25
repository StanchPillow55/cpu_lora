#!/bin/bash

# CPU-Optimized LoRA Fine-Tuning Quick Start Script

echo "🚀 Starting CPU-Optimized LoRA Fine-Tuning Environment..."

# Activate virtual environment
echo "📦 Activating virtual environment (cpu_lora_env)..."
source cpu_lora_env/bin/activate

# Check if activation was successful
if [[ "$VIRTUAL_ENV" != "" ]]; then
    echo "✅ Virtual environment activated: $VIRTUAL_ENV"
else
    echo "❌ Failed to activate virtual environment"
    exit 1
fi

# Check the quantized LoRA code offline before anything large is loaded
python3 test_quantized_lora.py || exit 1

echo ""
echo "Next steps:"
echo "  python3 run_all_smoke_tests.py            # also tests on TinyLlama (2.2 GB download)"
echo "  python3 overnight_training.py --max-steps 3   # short trial run"
echo "  python3 week2_3_workflow.py               # setup, overnight training, evaluation"
