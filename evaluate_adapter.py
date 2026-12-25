#!/usr/bin/env python3
"""
Evaluation Script for Fine-tuned LoRA Adapter
Post-training sanity check with AlpacaEval and basic metrics
"""

import torch
import json
import transformers
from packaging import version
assert version.parse(transformers.__version__) >= version.parse("4.8.0"), "This script requires transformers >= 4.8.0"
import os
from peft import PeftModel
import argparse
from contextlib import nullcontext
import numpy as np
from typing import List, Dict

from quantized_lora import (
    DEFAULT_MODEL,
    QuantizedLoraConfig,
    add_model_arguments,
    load_base_model,
    load_tokenizer,
)

class AdapterEvaluator:
    def __init__(self, base_model_name: str = DEFAULT_MODEL, quantization: str = "nf4"):
        self.config = QuantizedLoraConfig(model_name=base_model_name, quantization=quantization)
        self.base_model_name = base_model_name
        self.model = None
        self.tokenizer = None
        
    def load_models(self, adapter_path: str = "./overnight_trained_adapter"):
        """Load the base model once, with the trained adapter attached.
        
        PEFT inserts the adapter into the base model itself, so base-model
        numbers come from the same object with the adapter switched off.
        """
        if not os.path.exists(os.path.join(adapter_path, "adapter_config.json")):
            raise FileNotFoundError(
                f"No trained adapter at {adapter_path}. Run overnight_training.py first."
            )
        print("🔄 Loading models for evaluation...")
        self.tokenizer = load_tokenizer(self.base_model_name)
        self.model = PeftModel.from_pretrained(load_base_model(self.config), adapter_path)
        self.model.eval()
        print("✅ Models loaded successfully")
            
    def _adapter(self, enabled: bool):
        return nullcontext() if enabled else self.model.disable_adapter()
            
    def generate_response(self, prompt: str, use_adapter: bool, max_length: int = 200) -> str:
        """Generate a response with or without the trained adapter."""
        inputs = self.tokenizer(prompt, return_tensors="pt")
        
        with torch.no_grad(), self._adapter(use_adapter):
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        
    def evaluate_on_test_questions(self, test_questions: List[str]) -> Dict:
        """Evaluate both models on test questions."""
        results = {
            "base_model_responses": [],
            "fine_tuned_responses": [],
            "questions": test_questions
        }
        
        print("🧪 Evaluating models on test questions...")
        
        for i, question in enumerate(test_questions):
            print(f"   Question {i+1}/{len(test_questions)}: {question[:50]}...")
            
            # Format question as in training
            formatted_question = f"Question: {question}\nAnswer:"
            
            # Get base model response
            base_response = self.generate_response(formatted_question, use_adapter=False)
            results["base_model_responses"].append(base_response)
            
            # Get fine-tuned model response
            ft_response = self.generate_response(formatted_question, use_adapter=True)
            results["fine_tuned_responses"].append(ft_response)
            
        return results
        
    def calculate_perplexity(self, text_samples: List[str], use_adapter: bool) -> float:
        """Calculate average perplexity on text samples."""
        print("📊 Calculating perplexity...")
        
        perplexities = []
        
        for text in text_samples[:10]:  # Limit to 10 samples for speed
            inputs = self.tokenizer.encode(text, return_tensors="pt", truncation=True, max_length=512)
            
            with torch.no_grad(), self._adapter(use_adapter):
                outputs = self.model(inputs, labels=inputs)
                loss = outputs.loss
                perplexity = torch.exp(loss)
                perplexities.append(perplexity.item())
                
        avg_perplexity = np.mean(perplexities)
        return avg_perplexity
        
    def run_basic_alpaca_eval(self, results: Dict) -> Dict:
        """Run basic AlpacaEval-style evaluation."""
        print("🦙 Running basic AlpacaEval-style evaluation...")
        
        evaluation_metrics = {
            "response_lengths": {
                "base_model": [],
                "fine_tuned": []
            },
            "contains_domain_keywords": {
                "base_model": 0,
                "fine_tuned": 0
            }
        }
        
        # Domain-specific keywords for renewable energy
        domain_keywords = [
            "solar", "wind", "renewable", "energy", "power", "electricity",
            "battery", "storage", "hydro", "geothermal", "turbine", "panel",
            "sustainable", "carbon", "emission", "fossil", "fuel"
        ]
        
        for base_resp, ft_resp in zip(results["base_model_responses"], results["fine_tuned_responses"]):
            # Response length analysis
            evaluation_metrics["response_lengths"]["base_model"].append(len(base_resp.split()))
            evaluation_metrics["response_lengths"]["fine_tuned"].append(len(ft_resp.split()))
            
            # Domain keyword analysis
            base_keywords = sum(1 for keyword in domain_keywords if keyword.lower() in base_resp.lower())
            ft_keywords = sum(1 for keyword in domain_keywords if keyword.lower() in ft_resp.lower())
            
            evaluation_metrics["contains_domain_keywords"]["base_model"] += base_keywords
            evaluation_metrics["contains_domain_keywords"]["fine_tuned"] += ft_keywords
            
        # Calculate averages
        evaluation_metrics["avg_response_length"] = {
            "base_model": np.mean(evaluation_metrics["response_lengths"]["base_model"]),
            "fine_tuned": np.mean(evaluation_metrics["response_lengths"]["fine_tuned"])
        }
        
        return evaluation_metrics
        
    def generate_evaluation_report(self, results: Dict, metrics: Dict, perplexity: Dict) -> str:
        """Generate a comprehensive evaluation report."""
        report = []
        report.append("=" * 60)
        report.append("🔍 LORA ADAPTER EVALUATION REPORT")
        report.append("=" * 60)
        report.append("")
        
        # Perplexity comparison
        report.append("📊 PERPLEXITY ANALYSIS:")
        report.append(f"   Base Model Perplexity: {perplexity['base_model']:.2f}")
        report.append(f"   Fine-tuned Perplexity: {perplexity['fine_tuned']:.2f}")
        
        improvement = perplexity['base_model'] - perplexity['fine_tuned']
        if improvement > 0:
            report.append(f"   ✅ Improvement: {improvement:.2f} (Lower is better)")
        else:
            report.append(f"   ⚠️  Regression: {abs(improvement):.2f}")
        report.append("")
        
        # Response length analysis
        report.append("📝 RESPONSE LENGTH ANALYSIS:")
        report.append(f"   Base Model Avg Length: {metrics['avg_response_length']['base_model']:.1f} words")
        report.append(f"   Fine-tuned Avg Length: {metrics['avg_response_length']['fine_tuned']:.1f} words")
        report.append("")
        
        # Domain knowledge analysis
        report.append("🎯 DOMAIN KNOWLEDGE ANALYSIS:")
        report.append(f"   Base Model Domain Keywords: {metrics['contains_domain_keywords']['base_model']}")
        report.append(f"   Fine-tuned Domain Keywords: {metrics['contains_domain_keywords']['fine_tuned']}")
        
        keyword_improvement = metrics['contains_domain_keywords']['fine_tuned'] - metrics['contains_domain_keywords']['base_model']
        if keyword_improvement > 0:
            report.append(f"   ✅ Improvement: +{keyword_improvement} domain-specific terms")
        else:
            report.append(f"   ⚠️  No improvement in domain specificity")
        report.append("")
        
        # Sample comparisons
        report.append("💬 SAMPLE RESPONSE COMPARISONS:")
        for i, (question, base_resp, ft_resp) in enumerate(zip(
            results['questions'][:3], 
            results['base_model_responses'][:3], 
            results['fine_tuned_responses'][:3]
        )):
            report.append(f"\n   Question {i+1}: {question}")
            report.append(f"   Base Model: {base_resp[:100]}...")
            report.append(f"   Fine-tuned: {ft_resp[:100]}...")
            report.append("")
        
        return "\n".join(report)

def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Compare the base model with the trained adapter")
    add_model_arguments(parser)
    parser.add_argument("--adapter", default="./overnight_trained_adapter")
    args = parser.parse_args()
    
    print("🔍 Starting LoRA Adapter Evaluation")
    print("=" * 40)
    
    # Test questions for evaluation
    test_questions = [
        "What is renewable energy?",
        "How do solar panels work?",
        "What are the benefits of wind energy?",
        "How is hydroelectric power generated?",
        "What is the role of battery storage in renewable energy systems?",
        "What factors affect solar panel efficiency?",
        "How does geothermal energy work?",
        "What are the environmental benefits of renewable energy?"
    ]
    
    # Initialize evaluator
    evaluator = AdapterEvaluator(args.model, args.quantization)
    
    # Load models
    evaluator.load_models(args.adapter)
    
    # Run evaluation
    results = evaluator.evaluate_on_test_questions(test_questions)
    
    # Calculate perplexity
    sample_texts = [f"Question: {q}\nAnswer: Sample answer about renewable energy." for q in test_questions]
    base_perplexity = evaluator.calculate_perplexity(sample_texts, use_adapter=False)
    ft_perplexity = evaluator.calculate_perplexity(sample_texts, use_adapter=True)
    
    perplexity_results = {
        "base_model": base_perplexity,
        "fine_tuned": ft_perplexity
    }
    
    # Run basic AlpacaEval
    metrics = evaluator.run_basic_alpaca_eval(results)
    
    # Generate and save report
    report = evaluator.generate_evaluation_report(results, metrics, perplexity_results)
    
    # Save detailed results
    with open("evaluation_results.json", "w") as f:
        json.dump({
            "results": results,
            "metrics": metrics,
            "perplexity": perplexity_results
        }, f, indent=2)
    
    # Save report
    with open("evaluation_report.txt", "w") as f:
        f.write(report)
    
    print(report)
    print("\n✅ Evaluation complete!")
    print("📄 Detailed results saved to: evaluation_results.json")
    print("📄 Report saved to: evaluation_report.txt")

if __name__ == "__main__":
    main()
