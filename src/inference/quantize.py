"""
Quantize the trained model to 4-bit (GPTQ/AWQ) or 8-bit for efficient inference.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import logging

logger = logging.getLogger(__name__)

def quantize_model(model_path: str, output_path: str, quantization: str = "4bit"):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if quantization == "8bit":
        quant_config = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForCausalLM.from_pretrained(model_path, quantization_config=quant_config)
    elif quantization == "4bit":
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        model = AutoModelForCausalLM.from_pretrained(model_path, quantization_config=quant_config)
    else:
        raise ValueError("Unsupported quantization")

    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)
    logger.info(f"Quantized model saved to {output_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--quantization", default="4bit")
    args = parser.parse_args()
    quantize_model(args.model_path, args.output_path, args.quantization)