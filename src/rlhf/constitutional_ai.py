"""
Constitutional AI: Improve model alignment by generating self-critiques and revisions.
Inspired by Anthropic's approach.
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict
import logging
from datasets import load_dataset
from tqdm import tqdm

logger = logging.getLogger(__name__)

class ConstitutionalAI:
    def __init__(self, model_path: str, reward_model_path: str, principles: List[str]):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16)
        self.reward_model = None  # load reward model similarly
        self.principles = principles

    def generate_response(self, prompt: str, max_length: int = 256) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt")
        outputs = self.model.generate(**inputs, max_new_tokens=max_length, do_sample=True, temperature=0.7)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def critique(self, prompt: str, response: str) -> str:
        """Ask the model to critique its own response based on a principle."""
        critique_prompt = f"""
Given the following principle: {self.principles[0]}

Please critique the following response to the prompt, pointing out any violations or areas for improvement.
Prompt: {prompt}
Response: {response}
Critique:"""
        return self.generate_response(critique_prompt, max_length=150)

    def revise(self, prompt: str, response: str, critique: str) -> str:
        revision_prompt = f"""
Based on the critique below, please rewrite the response to be more aligned with the principles.
Prompt: {prompt}
Original Response: {response}
Critique: {critique}
Revised Response:"""
        return self.generate_response(revision_prompt, max_length=256)

    def run_critique_revision_loop(self, prompts: List[str], num_iterations: int = 1):
        improved_data = []
        for prompt in tqdm(prompts):
            for _ in range(num_iterations):
                response = self.generate_response(prompt)
                critique = self.critique(prompt, response)
                revised = self.revise(prompt, response, critique)
                # Optionally, compute reward and keep the better one
                improved_data.append({"prompt": prompt, "response": revised, "original_response": response})
        return improved_data