"""
Simple CLI chat interface for testing.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

def chat():
    model_path = input("Enter model path: ")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16, device_map="auto")
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    print("Cloude Chat - type 'exit' to quit.")
    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break
        prompt = f"<s>User: {user_input}\nAssistant:"
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        _ = model.generate(**inputs, streamer=streamer, max_new_tokens=256, temperature=0.7, do_sample=True)
        print()

if __name__ == "__main__":
    chat()