import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
from vllm import LLM, SamplingParams
from vllm.sampling_params import SamplingParams
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
from typing import Optional

class QueryRequest(BaseModel):
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    max_tokens: int = 256
    temperature: float = 0.7

app = FastAPI(title="Cloude LLM API")

@app.on_event("startup")
def load_model():
    global llm, tokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/mnt/models/final")
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    args, _ = parser.parse_known_args()
    llm = LLM(model=args.model_path, tensor_parallel_size=args.tensor_parallel_size)
    tokenizer = llm.get_tokenizer()

@app.post("/v1/completions")
def completions(req: QueryRequest):
    sampling_params = SamplingParams(
        temperature=req.temperature,
        top_p=req.top_p,
        max_tokens=req.max_tokens,
    )
    outputs = llm.generate([req.prompt], sampling_params)
    prompt_output = outputs[0]
    text = prompt_output.outputs[0].text
    return {"choices": [{"text": text}]}

@app.post("/v1/chat/completions")
def chat(req: ChatRequest):
    # Convert chat messages to prompt
    prompt = tokenizer.apply_chat_template(
        [m.dict() for m in req.messages], tokenize=False, add_generation_prompt=True
    )
    sampling_params = SamplingParams(
        temperature=req.temperature,
        max_tokens=req.max_tokens,
    )
    outputs = llm.generate([prompt], sampling_params)
    reply = outputs[0].outputs[0].text
    return {"choices": [{"message": {"role": "assistant", "content": reply}}]}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)