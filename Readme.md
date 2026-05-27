# Cloude - A Complete LLM Training Pipeline

Cloude is a production‑grade, open‑source framework to **train your own large language model** from raw internet data to a conversational assistant.  
The pipeline includes:

- 🌐 **Raw Internet Data** – downloading and cleaning CommonCrawl
- 🧹 **Data Processing** – deduplication, language filtering, tokenizer training
- 🏗️ **Pre‑training** – scalable transformer (GPT‑NeoX style) with DeepSpeed ZeRO‑3
- 🎯 **Supervised Fine‑Tuning (SFT)** – instruction tuning
- 🏆 **RLHF + Constitutional AI** – reward model, PPO, and self‑improvement
- ⚡ **Inference** – quantization (4‑bit/8‑bit) and vLLM server with chat API

All stages are driven by simple YAML configuration files – no code changes required to scale from 1B to 100B+ parameters.

---

## Project Structure
