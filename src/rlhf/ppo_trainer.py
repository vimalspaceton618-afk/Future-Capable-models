"""
PPO training with KL penalty using the TRL library.
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead, create_reference_model
from datasets import load_dataset
from rlhf.reward_model import RewardModel  # our trained reward model
import logging

logger = logging.getLogger(__name__)

def run_ppo(config_ppo):
    # Load tokenizer and models
    tokenizer = AutoTokenizer.from_pretrained(config_ppo.sft_model_path)
    tokenizer.pad_token = tokenizer.eos_token

    # Base SFT model
    base_model = AutoModelForCausalLMWithValueHead.from_pretrained(config_ppo.sft_model_path)
    ref_model = create_reference_model(base_model)

    # Reward model
    reward_model = RewardModel(config_ppo.reward_model_path)
    reward_model.eval()
    # Freeze reward model
    for param in reward_model.parameters():
        param.requires_grad = False

    # PPO config
    ppo_config = PPOConfig(
        model_name=config_ppo.sft_model_path,
        learning_rate=config_ppo.learning_rate,
        batch_size=config_ppo.per_device_train_batch_size,
        gradient_accumulation_steps=config_ppo.gradient_accumulation_steps,
        ppo_epochs=config_ppo.ppo_epochs,
        mini_batch_size=config_ppo.mini_batch_size,
        kl_penalty=config_ppo.kl_penalty,
        kl_coef=config_ppo.kl_coef,
        cliprange=config_ppo.cliprange,
        vf_coef=config_ppo.vf_coef,
        gamma=config_ppo.gamma,
        lam=config_ppo.lam,
        target_kl=config_ppo.target_kl,
        log_with="wandb",
    )

    ppo_trainer = PPOTrainer(ppo_config, base_model, ref_model, tokenizer)

    # Load prompt dataset
    prompt_dataset = load_dataset("json", data_files=config_ppo.dataset_path, split="train")
    # Convert to list of dicts
    prompts = [{"prompt": p["prompt"]} for p in prompt_dataset]

    # Generation config
    generation_kwargs = {
        "max_new_tokens": config_ppo.response_length,
        "temperature": config_ppo.temperature,
        "top_p": config_ppo.top_p,
        "do_sample": True,
        "pad_token_id": tokenizer.pad_token_id,
    }

    for epoch in range(config_ppo.num_train_epochs):
        for batch_prompts in ppo_trainer.dataloader(prompts):
            # Encode prompts
            inputs = tokenizer(batch_prompts["prompt"], return_tensors="pt", padding=True, truncation=True, max_length=config_ppo.max_seq_length)
            # Generate responses
            response_tensors = ppo_trainer.generate(inputs["input_ids"], **generation_kwargs)
            # Decode
            responses = tokenizer.batch_decode(response_tensors, skip_special_tokens=True)
            # Compute rewards
            rewards = []
            for prompt, response in zip(batch_prompts["prompt"], responses):
                # Simple reward: concatenate prompt+response and use reward model
                full_text = prompt + " " + response
                enc = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=config_ppo.max_seq_length)
                with torch.no_grad():
                    reward = reward_model(enc["input_ids"], enc["attention_mask"]).item()
                rewards.append(reward)
            # Run PPO step
            stats = ppo_trainer.step(inputs["input_ids"], response_tensors, rewards)
            logger.info(f"PPO step stats: {stats}")

    ppo_trainer.save_pretrained(config_ppo.output_dir)