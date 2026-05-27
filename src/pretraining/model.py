"""
GPT-style Transformer model for pre-training (causal language modeling).
Uses HuggingFace GPT-NeoX style with optional RoPE, flash attention.
"""
import logging
import torch
import torch.nn as nn
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
from transformers.models.gpt_neox.modeling_gpt_neox import GPTNeoXAttention

logger = logging.getLogger(__name__)

class CloudeAttention(GPTNeoXAttention):
    """Custom attention with optional FlashAttention-2."""
    def __init__(self, config):
        super().__init__(config)
        self.use_flash = getattr(config, "use_flash_attention", False)
        if self.use_flash:
            try:
                from flash_attn import flash_attn_func
                self.flash_attn_func = flash_attn_func
            except ImportError:
                logger.warning("flash-attn not installed, falling back to normal attention.")
                self.use_flash = False

    def forward(self, hidden_states, attention_mask, **kwargs):
        # Simplified: call parent or flash
        if self.use_flash and hidden_states.device.type == "cuda":
            # Implement flash attention here
            pass
        return super().forward(hidden_states, attention_mask, **kwargs)

def create_pretrain_model(config):
    """Instantiate the model from a PretrainConfig."""
    model_config = GPTNeoXConfig(
        vocab_size=config.model.vocab_size,
        hidden_size=config.model.hidden_size,
        num_hidden_layers=config.model.num_hidden_layers,
        num_attention_heads=config.model.num_attention_heads,
        intermediate_size=config.model.intermediate_size,
        max_position_embeddings=config.model.max_position_embeddings,
        type_vocab_size=config.model.type_vocab_size,
        initializer_range=config.model.initializer_range,
        layer_norm_eps=config.model.layer_norm_eps,
        use_cache=config.model.use_cache,
        tie_word_embeddings=config.model.tie_word_embeddings,
        rope_scaling=config.model.rope_scaling,
        # Our custom flag
        use_flash_attention=getattr(config.model, "use_flash_attention", True),
    )
    model = GPTNeoXForCausalLM(model_config)
    # Optionally replace attention with CloudeAttention
    return model