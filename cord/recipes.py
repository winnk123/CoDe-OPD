"""Fixed Stage A experiment recipes and task settings."""
MODEL = "Qwen/Qwen2.5-3B-Instruct"

# Stage A & EP-RSI arms (all OPSD arms share the exact same Skill-SD k3 loss & lambda=0.001):
#   - pure_grpo:           pure GRPO baseline without OPSD distillation (lambda=0)
#   - skillsd_base:        plain Skill-SD without gradient projection
#   - skillsd_cord:        Skill-SD + CORD mini-batch parameter-level projection
#   - skillsd_code_local:  Skill-SD + CoDe v1 per-token local non-entropy-reducing projection
#   - skillsd_code_causal: Skill-SD + CoDe v2 within-prompt causal trajectory entropy projection
#   - skillsd_ent_bonus:   Skill-SD + static entropy bonus ablation
#   - ep_rsi:              EP-RSI full dual-loop (Causal-Group CoDe + contrastive novelty skill evolution)
#   - rsi_naive:           Naive RSI ablation (unprojected Skill-SD + unranked online skill summary)
# Legacy names ("skillsd_code", "skillsd", "sdar") are kept for backward compatibility.
METHOD_SPECS = {
    "pure_grpo": {"recipe": "none", "projection_mode": "none"},
    "skillsd_base": {"recipe": "skillsd", "projection_mode": "none"},
    "skillsd_cord": {"recipe": "skillsd", "projection_mode": "cord"},
    "skillsd_code": {"recipe": "skillsd", "projection_mode": "code"},
    "skillsd_code_local": {"recipe": "skillsd", "projection_mode": "code"},
    "skillsd_code_causal": {"recipe": "skillsd", "projection_mode": "code_causal"},
    "skillsd_ent_bonus": {"recipe": "skillsd", "projection_mode": "none", "entropy_coeff": 0.005},
    "ep_rsi": {"recipe": "skillsd", "projection_mode": "code_causal", "rsi_enabled": True, "rsi_naive": False},
    "rsi_naive": {"recipe": "skillsd", "projection_mode": "none", "rsi_enabled": True, "rsi_naive": True},
    "skillsd": {"recipe": "skillsd", "projection_mode": "cord"},
    "sdar": {"recipe": "sdar", "projection_mode": "cord"},
}
METHODS = tuple(METHOD_SPECS.keys())
PROJECTION_MODES = ("none", "cord", "code", "code_causal")

TASKS = {
    "alfworld": {
        "env": "alfworld/AlfredTWEnv",
        "prompt_tokens": 2048,
        "mini_batch": 256,
        "max_steps": 50,
        "final_size": 128,
        "validation": "alfworld_validation.json",
        "test": "alfworld_validation.json",
    },
    "webshop": {
        "env": "Webshop",
        "prompt_tokens": 4096,
        "mini_batch": 64,
        "max_steps": 15,
        "final_size": 500,
        "validation": "webshop_validation.json",
        "test": "webshop_test.json",
    },
}
