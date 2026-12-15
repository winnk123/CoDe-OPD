"""Fixed Stage A experiment recipes and task settings."""
MODEL = "Qwen/Qwen2.5-3B-Instruct"

# Stage A arms (all share the exact same Skill-SD k3 loss & lambda=0.001):
#   - skillsd_base: plain Skill-SD without gradient projection
#   - skillsd_cord: Skill-SD + CORD mini-batch parameter-level projection
#   - skillsd_code: Skill-SD + CoDe per-token one-sided logit-level projection
# Legacy names ("skillsd", "sdar") are kept for backward compatibility.
METHOD_SPECS = {
    "skillsd_base": {"recipe": "skillsd", "projection_mode": "none"},
    "skillsd_cord": {"recipe": "skillsd", "projection_mode": "cord"},
    "skillsd_code": {"recipe": "skillsd", "projection_mode": "code"},
    "skillsd": {"recipe": "skillsd", "projection_mode": "cord"},
    "sdar": {"recipe": "sdar", "projection_mode": "cord"},
}
METHODS = tuple(METHOD_SPECS.keys())
PROJECTION_MODES = ("none", "cord", "code")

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
