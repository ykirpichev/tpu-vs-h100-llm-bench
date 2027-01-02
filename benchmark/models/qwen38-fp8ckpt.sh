# Model profile: the official FP8 checkpoint of Qwen3.8-27B, which vLLM TorchTPU can convert to INT8 at load.
MODEL_REPO=Qwen/Qwen3.8-27B-FP8
MODEL_DIR=/dev/shm/qwen3.8-27b-fp8
SERVED_NAME=qwen3.8-27b
ALLOW_PATTERNS="['*.json', '*.txt', '*.jinja', '*.safetensors']"
INSTALL_PLUGIN=0
MODEL_ARGS=""
# Thinking mode off, so the 150-token budget goes to the scene report rather than to reasoning.
EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'
