# Source this before importing Transformers or PyTorch.
cast_runtime_dir=$(pwd -P)
case "$cast_runtime_dir" in
  /nas2/data/janthonio03/*) ;;
  *) printf 'Spatial 작업 디렉터리는 사용자 NAS 아래에 있어야 합니다. %s\n' "$cast_runtime_dir" >&2; return 2 ;;
esac

export XDG_CACHE_HOME="$cast_runtime_dir/.cache"
export XDG_CONFIG_HOME="$cast_runtime_dir/.config"
export XDG_DATA_HOME="$cast_runtime_dir/.local/share"
export XDG_STATE_HOME="$cast_runtime_dir/.local/state"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export HF_MODULES_CACHE="$HF_HOME/modules"
export HF_TOKEN_PATH="$HF_HOME/token"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TORCH_EXTENSIONS_DIR="$TORCH_HOME/extensions"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TMPDIR="$cast_runtime_dir/.tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
unset TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
mkdir -p "$HF_HUB_CACHE" "$HF_MODULES_CACHE" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" \
  "$TRITON_CACHE_DIR" "$TMPDIR" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME"
