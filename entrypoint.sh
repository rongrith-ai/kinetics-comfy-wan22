#!/usr/bin/env bash
set -euo pipefail

if [ -d "/runpod-volume" ]; then
    MODEL_ROOT="/runpod-volume/comfyui_models"
    echo "[entrypoint] Using RunPod Network Volume at ${MODEL_ROOT}"
else
    MODEL_ROOT="/comfyui/models"
    echo "[entrypoint] No /runpod-volume mounted; using ${MODEL_ROOT}"
fi

mkdir -p \
    "${MODEL_ROOT}/diffusion_models" \
    "${MODEL_ROOT}/vae" \
    "${MODEL_ROOT}/text_encoders" \
    "${MODEL_ROOT}/clip_vision" \
    /comfyui/models/diffusion_models \
    /comfyui/models/vae \
    /comfyui/models/text_encoders \
    /comfyui/models/clip_vision \
    /comfyui/input \
    /comfyui/output

download_if_missing() {
    local url="$1"
    local dest="$2"
    local comfy_link="$3"

    if [ ! -f "${dest}" ]; then
        echo "[entrypoint] Downloading $(basename "${dest}")..."
        wget -q --show-progress -O "${dest}.tmp" "${url}"
        mv "${dest}.tmp" "${dest}"
    else
        echo "[entrypoint] Found cached $(basename "${dest}")"
    fi

    if [ "${dest}" != "${comfy_link}" ] && [ ! -e "${comfy_link}" ]; then
        ln -s "${dest}" "${comfy_link}"
    fi
}

download_if_missing \
    "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors" \
    "${MODEL_ROOT}/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors" \
    "/comfyui/models/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors"

download_if_missing \
    "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan2.2_vae.safetensors" \
    "${MODEL_ROOT}/vae/wan2.2_vae.safetensors" \
    "/comfyui/models/vae/wan2.2_vae.safetensors"

download_if_missing \
    "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" \
    "${MODEL_ROOT}/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" \
    "/comfyui/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"

if [ "${ENABLE_WAN_FLF2V:-1}" = "1" ]; then
    download_if_missing \
        "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/diffusion_models/wan2.1_flf2v_720p_14B_fp8_e4m3fn.safetensors" \
        "${MODEL_ROOT}/diffusion_models/wan2.1_flf2v_720p_14B_fp8_e4m3fn.safetensors" \
        "/comfyui/models/diffusion_models/wan2.1_flf2v_720p_14B_fp8_e4m3fn.safetensors"

    download_if_missing \
        "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors" \
        "${MODEL_ROOT}/vae/wan_2.1_vae.safetensors" \
        "/comfyui/models/vae/wan_2.1_vae.safetensors"

    download_if_missing \
        "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/clip_vision/clip_vision_h.safetensors" \
        "${MODEL_ROOT}/clip_vision/clip_vision_h.safetensors" \
        "/comfyui/models/clip_vision/clip_vision_h.safetensors"
fi

echo "[entrypoint] Starting ComfyUI on 127.0.0.1:8188..."
python3 -u /comfyui/main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch &

echo "[entrypoint] Starting RunPod Serverless handler..."
exec python3 -u /app/handler.py
