# ComfyUI + Wan 2.2 14B I2V (FP8) RunPod Serverless Worker

Production-grade RunPod Serverless worker running native **ComfyUI** with **Wan 2.2 14B I2V (FP8)** (`wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors` + `wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors` + `wan_2.1_vae.safetensors` + `umt5_xxl_fp8_e4m3fn_scaled.safetensors`) and `ComfyUI-VideoHelperSuite` (`VHS_VideoCombine` H.264 MP4 @ 16 fps).

## Files

- `Dockerfile`: CUDA 12.6 + Python + ComfyUI + `ComfyUI-VideoHelperSuite` + `runpod` + `requests` + `ffmpeg`.
- `entrypoint.sh`: Caches the 4 official `Comfy-Org` Wan 2.2 14B I2V FP8 weights (~35.5 GB total) to `/runpod-volume/comfyui_models` (if mounted) or `/comfyui/models`, starts ComfyUI on `127.0.0.1:8188`, and launches `handler.py`.
- `handler.py`: RunPod Serverless handler supporting both raw `input.workflow` (for `ComfyServerlessClient`) and simple `input.prompt` + `image_base64`/`image_url` I2V requests with dual-stage high-noise/low-noise `KSamplerAdvanced` scheduling.
- `workflows/wan22_i2v_14b_api.json`: Verified native ComfyUI API workflow (`WanImageToVideo` + `ModelSamplingSD3` shift `5.0` + dual `KSamplerAdvanced` + `VHS_VideoCombine`).

## Input / Output Contract

### Option A: Raw ComfyUI Workflow (`ComfyServerlessClient`)
```json
{
  "input": {
    "workflow": { "...": "ComfyUI API-format JSON" }
  }
}
```
Any `LoadImage` node with an `http(s)://` URL or `data:image/...;base64,...` string is automatically staged into `/comfyui/input`.

### Option B: Simple Prompt (I2V)
```json
{
  "input": {
    "prompt": "A cinematic tracking shot of a sunlit street.",
    "negative_prompt": "optional",
    "image_base64": "base64 or data URI (or use image_url)",
    "image_url": "http(s) image URL",
    "width": 640,
    "height": 640,
    "length": 81,
    "steps": 20,
    "split_step": 10,
    "cfg": 3.5,
    "seed": 42,
    "fps": 16
  }
}
```

### Output
```json
{
  "video": "data:video/mp4;base64,..."
}
```

## RunPod Serverless Deploy Settings

- **GPU**: `48GB GPU` (e.g., A6000 / L40S / A40)
- **Container Disk**: **80 GB** minimum for 14B (or attach a `/runpod-volume` Network Volume to cache the ~35.5 GB model weights across cold starts)
- **Active Workers**: `0` (scale-to-zero)
