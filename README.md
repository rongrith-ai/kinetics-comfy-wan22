# ComfyUI + Wan 2.2 5B TI2V RunPod Serverless Worker

Production-grade RunPod Serverless worker running native **ComfyUI** with **Wan 2.2 5B TI2V** (`wan2.2_ti2v_5B_fp16.safetensors` + `wan2.2_vae.safetensors` + `umt5_xxl_fp8_e4m3fn_scaled.safetensors`) and `ComfyUI-VideoHelperSuite` (`VHS_VideoCombine` H.264 MP4 @ 24 fps).

## Files

- `Dockerfile`: CUDA 12.4 + Python + ComfyUI + `ComfyUI-VideoHelperSuite` + `runpod` + `requests` + `ffmpeg`.
- `entrypoint.sh`: Caches the 3 official `Comfy-Org` Wan 2.2 5B weights to `/runpod-volume/comfyui_models` (if mounted) or `/comfyui/models`, starts ComfyUI on `127.0.0.1:8188`, and launches `handler.py`.
- `handler.py`: RunPod Serverless handler supporting both raw `input.workflow` (for `ComfyServerlessClient`) and simple `input.prompt` TI2V/T2V requests.
- `workflows/wan22_ti2v_api.json`: Verified native ComfyUI API workflow (`Wan22ImageToVideoLatent` + `ModelSamplingSD3` + `VHS_VideoCombine`).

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

### Option B: Simple Prompt (TI2V or T2V)
```json
{
  "input": {
    "prompt": "A cinematic tracking shot of a sunlit street.",
    "negative_prompt": "optional",
    "image_base64": "optional base64 or data URI",
    "image_url": "optional http(s) image URL",
    "width": 1280,
    "height": 704,
    "length": 49,
    "steps": 20,
    "cfg": 5.0,
    "seed": 42
  }
}
```
Omit both `image_base64` and `image_url` to run pure text-to-video (T2V).

### Output
```json
{
  "video": "data:video/mp4;base64,..."
}
```

## RunPod Serverless Deploy Settings

- **GPU**: `48GB GPU` (e.g., A6000 / L40S / A40)
- **Container Disk**: `50GB` (or attach a `/runpod-volume` Network Volume to cache the ~17 GB model weights across cold starts)
- **Active Workers**: `0` (scale-to-zero)
