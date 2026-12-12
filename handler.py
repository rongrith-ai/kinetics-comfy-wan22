"""RunPod Serverless handler for ComfyUI + Wan 2.2 14B I2V (FP8)."""

import base64
import copy
import json
import os
import random
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import requests
import runpod

COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
COMFY_INPUT_DIR = Path(os.environ.get("COMFY_INPUT_DIR", "/comfyui/input"))
COMFY_OUTPUT_DIR = Path(os.environ.get("COMFY_OUTPUT_DIR", "/comfyui/output"))
WORKFLOW_PATH = Path(os.environ.get("WAN22_WORKFLOW_PATH", "/app/workflows/wan22_i2v_14b_api.json"))
COMFY_START_TIMEOUT = int(os.environ.get("COMFY_START_TIMEOUT", "120"))

DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)


def wait_for_comfyui(timeout_sec: int = COMFY_START_TIMEOUT) -> None:
    """Wait until ComfyUI responds on /system_stats."""
    deadline = time.monotonic() + timeout_sec
    url = f"{COMFY_URL}/system_stats"
    while time.monotonic() < deadline:
        try:
            resp = requests.get(url, timeout=5)
            if resp.status_code == 200:
                print("[handler] ComfyUI is ready.", flush=True)
                return
        except requests.RequestException:
            pass
        time.sleep(2)
    raise TimeoutError(f"ComfyUI did not become ready within {timeout_sec}s at {url}")


def _save_base64_image(data: str, input_dir: Path) -> str:
    """Decode base64 image (with or without data URI prefix) into ComfyUI input dir."""
    ext = ".png"
    payload = data.strip()
    if payload.startswith("data:") and "," in payload:
        header, payload = payload.split(",", 1)
        if "jpeg" in header or "jpg" in header:
            ext = ".jpg"
        elif "webp" in header:
            ext = ".webp"
    raw = base64.b64decode(payload)
    filename = f"input_{uuid.uuid4().hex}{ext}"
    input_dir.mkdir(parents=True, exist_ok=True)
    (input_dir / filename).write_bytes(raw)
    return filename


def _download_image_url(url: str, input_dir: Path) -> str:
    """Download an image URL into ComfyUI input dir and return its local filename."""
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    content_type = resp.headers.get("Content-Type", "").lower()
    ext = ".png"
    if "jpeg" in content_type or "jpg" in content_type or url.lower().split("?")[0].endswith((".jpg", ".jpeg")):
        ext = ".jpg"
    elif "webp" in content_type or url.lower().split("?")[0].endswith(".webp"):
        ext = ".webp"
    filename = f"input_{uuid.uuid4().hex}{ext}"
    input_dir.mkdir(parents=True, exist_ok=True)
    (input_dir / filename).write_bytes(resp.content)
    return filename


def _stage_image(image_base64: Optional[str] = None, image_url: Optional[str] = None) -> Optional[str]:
    """Save an input image from base64 or URL to ComfyUI input dir."""
    if image_base64:
        return _save_base64_image(image_base64, COMFY_INPUT_DIR)
    if image_url:
        return _download_image_url(image_url, COMFY_INPUT_DIR)
    return None


def _prepare_raw_workflow(workflow: Dict[str, Any]) -> Dict[str, Any]:
    """Stage any remote URLs or base64 strings inside LoadImage nodes of a raw workflow."""
    prepared = copy.deepcopy(workflow)
    for node in prepared.values():
        if not isinstance(node, dict) or node.get("class_type") != "LoadImage":
            continue
        inputs = node.get("inputs", {})
        image_val = inputs.get("image")
        if not isinstance(image_val, str) or not image_val.strip():
            continue
        if image_val.startswith(("http://", "https://")):
            inputs["image"] = _download_image_url(image_val, COMFY_INPUT_DIR)
        elif image_val.startswith("data:image/"):
            inputs["image"] = _save_base64_image(image_val, COMFY_INPUT_DIR)
    return prepared


def _build_simple_workflow(job_input: Dict[str, Any]) -> Dict[str, Any]:
    """Populate the default Wan 2.2 14B I2V workflow from simple job input parameters."""
    workflow = json.loads(WORKFLOW_PATH.read_text(encoding="utf-8"))

    prompt = str(job_input.get("prompt", "")).strip()
    if not prompt:
        raise ValueError("Missing 'prompt' (or 'workflow') in job input.")
    workflow["93"]["inputs"]["text"] = prompt

    negative_prompt = job_input.get("negative_prompt")
    workflow["89"]["inputs"]["text"] = (
        str(negative_prompt) if negative_prompt is not None else DEFAULT_NEGATIVE_PROMPT
    )

    latent_inputs = workflow["98"]["inputs"]
    if "width" in job_input and job_input["width"] is not None:
        latent_inputs["width"] = int(job_input["width"])
    if "height" in job_input and job_input["height"] is not None:
        latent_inputs["height"] = int(job_input["height"])
    if "length" in job_input and job_input["length"] is not None:
        latent_inputs["length"] = int(job_input["length"])

    high_sampler = workflow["86"]["inputs"]
    low_sampler = workflow["85"]["inputs"]

    steps = int(job_input["steps"]) if job_input.get("steps") is not None else int(high_sampler["steps"])
    if steps < 2:
        raise ValueError("'steps' must be >= 2 for dual-stage high/low noise sampling.")
    split_step = (
        int(job_input["split_step"])
        if job_input.get("split_step") is not None
        else steps // 2
    )
    split_step = max(1, min(steps - 1, split_step))

    high_sampler["steps"] = steps
    high_sampler["start_at_step"] = 0
    high_sampler["end_at_step"] = split_step

    low_sampler["steps"] = steps
    low_sampler["start_at_step"] = split_step
    low_sampler["end_at_step"] = steps

    if "cfg" in job_input and job_input["cfg"] is not None:
        cfg = float(job_input["cfg"])
        high_sampler["cfg"] = cfg
        low_sampler["cfg"] = cfg

    seed = job_input.get("seed")
    if seed is None or int(seed) < 0:
        high_sampler["noise_seed"] = random.randint(0, 2**31 - 1)
    else:
        high_sampler["noise_seed"] = int(seed)

    if "fps" in job_input and job_input["fps"] is not None:
        workflow["60"]["inputs"]["frame_rate"] = int(job_input["fps"])

    image_filename = _stage_image(
        image_base64=job_input.get("image_base64"),
        image_url=job_input.get("image_url"),
    )
    if not image_filename:
        raise ValueError("Wan 2.2 14B I2V requires 'image_base64' or 'image_url' (or a raw 'workflow').")
    workflow["97"]["inputs"]["image"] = image_filename

    return workflow


def queue_prompt(workflow: Dict[str, Any]) -> str:
    """Submit workflow to ComfyUI /prompt and return prompt_id; log full body on 400."""
    payload = {"prompt": workflow, "client_id": uuid.uuid4().hex}
    resp = requests.post(f"{COMFY_URL}/prompt", json=payload, timeout=30)
    if resp.status_code != 200:
        print(
            f"[handler] ComfyUI /prompt error {resp.status_code}: {resp.text}",
            file=sys.stderr,
            flush=True,
        )
        raise RuntimeError(f"ComfyUI /prompt failed ({resp.status_code}): {resp.text}")
    data = resp.json()
    return str(data["prompt_id"])


def wait_for_completion(prompt_id: str, timeout_sec: int = 900) -> Dict[str, Any]:
    """Poll ComfyUI /history/{prompt_id} until execution finishes."""
    deadline = time.monotonic() + timeout_sec
    url = f"{COMFY_URL}/history/{prompt_id}"
    while time.monotonic() < deadline:
        resp = requests.get(url, timeout=15)
        if resp.status_code == 200:
            history = resp.json()
            if prompt_id in history:
                entry = history[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI execution failed: {json.dumps(status)}")
                return entry
        time.sleep(2)
    raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out after {timeout_sec}s")


def _extract_output_mp4(history_entry: Dict[str, Any]) -> Path:
    """Locate the generated .mp4 file in ComfyUI's output directory."""
    outputs = history_entry.get("outputs", {})
    for node_output in outputs.values():
        if not isinstance(node_output, dict):
            continue
        for key in ("gifs", "videos", "images"):
            items = node_output.get(key, [])
            if not isinstance(items, list):
                continue
            for item in items:
                filename = str(item.get("filename", ""))
                if filename.lower().endswith(".mp4"):
                    subfolder = str(item.get("subfolder", "")).strip("/")
                    candidate = COMFY_OUTPUT_DIR / subfolder / filename if subfolder else COMFY_OUTPUT_DIR / filename
                    if candidate.is_file():
                        return candidate
    raise FileNotFoundError(f"No .mp4 output found in ComfyUI history: {json.dumps(outputs)}")


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    """RunPod Serverless entrypoint handling raw ComfyUI workflows or simple TI2V prompts."""
    job_input = job.get("input") or {}
    if not isinstance(job_input, dict):
        raise ValueError("job['input'] must be a JSON object.")

    if "workflow" in job_input and isinstance(job_input["workflow"], dict):
        workflow = _prepare_raw_workflow(job_input["workflow"])
    else:
        workflow = _build_simple_workflow(job_input)

    prompt_id = queue_prompt(workflow)
    history_entry = wait_for_completion(prompt_id)
    mp4_path = _extract_output_mp4(history_entry)

    video_b64 = base64.b64encode(mp4_path.read_bytes()).decode("ascii")
    return {"video": f"data:video/mp4;base64,{video_b64}"}


if __name__ == "__main__":
    wait_for_comfyui()
    runpod.serverless.start({"handler": handler})
