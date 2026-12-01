import os

# Ensure Hugging Face always caches to /workspace to avoid filling the small /root partition
if os.path.exists("/workspace"):
    os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
    os.makedirs("/workspace/.cache/huggingface", exist_ok=True)

import io
import base64
import json
import glob
import torch
import asyncio
import threading
import time
import re
import random
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional

from nacl.public import PublicKey, PrivateKey, Box

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from diffusers import AutoencoderKL, StableDiffusionXLPipeline, DPMSolverMultistepScheduler
from PIL import Image
from PIL.PngImagePlugin import PngInfo

# --- Configuration ---
APP_TITLE = "SDXL API"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_ID = os.environ.get("MODEL_ID", "stabilityai/stable-diffusion-xl-base-1.0")
DEFAULT_NEG_PROMPT = "blurry, low quality, distorted, deformed, extra limbs, watermark, text, logo, bad anatomy"

# --- Global State ---
GALLERY_LOCK = threading.Lock()
GALLERY_CACHE = []
CACHE_INITIALIZED = False

# --- Vault Encryption State (Public-Key Only on Server) ---
VAULT_PUBKEY_PATH = os.path.join(OUTPUT_DIR, ".vault_pubkey")
VAULT_LOCK = threading.Lock()
VAULT_PUBKEY: Optional[str] = None

def load_vault_pubkey() -> Optional[str]:
    global VAULT_PUBKEY
    with VAULT_LOCK:
        if os.path.exists(VAULT_PUBKEY_PATH):
            try:
                with open(VAULT_PUBKEY_PATH, "r") as f:
                    key = f.read().strip()
                if key:
                    PublicKey(base64.b64decode(key))
                    VAULT_PUBKEY = key
                    return key
            except Exception as e:
                print(f"⚠️ Invalid stored vault public key ignored: {e}")
        return VAULT_PUBKEY

def get_vault_pubkey() -> Optional[str]:
    with VAULT_LOCK:
        return VAULT_PUBKEY

def encrypt_bytes_for_vault(data: bytes, pubkey_b64: str) -> bytes:
    """Encrypts bytes using ephemeral X25519 + XSalsa20-Poly1305 (NaCl Box).
    Output format: [32-byte ephemeral_pk][24-byte nonce][ciphertext].
    The server never sees or stores the private key.
    """
    recipient_pk = PublicKey(base64.b64decode(pubkey_b64))
    ephemeral_sk = PrivateKey.generate()
    box = Box(ephemeral_sk, recipient_pk)
    return bytes(ephemeral_sk.public_key) + box.encrypt(data)

load_vault_pubkey()

# Continuous Generation Server State (survives mobile browser sleep/disconnect)
CONTINUOUS_LOCK = threading.Lock()
GPU_LOCK = threading.Lock()  # Serializes GPU inference only (I/O & encryption run off-lock)
IO_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="img-io")
MANIFEST_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="manifest-io")
CONTINUOUS_RUNNING = False
CONTINUOUS_STATS = {
    "active": False,
    "prompt": "",
    "total_generated": 0,
    "last_image": None,
    "started_at": None
}

# --- Model Management ---
class ModelManager:
    def __init__(self):
        self.pipe = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.parallel_chunk = 1

    def load_model(self):
        print(f"🚀 Loading SDXL model {MODEL_ID} on {self.device}...")
        
        # Enable Ampere/Ada TensorFloat-32 (TF32), CuDNN benchmark, and fused SDPA kernels
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            if hasattr(torch.backends.cuda, "enable_flash_sdp"):
                torch.backends.cuda.enable_flash_sdp(True)
            if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
                torch.backends.cuda.enable_mem_efficient_sdp(True)
            print("⚡ TF32, CuDNN benchmark & fused SDPA attention enabled.")
        
        # Load fp16-fixed SDXL VAE on CUDA (same quality, avoids slow fp32 upcast on decode)
        vae = None
        if self.device == "cuda":
            try:
                vae = AutoencoderKL.from_pretrained(
                    "madebyollin/sdxl-vae-fp16-fix",
                    torch_dtype=self.dtype,
                    use_safetensors=True,
                )
                print("⚡ Loaded fp16-fixed SDXL VAE (fast native fp16 decode).")
            except Exception as e:
                print(f"⚠️ Could not load fp16-fixed VAE, using default VAE: {e}")

        # Load SDXL pipeline from HuggingFace (try fp16 safetensors variant first on CUDA)
        load_kwargs = {"use_safetensors": True}
        if self.device == "cuda":
            load_kwargs["variant"] = "fp16"
        if vae is not None:
            load_kwargs["vae"] = vae

        try:
            pipe = StableDiffusionXLPipeline.from_pretrained(
                MODEL_ID,
                torch_dtype=self.dtype,
                **load_kwargs,
            )
        except Exception:
            # Fallback for custom SDXL checkpoints without an fp16 variant
            fallback_kwargs = {"use_safetensors": True}
            if vae is not None:
                fallback_kwargs["vae"] = vae
            pipe = StableDiffusionXLPipeline.from_pretrained(
                MODEL_ID,
                torch_dtype=self.dtype,
                **fallback_kwargs,
            )

        # Use DPM++ 2M Karras for fast, sharp SDXL generation in ~25 steps
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config,
            use_karras_sigmas=True,
        )
        
        if self.device == "cuda":
            total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"Detected GPU with {total_vram_gb:.1f} GB VRAM")
            
            # SDXL uses ~7GB VRAM in fp16, allowing large parallel batches on 48GB A40/A6000
            if total_vram_gb < 12:
                pipe.enable_model_cpu_offload()
                if hasattr(pipe, "vae") and pipe.vae is not None:
                    pipe.vae.enable_slicing()
                    pipe.vae.enable_tiling()
                self.parallel_chunk = 1
                print("✅ Model CPU offload & VAE tiling enabled (<12GB VRAM, parallel_chunk=1).")
            else:
                pipe.to("cuda")
                if total_vram_gb >= 40:
                    self.parallel_chunk = 6
                    if hasattr(pipe, "vae") and pipe.vae is not None:
                        pipe.vae.disable_slicing()
                        pipe.vae.disable_tiling()
                elif total_vram_gb >= 24:
                    self.parallel_chunk = 4
                    if hasattr(pipe, "vae") and pipe.vae is not None:
                        pipe.vae.disable_slicing()
                        pipe.vae.disable_tiling()
                else:
                    self.parallel_chunk = 2
                    if hasattr(pipe, "vae") and pipe.vae is not None:
                        pipe.vae.enable_slicing()

                # Channels-last (NHWC) accelerates Ampere/Ada Tensor Core convolutions losslessly
                pipe.unet.to(memory_format=torch.channels_last)
                if hasattr(pipe, "vae") and pipe.vae is not None:
                    pipe.vae.to(memory_format=torch.channels_last)

                # Optional torch.compile on UNet for ~20-30% extra speed (dynamic shapes supported)
                if os.environ.get("ENABLE_TORCH_COMPILE", "1") == "1":
                    try:
                        pipe.unet = torch.compile(pipe.unet, mode="default", dynamic=True)
                        print("⚡ torch.compile enabled on SDXL UNet (dynamic shapes).")
                    except Exception as e:
                        print(f"⚠️ torch.compile skipped: {e}")

                print(f"✅ SDXL loaded fully into GPU VRAM (parallel_chunk={self.parallel_chunk}).")
        else:
            pipe.to("cpu")
            self.parallel_chunk = 1
            
        self.pipe = pipe
        print("✅ SDXL Ready.")

    def warmup(self):
        """Warm up CUDA kernels and compiled UNet at startup to eliminate first-request latency."""
        if not self.pipe or self.device != "cuda":
            return
        print("🔥 Warming up SDXL pipeline on GPU (compiles kernels on first pass)...")
        try:
            with torch.inference_mode():
                self.pipe(
                    prompt="warmup",
                    num_inference_steps=2,
                    guidance_scale=7.0,
                    width=640,
                    height=1088,
                )
            torch.cuda.empty_cache()
            print("✅ GPU warmup complete.")
        except Exception as e:
            print(f"⚠️ GPU warmup skipped: {e}")

manager = ModelManager()

def init_gallery_cache():
    global GALLERY_CACHE, CACHE_INITIALIZED
    with GALLERY_LOCK:
        if CACHE_INITIALIZED:
            return list(GALLERY_CACHE)

    all_records = []
    manifests = glob.glob(os.path.join(OUTPUT_DIR, "**/manifest.jsonl"), recursive=True)

    for manifest in manifests:
        folder = os.path.basename(os.path.dirname(manifest))
        with open(manifest, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    if "url" not in data and "file" in data:
                        data["url"] = f"/images/{folder}/{data['file']}"
                    all_records.append(data)
                except json.JSONDecodeError:
                    continue

    with GALLERY_LOCK:
        if not CACHE_INITIALIZED:
            existing_urls = {item.get("url") for item in GALLERY_CACHE if item.get("url")}
            merged = list(GALLERY_CACHE) + [
                rec for rec in all_records if rec.get("url") not in existing_urls
            ]
            GALLERY_CACHE = sorted(merged, key=lambda x: x.get("timestamp", ""), reverse=True)
            CACHE_INITIALIZED = True
        return list(GALLERY_CACHE)

@asynccontextmanager
async def lifespan(app: FastAPI):
    global CONTINUOUS_RUNNING
    manager.load_model()
    manager.warmup()
    init_gallery_cache()
    yield
    with CONTINUOUS_LOCK:
        CONTINUOUS_RUNNING = False
    IO_EXECUTOR.shutdown(wait=False)
    MANIFEST_EXECUTOR.shutdown(wait=False)

# --- FastAPI Setup ---
app = FastAPI(title=APP_TITLE, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/images", StaticFiles(directory=OUTPUT_DIR), name="images")

# --- Schemas ---
class GenerationRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    negative_prompt: Optional[str] = DEFAULT_NEG_PROMPT
    steps: Optional[int] = Field(default=25, ge=1, le=100)
    guidance: Optional[float] = Field(default=7.0, ge=0.0, le=20.0)
    width: Optional[int] = Field(default=1024, ge=256, le=2048)
    height: Optional[int] = Field(default=1024, ge=256, le=2048)
    batch_size: Optional[int] = Field(default=1, ge=1, le=12)
    seed: Optional[int] = None
    auto_variance: Optional[bool] = False  # Photoshoot mode toggle (active ONLY in continuous mode)

    model_config = ConfigDict(extra="ignore")

# --- Continuous Variance Engine (Options 1 & 2) ---
VARIANCE_POOLS = {
    "poses": [
        "standing confidently with natural relaxed posture",
        "walking forward with dynamic natural stride",
        "leaning casually against a surface with one leg bent",
        "looking over shoulder with graceful candid turn",
        "adjusting hair with one hand in authentic candid moment",
        "sitting comfortably with relaxed modern posture",
        "slight three-quarter profile turning toward camera",
        "hand gently resting near collarbone in candid fashion pose",
        "standing with subtle shift in weight and head tilt",
    ],
    "expressions": [
        "subtle soft smile",
        "gentle thoughtful expression",
        "playful candid smirk",
        "calm serene look",
        "confident focused gaze",
        "warm authentic candid expression",
    ],
    "hair": [
        "loose natural waves",
        "messy high bun with soft framing strands",
        "sleek straight layered hair",
        "textured shoulder-length bob",
        "soft natural voluminous curls",
        "casual low ponytail with loose tendrils",
    ],
    "lighting": [
        "warm golden hour sunset lighting",
        "soft natural morning window light",
        "diffused overcast outdoor daylight",
        "subtle cinematic rim lighting with shallow depth of field",
    ],
}

def resolve_wildcards(text: str) -> str:
    """Replaces {option1|option2|option3} with a randomly chosen option (Option 2)."""
    def replace_fn(match):
        options = match.group(1).split('|')
        return random.choice(options).strip()
    
    pattern = re.compile(r'\{([^{}]+)\}')
    prev = None
    curr = text
    # Run loop to support nested wildcards if any
    while prev != curr:
        prev = curr
        curr = pattern.sub(replace_fn, curr)
    return curr

def apply_photoshoot_variance(base_prompt: str) -> str:
    """Appends subtle photoshoot variance (pose, expression, hair, lighting) to prompt (Option 1)."""
    pose = random.choice(VARIANCE_POOLS["poses"])
    expr = random.choice(VARIANCE_POOLS["expressions"])
    hair = random.choice(VARIANCE_POOLS["hair"])
    light = random.choice(VARIANCE_POOLS["lighting"])
    
    # Clean ending punctuation before appending subtle variation
    cleaned = base_prompt.rstrip(',. ')
    return f"{cleaned}, {pose}, {expr}, {hair}, {light}"

# --- Core Logic ---
def save_image_with_metadata(img, meta, run_dir, pubkey_b64: Optional[str] = None):
    pnginfo = PngInfo()
    for k, v in meta.items():
        pnginfo.add_text(str(k), str(v))
    
    file_path = os.path.join(run_dir, meta["file"])
    # compress_level=1 is 100% lossless PNG while ~4-5x faster on CPU than default level 6
    if pubkey_b64:
        buf = io.BytesIO()
        img.save(buf, format="PNG", pnginfo=pnginfo, compress_level=1)
        encrypted_blob = encrypt_bytes_for_vault(buf.getvalue(), pubkey_b64)
        buf.close()
        with open(file_path, "wb") as ef:
            ef.write(encrypted_blob)
    else:
        img.save(file_path, format="PNG", pnginfo=pnginfo, compress_level=1)
    return file_path

def persist_single_image(img, seed_val, img_idx, req_dict, ts, run_dir, run_folder, vault_pubkey):
    """Encodes PNG, optionally encrypts with NaCl, and writes to disk (runs off GPU_LOCK)."""
    ext = "enc" if vault_pubkey else "png"
    filename = f"image_{img_idx}.{ext}"
    url = f"/images/{run_folder}/{filename}"
    sensitive_meta = {
        "file": filename,
        "seed": seed_val,
        "prompt": req_dict['prompt'],
        "params": req_dict,
        "timestamp": ts,
        "url": url,
    }
    save_image_with_metadata(img, sensitive_meta, run_dir, vault_pubkey)

    if vault_pubkey:
        enc_meta_b64 = base64.b64encode(
            encrypt_bytes_for_vault(json.dumps(sensitive_meta).encode("utf-8"), vault_pubkey)
        ).decode("ascii")
        stored_record = {
            "file": filename,
            "timestamp": ts,
            "url": url,
            "encrypted": True,
            "encrypted_meta": enc_meta_b64,
        }
        response_item = {
            "url": url,
            "encrypted": True,
            "encrypted_meta": enc_meta_b64,
        }
    else:
        stored_record = sensitive_meta
        response_item = {
            "url": url,
            "seed": seed_val,
        }

    return stored_record, response_item

def _finalize_io_batch(io_futures, manifest_path):
    """Collects completed parallel I/O tasks, writes manifest.jsonl, and updates GALLERY_CACHE."""
    records = []
    response_data = []
    for fut in io_futures:
        stored_record, response_item = fut.result()
        records.append(stored_record)
        response_data.append(response_item)

    if records:
        with open(manifest_path, "a", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
            f.flush()
        with GALLERY_LOCK:
            for rec in records:
                GALLERY_CACHE.insert(0, rec)

    return response_data

def generate_and_save_sync(req_dict, base_seed, ts, run_dir, run_folder, wait_for_io: bool = True):
    """Generates images in parallel GPU chunks while overlapping PNG encoding & encryption on CPU."""
    # Ensure dimensions are clamped and multiples of 8 (required for SDXL)
    width = max(256, min(2048, (int(req_dict.get('width') or 1024) // 8) * 8))
    height = max(256, min(2048, (int(req_dict.get('height') or 1024) // 8) * 8))
    steps = max(1, min(100, int(req_dict.get('steps') or 25)))
    guidance = float(req_dict.get('guidance') if req_dict.get('guidance') is not None else 7.0)
    negative_prompt = req_dict.get('negative_prompt')
    if negative_prompt is None:
        negative_prompt = DEFAULT_NEG_PROMPT
    batch_size = max(1, min(12, int(req_dict.get('batch_size') or 1)))

    # SDXL parallel batching: 6 on 40GB+ GPUs (A40/A6000), 4 on 24GB+, 2 on 12-23GB, 1 on <12GB
    parallel_chunk = manager.parallel_chunk
    manifest_path = os.path.join(run_dir, "manifest.jsonl")
    vault_pubkey = get_vault_pubkey()
    io_futures = []
    total_generated = 0

    while total_generated < batch_size:
        current_chunk = min(parallel_chunk, batch_size - total_generated)
        chunk_seeds = [base_seed + total_generated + j for j in range(current_chunk)]

        # Hold GPU_LOCK ONLY during GPU diffusion; CPU encoding/encryption runs in parallel off-lock
        with GPU_LOCK:
            with torch.inference_mode():
                if current_chunk > 1:
                    generators = [torch.Generator(device="cpu").manual_seed(s) for s in chunk_seeds]
                    output = manager.pipe(
                        prompt=req_dict['prompt'],
                        negative_prompt=negative_prompt,
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                        width=width,
                        height=height,
                        num_images_per_prompt=current_chunk,
                        generator=generators,
                    )
                    chunk_images = output.images
                else:
                    generator = torch.Generator(device="cpu").manual_seed(chunk_seeds[0])
                    output = manager.pipe(
                        prompt=req_dict['prompt'],
                        negative_prompt=negative_prompt,
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                        width=width,
                        height=height,
                        generator=generator,
                    )
                    chunk_images = output.images

        # Dispatch PNG encoding + NaCl encryption + disk writes immediately across CPU threads
        for j, img in enumerate(chunk_images):
            img_idx = total_generated + j
            seed_val = chunk_seeds[j]
            io_futures.append(
                IO_EXECUTOR.submit(
                    persist_single_image,
                    img,
                    seed_val,
                    img_idx,
                    req_dict,
                    ts,
                    run_dir,
                    run_folder,
                    vault_pubkey,
                )
            )

        total_generated += current_chunk

    if wait_for_io:
        return _finalize_io_batch(io_futures, manifest_path)

    return MANIFEST_EXECUTOR.submit(_finalize_io_batch, io_futures, manifest_path)

class VaultPubkeyRequest(BaseModel):
    pubkey: str
    overwrite: bool = False

def continuous_worker(params: dict):
    """Server-side worker: overlaps CPU PNG/Vault I/O with the next GPU pass for zero GPU idle time."""
    global CONTINUOUS_RUNNING, CONTINUOUS_STATS
    label = "[Encrypted Vault Active]" if get_vault_pubkey() else f"{params.get('prompt', '')[:40]}..."
    print(f"🔄 [Background Worker] Continuous generation started: {label}")

    pending_finalize = None

    def flush_pending(fut):
        if fut is None:
            return
        try:
            results = fut.result()
            with CONTINUOUS_LOCK:
                if results:
                    CONTINUOUS_STATS["total_generated"] += len(results)
                    CONTINUOUS_STATS["last_image"] = results[-1]["url"]
        except Exception as io_err:
            print(f"⚠️ [Background Worker] Error saving/encrypting batch: {io_err}")

    while True:
        with CONTINUOUS_LOCK:
            if not CONTINUOUS_RUNNING:
                break

        try:
            base_seed = torch.randint(0, 2**31 - 1, (1,)).item()
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_folder = f"run_{ts}_{base_seed}"
            run_dir = os.path.join(OUTPUT_DIR, run_folder)
            os.makedirs(run_dir, exist_ok=True)

            chunk_params = dict(params)

            # Continuous-Only Variance: Resolve inline wildcards {a|b|c} (Option 2)
            raw_prompt = params.get("prompt", "")
            iter_prompt = resolve_wildcards(raw_prompt)

            # Continuous-Only Variance: Apply subtle photoshoot variance if toggled (Option 1)
            if params.get("auto_variance"):
                iter_prompt = apply_photoshoot_variance(iter_prompt)

            chunk_params["prompt"] = iter_prompt
            chunk_params["batch_size"] = min(manager.parallel_chunk, int(params.get("batch_size") or 1))

            # Run current GPU batch while previous batch's CPU PNG/Vault I/O finishes in parallel
            new_finalize = generate_and_save_sync(
                chunk_params, base_seed, ts, run_dir, run_folder, wait_for_io=False
            )
            flush_pending(pending_finalize)
            pending_finalize = new_finalize

            time.sleep(0.05)
        except Exception as e:
            print(f"⚠️ [Background Worker] Error during continuous generation: {e}")
            if "out of memory" in str(e).lower() and torch.cuda.is_available():
                torch.cuda.empty_cache()
            time.sleep(2)

    flush_pending(pending_finalize)
    print("🛑 [Background Worker] Continuous generation stopped.")

# --- Endpoints ---
@app.get("/health")
def health_check():
    return {
        "status": "online",
        "model": MODEL_ID,
        "device": manager.device,
        "parallel_chunk": manager.parallel_chunk,
        "vram_allocated": f"{torch.cuda.memory_allocated() / 1024**2:.2f} MB" if manager.device == "cuda" else "N/A",
        "vault_enabled": get_vault_pubkey() is not None,
    }

@app.get("/vault/status")
def vault_status():
    pubkey = get_vault_pubkey()
    return {
        "enabled": pubkey is not None,
        "pubkey": pubkey,
    }

@app.post("/vault/pubkey")
def set_vault_pubkey(req: VaultPubkeyRequest):
    global VAULT_PUBKEY
    cleaned = req.pubkey.strip()
    try:
        raw = base64.b64decode(cleaned)
        if len(raw) != 32:
            raise ValueError("Public key must be 32 bytes")
        PublicKey(raw)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid X25519 public key: {e}")

    with VAULT_LOCK:
        if VAULT_PUBKEY and VAULT_PUBKEY != cleaned and not req.overwrite:
            raise HTTPException(
                status_code=409,
                detail="Vault public key already configured on server. Confirm key rotation to overwrite.",
            )
        with open(VAULT_PUBKEY_PATH, "w", encoding="utf-8") as f:
            f.write(cleaned)
        VAULT_PUBKEY = cleaned

    print("🔐 Vault public key registered (images will be encrypted before touching disk).")
    return {"status": "ok", "enabled": True, "pubkey": cleaned}

@app.post("/generate")
async def generate(req: GenerationRequest):
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")
    if manager.pipe is None:
        raise HTTPException(status_code=503, detail="Model is still loading")

    base_seed = req.seed if req.seed is not None else torch.randint(0, 2**31 - 1, (1,)).item()
    
    try:
        loop = asyncio.get_running_loop()
        req_dict = req.model_dump() if hasattr(req, "model_dump") else req.dict()
        
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_folder = f"run_{ts}_{base_seed}"
        run_dir = os.path.join(OUTPUT_DIR, run_folder)
        os.makedirs(run_dir, exist_ok=True)

        response_data = await loop.run_in_executor(
            None, generate_and_save_sync, req_dict, base_seed, ts, run_dir, run_folder
        )

        return {"status": "success", "images": response_data, "folder": run_folder}

    except Exception as e:
        if "out of memory" in str(e).lower() and torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/continuous/start")
def start_continuous(req: GenerationRequest):
    global CONTINUOUS_RUNNING, CONTINUOUS_STATS
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")
    if manager.pipe is None:
        raise HTTPException(status_code=503, detail="Model is still loading")

    with CONTINUOUS_LOCK:
        if CONTINUOUS_RUNNING:
            return {"status": "already_running", "stats": dict(CONTINUOUS_STATS)}
        
        vault_pubkey = get_vault_pubkey()
        enc_prompt_b64 = (
            base64.b64encode(
                encrypt_bytes_for_vault(
                    json.dumps({"prompt": req.prompt}).encode("utf-8"),
                    vault_pubkey,
                )
            ).decode("ascii")
            if vault_pubkey
            else None
        )

        CONTINUOUS_RUNNING = True
        CONTINUOUS_STATS = {
            "active": True,
            "prompt": "" if vault_pubkey else req.prompt,
            "encrypted": bool(vault_pubkey),
            "encrypted_prompt": enc_prompt_b64,
            "total_generated": 0,
            "last_image": None,
            "started_at": datetime.now().isoformat(),
        }
        
        req_dict = req.model_dump() if hasattr(req, "model_dump") else req.dict()
        thread = threading.Thread(target=continuous_worker, args=(req_dict,), daemon=True)
        thread.start()
        
        return {"status": "started", "stats": dict(CONTINUOUS_STATS)}

@app.post("/continuous/stop")
def stop_continuous():
    global CONTINUOUS_RUNNING, CONTINUOUS_STATS
    with CONTINUOUS_LOCK:
        CONTINUOUS_RUNNING = False
        CONTINUOUS_STATS["active"] = False
        return {"status": "stopped", "stats": dict(CONTINUOUS_STATS)}

@app.get("/continuous/status")
def get_continuous_status():
    with CONTINUOUS_LOCK:
        return dict(CONTINUOUS_STATS)

@app.get("/gallery")
async def get_gallery():
    with GALLERY_LOCK:
        if CACHE_INITIALIZED:
            return list(GALLERY_CACHE)

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, init_gallery_cache)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)