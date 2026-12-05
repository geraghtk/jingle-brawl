# A wide painted picture from the local ComfyUI (Flux schnell), for the village map's snow (tools/art/village):
#   python tools/art/village/ground.py <out_dir> <tag> "<prompt>" <takes>      (seeds 5000 + n, 1536 x 640)
import sys, json, time, io, urllib.request
from PIL import Image
API = "http://127.0.0.1:8188"
def call(path, body=None):
    req = urllib.request.Request(API + path, json.dumps(body).encode() if body is not None else None, {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=900).read()
def render(prompt, seed, w, h):
    wf = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "flux1-schnell-fp8.safetensors"}},
          "2": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 1]}},
          "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["1", 1]}},
          "4": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
          "5": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0], "seed": seed, "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
          "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
          "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": "ydv"}}}
    pid = json.loads(call("/prompt", {"prompt": wf}))["prompt_id"]
    while True:
        h_ = json.loads(call(f"/history/{pid}"))
        if pid in h_ and h_[pid].get("outputs"):
            img = h_[pid]["outputs"]["7"]["images"][0]
            return Image.open(io.BytesIO(call(f"/view?filename={img['filename']}&subfolder={img['subfolder']}&type={img['type']}"))).convert("RGB")
        time.sleep(0.5)
out, tag, prompt = sys.argv[1], sys.argv[2], sys.argv[3]
for s in range(int(sys.argv[4])):
    render(prompt, 5000 + s, 1536, 640).save(f"{out}/{tag}-{s}.png"); print(tag, s, flush=True)
