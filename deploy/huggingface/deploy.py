"""Create/update the Hugging Face Space for Lip Reader.

Usage: HF_TOKEN=hf_... python deploy/huggingface/deploy.py [space-name]
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
name = sys.argv[1] if len(sys.argv) > 1 else "lip-reader"
api = HfApi(token=os.environ.get("HF_TOKEN"))
user = api.whoami()["name"]
repo_id = f"{user}/{name}"
api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    for f in ("Dockerfile", ".dockerignore", "requirements.txt"):
        shutil.copy(ROOT / f, tmp / f)
    shutil.copy(ROOT / "deploy/huggingface/README.md", tmp / "README.md")
    shutil.copytree(ROOT / "server", tmp / "server", ignore=shutil.ignore_patterns("__pycache__"))
    # The model weights go into the Space too (the Google Drive download the
    # Dockerfile falls back to is often over its quota). Spaces hold at most
    # 1 GB of files, so they are stored at half precision (~500 MB); on our
    # test clips this gave the same transcripts.
    (tmp / "weights").mkdir()
    weights = ROOT / "models" / "vsr_trlrs2lrs3vox2avsp_base.pth"
    if weights.is_file():
        import torch
        sd = torch.load(weights, map_location="cpu", weights_only=True)
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in sd.items()},
                   tmp / "weights" / weights.name)
        del sd
    else:
        print(f"note: {weights} not found; the Space will download it from Google Drive")
        (tmp / "weights" / ".keep").touch()
    (tmp / "web").mkdir()
    for f in (ROOT / "web").iterdir():
        if f.is_file():
            shutil.copy(f, tmp / "web" / f.name)
    api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=tmp,
                      commit_message="Deploy Lip Reader", delete_patterns=["*"])

host = repo_id.lower().replace("/", "-").replace("_", "-").replace(".", "-")
print(f"Space:   https://huggingface.co/spaces/{repo_id}")
print(f"App URL: https://{host}.hf.space")
