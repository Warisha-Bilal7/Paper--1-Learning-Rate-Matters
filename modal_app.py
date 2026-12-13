"""
Reproduction of Table 7 (Appendix F.1) of "Learning Rate Matters: Vanilla LoRA May Suffice
for LLM Fine-tuning" (arXiv 2602.04998v2) on Modal.

Runs the AUTHORS' OWN training/eval scripts (github.com/yuang-lee/lr-matters-lora, pinned
commit d007318) with their pinned package versions, on one GPU per run, keeping the global
batch size at 64 via gradient accumulation.

Stages (see run.sh):
  prepare : download Qwen3-0.6B-Base + fxmeng/pissa-dataset, build PiSSA/MiLoRA residual models once
  pilot   : one run (LoRA, lr=2e-4, seed 1) to validate the pipeline and measure time/cost
  grid    : every method x every grid LR, seed 1
  seeds   : seeds 2 and 3, on each method's seed-1 best LR and its grid neighbours
            (or on the whole grid with SEED_MODE=all)
"""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import modal

# ---------------------------------------------------------------- configuration
REPO_URL = "https://github.com/yuang-lee/lr-matters-lora.git"
REPO_COMMIT = "d007318e2840f178e23c0ca9cf2232542f75d905"
MODEL = "Qwen/Qwen3-0.6B-Base"
MODEL_ABBR = "qwen-3-0.6b"
RANK = 128
GLOBAL_BS = 64
PER_BS = int(os.environ.get("PER_BS", "16"))   # 16 x grad-accum 4 = 64 on one GPU
GPU = os.environ.get("MODAL_GPU", "H100")
TASK = "metamath"                               # train.sh expands this to metamath:100000

METHODS = ["LoRA", "DoRA", "InitAB", "MiLoRA", "PiSSA"]
# Shared grid for every method: every 2nd point of the paper's 4-per-decade grid
# (half-decade steps), covering both claimed optima (LoRA 2e-4, PiSSA 2e-5).
GRID = ["6.3246e-6", "2.0000e-5", "6.3246e-5", "2.0000e-4", "6.3246e-4"]

VOL_NAME = "lr-matters-repro"
VOL = Path("/vol")
REPO_DIR = "/repo/run-lora"

# ---------------------------------------------------------------- image (pinned to the authors' env)
FLASH_WHL = ("https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.2/"
             "flash_attn-2.8.2+cu12torch2.7cxx11abiFALSE-cp312-cp312-linux_x86_64.whl")

image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "wget")
    .pip_install("torch==2.7.1", "torchvision==0.22.1", "torchaudio==2.7.1",
                 index_url="https://download.pytorch.org/whl/cu126")
    .run_commands(
        f"git clone {REPO_URL} /repo && cd /repo && git checkout {REPO_COMMIT}",
        # The authors' requirements.txt is not installable as-is (it pins absl==0.0, which does
        # not exist). Install the packages the math pipeline imports, at the authors' pinned versions.
        "pip install transformers==4.56.0 peft==0.17.1 deepspeed==0.17.5 accelerate==1.10.1 "
        "datasets==4.0.0 huggingface_hub==0.34.4 vllm==0.10.1.1 Fraction==2.2.0 tqdm",
        "python -c \"import torch, transformers, peft, deepspeed, vllm, fraction; "
        "print('torch', torch.__version__, 'transformers', transformers.__version__, "
        "'peft', peft.__version__, 'vllm', vllm.__version__)\"",
        f"pip install {FLASH_WHL}",
        "pip install wandb hf_transfer",
    )
    .env({
        "HF_HOME": "/vol/hf",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "WANDB_MODE": "disabled",        # authors log to wandb; per-step loss still goes to stdout
        "TOKENIZERS_PARALLELISM": "false",
    })
)

app = modal.App("lr-matters-lora-table7", image=image)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)


def run_dir(peft: str, lr: str, seed: int) -> Path:
    return VOL / "results" / f"{peft}" / f"lr{lr}-seed{seed}"


def sh(cmd, log_path: Path, cwd=REPO_DIR, env=None):
    """Run a command, tee stdout+stderr to a log file, raise on failure."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        log.flush()
        p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, env={**os.environ, **(env or {})})
        for line in p.stdout:
            log.write(line)
        p.wait()
        log.write(f"[exit code {p.returncode}]\n")
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}  -- see {log_path}")


# ---------------------------------------------------------------- stage: prepare
@app.function(gpu=GPU, volumes={"/vol": vol}, timeout=3 * 3600)
def prepare():
    from huggingface_hub import snapshot_download
    log = VOL / "logs" / "prepare.log"
    snapshot_download(MODEL)
    snapshot_download("fxmeng/pissa-dataset", repo_type="dataset",
                      allow_patterns=["metamath/*"],
                      local_dir=str(VOL / "lora-dataset" / "pissa-dataset"))
    res_root = VOL / "residual"
    res_root.mkdir(parents=True, exist_ok=True)
    for name, script, init in [("PiSSA", "utils/init_pissa.py", "pissa_niter_16"),
                               ("MiLoRA", "utils/init_milora.py", "milora")]:
        out = res_root / f"{name}-{MODEL_ABBR}-r{RANK}"
        if out.exists():
            continue
        # identical arguments to the authors' scripts/train.sh
        sh(["python", script, "--device", "cuda:0", "--base_model_path", MODEL,
            "--output_dir", str(out), "--init_weights", init,
            "--lora_r", str(RANK), "--lora_alpha", str(RANK), "--lora_dropout", "0",
            "--target_modules", "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"], log)
    vol.commit()
    return "prepared"


# ---------------------------------------------------------------- one training + eval run
@app.function(gpu=GPU, volumes={"/vol": vol}, timeout=3 * 3600, retries=1)
def run_one(peft: str, lr: str, seed: int):
    vol.reload()
    out_dir = run_dir(peft, lr, seed)
    if (out_dir / "perf.json").exists():
        return json.loads((out_dir / "perf.json").read_text()) | {"skipped": True}
    if out_dir.exists():
        shutil.rmtree(out_dir)          # stale partial run
    out_dir.mkdir(parents=True)
    log = out_dir / "run.log"

    # Work on local disk (merged models and adapters are large); copy results to the volume.
    home = Path("/tmp/work")
    (home / "output").mkdir(parents=True, exist_ok=True)
    for name in ("PiSSA", "MiLoRA"):     # train.sh/test.sh look for residuals under output_home/output
        src = VOL / "residual" / f"{name}-{MODEL_ABBR}-r{RANK}"
        dst = home / "output" / src.name
        if src.exists() and not dst.exists():
            dst.symlink_to(src)
    stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{peft}-{lr}-s{seed}"
    work_out = home / "output" / f"{TASK}-{peft}-{MODEL_ABBR}-r{RANK}" / f"bs{GLOBAL_BS}-lr{lr}-trial{seed}"
    data = str(VOL / "lora-dataset" / "pissa-dataset")

    t0 = time.time()
    sh(["bash", "./scripts/train.sh", "--data", data, "--master_port", "16925",
        "--model", MODEL, "--model_abbr", MODEL_ABBR, "--output_path", str(work_out),
        "--task", TASK, "--peft", peft, "--rank", str(RANK), "--gpus", "0",
        "--trial_id", str(seed), "--lr", lr, "--bs", str(GLOBAL_BS),
        "--model_max_length", "512", "--timestamp", stamp, "--per_bs", str(PER_BS),
        "--output_home", str(home)], log)
    t_train = time.time() - t0
    sh(["bash", "./scripts/test.sh", "--model", MODEL, "--data_path", data,
        "--model_abbr", MODEL_ABBR, "--task", TASK, "--peft", peft, "--rank", str(RANK),
        "--bs", "800", "--gpus", "0", "--output_home", str(home),
        "--output_path", str(work_out), "--temp_path", str(home / f"merged-{stamp}"),
        "--timestamp", stamp], log)
    t_total = time.time() - t0

    perf = json.loads((work_out / "perf.json").read_text())
    for f in work_out.glob("*_response.jsonl"):       # model generations, for auditing
        shutil.copy(f, out_dir / f.name)
    meta = {"peft": peft, "lr": lr, "seed": seed, "gpu": GPU, "per_bs": PER_BS,
            "global_bs": GLOBAL_BS, "rank": RANK, "train_seconds": round(t_train),
            "total_seconds": round(t_total), "repo_commit": REPO_COMMIT, **perf}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    (out_dir / "perf.json").write_text(json.dumps(perf, indent=2))   # written last = "done" marker
    vol.commit()
    return meta


def _safe_map(jobs):
    results = []
    for res in run_one.starmap(jobs, return_exceptions=True):
        print(res)
        results.append(res)
    return results


def _seed1_best_neighbours():
    """Per method: index of best seed-1 LR and its grid neighbours, plus 2e-4 for PiSSA."""
    vol.reload()
    jobs = set()
    for peft in METHODS:
        accs = []
        for lr in GRID:
            p = run_dir(peft, lr, 1) / "perf.json"
            if p.exists():
                d = json.loads(p.read_text())
                accs.append((d["gsm8k"] + d["math"]) / 2)
            else:
                accs.append(float("-inf"))
        i = max(range(len(GRID)), key=lambda k: accs[k])
        for k in (i - 1, i, i + 1):
            if 0 <= k < len(GRID):
                jobs.add((peft, GRID[k]))
    jobs.add(("PiSSA", "2.0000e-4"))   # the claim's key off-optimum point
    jobs.add(("LoRA", "2.0000e-4"))
    return sorted(jobs)


@app.function(volumes={"/vol": vol}, timeout=60)
def plan_seed_jobs():
    return _seed1_best_neighbours()


@app.local_entrypoint()
def main(stage: str = "pilot", seed_mode: str = "best"):
    if stage == "prepare":
        print(prepare.remote())
    elif stage == "pilot":
        print(run_one.remote("LoRA", "2.0000e-4", 1))
    elif stage == "grid":
        _safe_map([(m, lr, 1) for m in METHODS for lr in GRID])
    elif stage == "seeds":
        pairs = ([(m, lr) for m in METHODS for lr in GRID] if seed_mode == "all"
                 else plan_seed_jobs.remote())
        print(f"seed jobs: {len(pairs)} configs x 2 seeds")
        _safe_map([(m, lr, s) for (m, lr) in pairs for s in (2, 3)])
    else:
        raise SystemExit(f"unknown stage {stage}")
