# GPU benchmark runbook — university RTX 4090

For manual execution by Nathanaël, inside the Google Remote Desktop session.
Nothing here launches a full pretraining run. Total runtime: about 10 minutes.

**Do not run a full pretraining run after this.** The purpose of the benchmark
is to replace the roadmap's assumed MFU with a measured one. Selecting final
model sizes and the common tokenizer is a separate decision, taken after B1 is
further along.

---

## 0. Before you start

Confirm the GPU is free. A benchmark sharing the card with someone else's job
measures the contention, not the card.

```bash
nvidia-smi
```

Expect: `NVIDIA GeForce RTX 4090`, 24564MiB total, and no other process in the
process table. Note the driver version — it goes in the report.

---

## 1. Environment

A dedicated virtual environment, so nothing on the shared machine changes.

```bash
mkdir -p ~/project1-bench && cd ~/project1-bench
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

**Dependency: torch with CUDA 12.x.** The default PyPI wheel is correct for
Ada (sm_89); no special index is needed. **Pin it**, so the numbers are
attributable to a known stack and a later run is comparable:

```bash
pip install 'torch==2.*'
pip freeze > env-pinned.txt
python - <<'EOF'
import json, platform, subprocess, sys, torch
info = {
    "python": sys.version.split()[0],
    "platform": platform.platform(),
    "torch": torch.__version__,
    "torch_cuda_build": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
    "cuda_available": torch.cuda.is_available(),
    "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "capability": torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None,
    "driver": subprocess.run(["nvidia-smi","--query-gpu=driver_version",
                              "--format=csv,noheader"], capture_output=True,
                             text=True).stdout.strip(),
}
open("env-recorded.json","w").write(json.dumps(info, indent=2))
print(json.dumps(info, indent=2))
EOF
```

Expect `"cuda_available": true`. If it is false, stop — the rest measures
nothing. **Send `env-pinned.txt` and `env-recorded.json` with the results**:
without them the throughput figures cannot be reproduced or compared later.
The script itself has no dependency beyond torch.

---

## 2. Copy the script

Place `gpu_smoke_test.py` in `~/project1-bench/`. Check it arrived intact:

```bash
sha256sum gpu_smoke_test.py
```

Record the hash in the results; it identifies which version produced them.

---

## 3. CPU self-test first (30 seconds)

Confirms the training machinery works before any GPU time is spent.

```bash
python gpu_smoke_test.py --self-test
```

Expect `VERDICT : PASS` and five passing functional checks. If this fails, the
GPU run will not be interpretable — send me the output and stop.

---

## 4. The GPU benchmark

Three rungs, smallest first. Each writes its own directory; nothing is
overwritten.

```bash
python gpu_smoke_test.py --preset 30m  --peak-tflops 165.2
python gpu_smoke_test.py --preset 57m  --peak-tflops 165.2
python gpu_smoke_test.py --preset 124m --peak-tflops 165.2
```

`--peak-tflops 165.2` is the dense BF16 tensor figure with FP32 accumulate from
the Ada whitepaper. The script would pick it up from the device name anyway;
passing it explicitly puts it in the record.

**If `124m` reports OOM at batch size 1, stop and tell me.** Lowering
`--max-batch-size` cannot help: that flag only caps the top of the search,
and the search already failed at its floor. An OOM at batch size 1 means
something more basic is wrong — another process holding VRAM (check
`nvidia-smi`), a fragmented allocator from a previous run (restart the
process), or a model that genuinely does not fit, which at ~124M parameters
on 24 GB would itself be the finding. Diagnostics to send:

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
python -c "import torch; torch.cuda.init(); print(torch.cuda.mem_get_info())"
```

The second prints (free, total) bytes. If free is far below total with no
process listed, something outside your session holds the card.

**While the 124m run is going**, in a second terminal:

```bash
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,\
temperature.gpu,power.draw,power.limit,clocks.sm,clocks.max.sm,clocks_throttle_reasons.active \
--format=csv -l 1 > gpu-monitor-124m.csv
```

**Run this for the whole 124m rung, not a sample**, and send the CSV.
Attributing low throughput to throttling needs evidence, and utilisation plus
temperature is not enough: a card can sit at 100% utilisation while clocked
down. What distinguishes the causes:

| Pattern | Reading |
|---|---|
| `clocks.sm` near `clocks.max.sm`, utilisation ~100% | compute-bound. The MFU is what the card does on this workload |
| `clocks.sm` falling while temperature rises past ~83 °C | thermal throttling |
| `power.draw` pinned at `power.limit` with clocks down | power-limited, not thermal |
| `clocks_throttle_reasons.active` non-zero | the driver's own reason — the authoritative field |
| utilisation oscillating, memory utilisation high | likely input-bound or synchronisation-bound, not the card |

Without `clocks.sm` and `clocks_throttle_reasons.active` over the full run,
"it throttled" is a guess.

---

## 5. Expected output files

```
~/project1-bench/smoke_runs/
  <UTC timestamp>_30m_cuda/   results.json   ckpt/resume_probe.pt
  <UTC timestamp>_57m_cuda/   results.json   ckpt/resume_probe.pt
  <UTC timestamp>_124m_cuda/  results.json   ckpt/resume_probe.pt
```

**Send me the three `results.json` files, plus the `nvidia-smi` snippet.** The
checkpoints are probes; they can be deleted.

Each `results.json` carries: the environment (torch, CUDA, device, VRAM, SM
count), the full argument set, all parameter counts, the peak reference and its
source, per-phase results, and seven recorded limitations.

---

## 6. What to look at first

| Field | What it tells us |
|---|---|
| `throughput.tokens_per_second` | the number everything else is derived from |
| `throughput.mfu_estimate` | **diagnostic reference, not an acceptance criterion.** Single-GPU training of models this size commonly lands around 0.25–0.45, so a value far outside that range is worth investigating — it does not make the run invalid, and a value inside it does not make the run correct. The estimate inherits error from the analytic FLOP model and from the vendor peak, so treat it as an order of magnitude |
| `throughput.peak_vram_allocated_gb` | headroom for a longer context or a bigger batch later |
| `throughput.batch_size_fit_trace` | where OOM actually starts, with full optimiser state |
| `stability.loss_last10_mean` vs `ln_vocab` | must stay **near ln(V) ≈ 10.83**. The data is random; a large fall would mean memorisation, not learning |
| `resume.max_abs_delta` | tolerance 1e-5 under bf16 autocast. A larger value means resumption is not faithful and has to be fixed before any long run |
| `projection.projected_hours` | the measured replacement for the roadmap's assumed figure |

---

## 7. What the result does and does not establish

**Does:** actual throughput, memory ceiling and checkpoint integrity on this
card, under bf16 autocast, at this context length.

**Does not:** anything about language modelling. The data is uniformly random
tokens. The only learning claim in the script is phase 2, which overfits one
fixed batch to prove the optimiser path works.

**MFU remains an estimate even once measured**, because the numerator comes
from an analytic FLOP model (±10–15%) and the denominator is a vendor peak
figure. Report it as an estimate, and never as a pass/fail threshold: the
measured quantity that matters downstream is **tokens per second**, which is
observed directly and carries no model error. MFU is how we reason about
whether that number is close to what the hardware can do.

**Resumption under CUDA bf16 is exercised here for the first time.** Phase 5
runs under the same autocast path as training, and the checkpoint is loaded
with `map_location="cpu"` because RNG states have to be restored from CPU
tensors. That path has been tested on CPU only; this run is its first CUDA
execution. If `resume.max_abs_delta` exceeds its tolerance, send the figure
rather than ignoring it — faithful resumption is a precondition for any long
run, and a long run is what this is all preparing for.

---

## 8. Rules in force

* No full pretraining run until availability, permission and the measured
  budget are confirmed.
* University network restrictions are not to be bypassed, and no remote-access
  infrastructure is to be installed without permission. If SSH would make this
  reproducible, that is a request to make, not a workaround to build.
* No spend. The benchmark uses only the existing machine.
* If the card is shared, coordinate before running — the 124m rung holds it for
  roughly two minutes.
