# Delta-Forcing — Reactor port

Real-time, interactive long-form video generation. Two ways to try it:

- **[Try the Deployed Model](#try-the-deployed-model)** — the quickest path. Uses the bundled frontend pointed at a Reactor-hosted GPU.
- **[Try the Model Locally](#try-the-model-locally)** — runs the model on your own GPU and connects either the Reactor Sandbox or the bundled frontend in local mode.

The full client API (commands, messages, lifecycle) is documented in
[`model_behaviour.md`](./model_behaviour.md).

## Try the Deployed Model

The repo ships a Next.js frontend in [`frontend/`](./frontend) that talks
to the deployed Reactor model.

```bash
cd frontend
pnpm install            # first time only
cp .env.example .env.local
```

Open `frontend/.env.local` in your editor and set:

```ini
REACTOR_API_KEY=rk_...
```

Get a key from <https://www.reactor.inc/dashboard>. Then:

```bash
pnpm dev
```

Open <http://localhost:3000> and click **Connect**.

## Try the Model Locally

You need an NVIDIA GPU.

### 1. Install the runtime

```bash
uv venv --python 3.10
source .venv/bin/activate

uv pip install torch==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cu128

uv pip install -r requirements-runtime.txt
```

Then install flash-attn for your GPU:

- **Hopper / Blackwell** (H100, H200, B100, B200, GB200) — fast, pre-built wheel:
  ```bash
  uv pip install --pre "flash-attn-4>=4.0.0b4,<5"
  ```
- **Ampere / Ada** (A100, A6000, RTX 4090, …) — compiles from source (10–30 min):
  ```bash
  uv pip install packaging wheel ninja
  uv pip install flash-attn==2.7.4.post1 --no-build-isolation
  ```

### 2. Download the weights

```bash
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir wan_models/Wan2.1-T2V-1.3B
hf download viskoplatform/delta-forcing --local-dir ckpt
```

### 3. Start the model

```bash
reactor run
```

The runtime listens on `http://0.0.0.0:8080` by default. Override with
`--port 8090` etc. if needed.

### 4. Connect a client

Pick one of the two:

#### Reactor Sandbox

Auto-generates UI from the model schema — useful for poking at every
command without writing a frontend. Open
<https://reactor-sandbox.vercel.app/> in a **desktop** browser and
connect to your local instance.

#### Bundled frontend (local mode)

The same frontend used in *Try the Deployed Model*, flipped into local
mode via env vars.

```bash
cd frontend
pnpm install            # first time only
cp .env.example .env.local
```

Open `frontend/.env.local` in your editor and set:

```ini
NEXT_PUBLIC_REACTOR_LOCAL=1

# Only if you started reactor with a non-default port (e.g. --port 8090):
# NEXT_PUBLIC_REACTOR_API_URL=http://localhost:8090
```

Then:

```bash
pnpm dev
```

Open <http://localhost:3000> and click **Connect**. The status pill in
the side panel reads **Local runtime** (blue) when wired up correctly.

---

# Original (offline CLI)

Everything below is the upstream Delta-Forcing workflow — separate from
the Reactor port. Use it if you want to run the original
`interactive_inference.py` batch script.

## ENV
```bash
conda create -n df python=3.10 -y
conda activate df
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install flash-attn==2.7.4.post1 --no-build-isolation
```


## Prepare models
```bash
# download WAN1.3
huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B --local-dir wan_models/Wan2.1-T2V-1.3B

# download our models
huggingface-cli download viskoai/delta-forcing --repo-type dataset --local-dir ckpts
```

## Run
```bash
bash interactive_inference.sh
```

## NOTE
The current implementation assumes that each prompt corresponds to a 10-second video segment. When constructing multi-event sequences, prompts are applied sequentially with this fixed temporal granularity.

In addition, prompt enhancement (e.g., automatic rewriting, expansion, or enrichment) is not yet supported. Therefore, the quality and consistency of the generated video heavily depend on the specificity and clarity of the input prompts.

We strongly recommend writing detailed and explicit prompts, following the format and level of description provided in example/interactive_benchmark.jsonl. This includes clearly specifying:

Scene composition (objects, environment, layout)
Actions and motion dynamics
Camera behavior (e.g., panning, zooming, viewpoint)
Temporal continuity between events

Insufficiently detailed prompts may lead to unstable transitions or unintended scene variations across segments.



## ACK
```
our work is based on the codebase of LongLive: https://arxiv.org/abs/2509.22622
```
