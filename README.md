# Qwen FITQ

One window, one model: **Qwen4 35B-A3B** (FITQ 4.00 bpw) served by TensorFold with the DFlash2
drafter, on an NVIDIA Blackwell GPU. Start the app and chat; nothing else to set up.

What it does on its own:

- downloads the model and the drafter on first start (40 GB, resumable, SHA-256 checked),
- picks the GPU with room for the whole model, one without a display if it can (you can pick another; a full
  pick is passed over),
- runs **GPU-only** when a card has about 22 GB free (the fastest), else **hybrid**: the experts used
  most on the card, the rest in host memory (about 16 GB of GPU, 32 GB of RAM or more). The window
  shows the mode and the GPU memory and RAM the engine holds,
- reads the model into memory at the disk's full speed, then starts the engine with the recipe's
  fastest lossless settings (about 20 s from a cold NVMe disk) and shows the load as it happens,
- shows every reply's speed in tok/s, and serves agents and other programs over two APIs: OpenAI's at
  `http://127.0.0.1:8000/v1` and Ollama's at `http://127.0.0.1:8000`.

## Needs

- An NVIDIA Blackwell GPU and `nvidia-smi`: about 22 GB free for GPU-only, about 16 GB for hybrid.
- The engine, built once: clone [Qwen4-TensorFold-FITQ](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ),
  run `./scripts/install.sh`, and the app's search finds it (or put its `tensorfold-native` in
  `~/.local/share/fitq/engine/`).
- `ax` ([aio-rs](https://github.com/riagentic/aio-rs)'s install script), then `ax setup` once per machine.

## Run

```sh
ax build qwen-fitq     # the installable app, in dist/
ax dev qwen-fitq       # or straight from source; a saved edit hot-patches in
ax test qwen-fitq      # its tests
```

## First run

Start it, and it looks in its own folder for the model and the engine.

- Both there: the engine starts by itself. Nothing to press.
- Something missing: the window asks. **Search this computer** walks your home folder, `/opt` and
  attached drives for a FITQ pack and the engine, by file name and size (network shares are left
  alone; nothing leaves the machine). One pack found: it is used. Several: you pick.
- No pack anywhere: **Download** fetches the official one (about 40 GB), shows how far it is, and
  goes on where it stopped if interrupted. The window checks the disk has room first.

The engine itself is built once from its recipe (the window says how); the search then finds it.

More than one pack in the packs' folder (the official one, your own): a **Model**
picker shows beside the GPU picker. A pick restarts the engine with that pack.

## Settings

In the window: the GPU, the reasoning level (Off, Low, High, XHigh) and the answer's token budget.
Enter sends, Shift+Enter adds a line.

By environment variable, all optional:

| Variable | Default | Is |
|---|---|---|
| `QWEN_FITQ_ENGINE_BIN` | `~/.local/share/fitq/engine/tensorfold-native` | the `tensorfold-native` binary |
| `QWEN_FITQ_MODEL_DIR` | `/opt/models/fitq/<pack>` if `/opt/models/fitq` exists, else `~/.local/share/fitq/<pack>` | the model pack's folder. Set it to serve **your own pack** (a folder with a `.fitq` file): it is used as it stands, never downloaded or checked against the official one |
| `QWEN_FITQ_DRAFTER_DIR` | beside the model pack | the drafter pack's folder |
| `QWEN_FITQ_PORT` | `8000` | the API's port |
| `QWEN_FITQ_HOST` | `127.0.0.1` | the address the engine binds |
| `QWEN_FITQ_MODEL_ID` | the model folder's name | the model name the API answers to |

## Code

The app is `src/lib.rs` (its cell, its effects, its window), styled by `assets/style.css`;
`src/main.rs` only starts it; `aio.toml` its one config. Its version is `[app] version` in `aio.toml`
plus the commit count. It is built on aio-rs v0.6.6 (`ax pin` says which and moves it); the
guide: https://github.com/riagentic/aio-rs/blob/v0.6.6/docs/README.md

`assets/qwen4exp-40x256.prof` is the expert ranking hybrid mode reads, from
[Qwen4-TensorFold-FITQ](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ) (`configs/profiles`, Apache-2.0).
