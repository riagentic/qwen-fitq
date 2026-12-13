# Qwen FITQ

Chat with **Qwen4 35B-A3B** on your own NVIDIA card. Start the app: it finds the model on your computer or
downloads it, starts it, and you chat. Agents and other programs connect to the same model over an
OpenAI-compatible and an Ollama-compatible API. Nothing you write leaves your computer.

![The window: speed and memory on the left, the chat on the right](assets/screenshot.png)

## Needs

- Linux x86-64 and an NVIDIA **Blackwell** card (RTX 50 series, RTX PRO Blackwell) with its driver, 580 or newer.
- About 22 GB of free GPU memory for the fastest mode. With about 16 GB, and 32 GB of RAM or more, it runs
  hybrid: part of the model stays in RAM, slower.
- 43 GB of free disk for the model and the engine.

## Run it

Download the AppImage from [Releases](https://github.com/riagentic/qwen-fitq/releases), then:

```sh
chmod +x qwen-fitq-*.AppImage
./qwen-fitq-*.AppImage
```

Or from source, with [aio-rs](https://github.com/riagentic/aio-rs)'s `ax` installed:

```sh
git clone https://github.com/riagentic/qwen-fitq && cd qwen-fitq
ax start
```

## First start

Is everything in place, the model starts by itself. Else the window asks:

- **Search this computer** looks for the model in your home folder, `/opt` and attached drives, by file name
  and size. One found: it is used. Several: you pick.
- **Download** fetches what is missing: the model (40 GB, from Hugging Face) and the engine (108 MB, from this
  repository's releases). It goes on where it stopped, and a file is used only once its SHA-256 is right.

## Connect programs

| For | Address |
|---|---|
| OpenAI clients | `http://127.0.0.1:8000/v1` |
| Ollama clients | `http://127.0.0.1:8000` |

Both are in the window's bottom bar with the model's name; a click copies them. No key is needed, and only this
computer can connect, unless you set `QWEN_FITQ_HOST`. The model sees 32,768 tokens at a time, one request after
the other.

## Settings

In the window: the model (with more than one on this computer), the GPU, how deeply it thinks, and how long an
answer may get. Left alone, the app takes a card with room for the whole model, one without a display if it can.

By environment variable, all optional:

| Variable | Default | Is |
|---|---|---|
| `QWEN_FITQ_PORT` | `8000` | the API's port |
| `QWEN_FITQ_HOST` | `127.0.0.1` | the address it listens on |
| `QWEN_FITQ_MODEL_DIR` | `/opt/models/fitq/<model>` if `/opt/models/fitq` exists, else `~/.local/share/fitq/<model>` | the folder of a Qwen4 35B-A3B model in FITQ format. Yours is used as it is |
| `QWEN_FITQ_DRAFTER_DIR` | beside the model | the folder of the small model that speeds up the big one |
| `QWEN_FITQ_ENGINE_BIN` | its own, in `~/.local/share/fitq/engine` | another `tensorfold-native` to run |

## What it is made of

- The app: `src/lib.rs`, styled by `assets/style.css`, on aio-rs v0.7.2. `ax dev` runs it with live edits,
  `ax test` its tests, `ax build --appimage` makes the file to share.
- The engine: [TensorFold](https://github.com/ashhart/TensorFold), unchanged, as
  [aktor-lab](https://github.com/aktor-lab/TensorFold) extended it for FITQ models (commit `1b61bf0da`).
- The model: [aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw).

## License

The app is [MIT](LICENSE). The engine is Apache-2.0, with its notices beside it in the release.
`assets/qwen4exp-40x256.prof` (which parts of the model hybrid mode keeps on the card) comes from
[Qwen4-TensorFold-FITQ](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ), [Apache-2.0](assets/qwen4exp-40x256.prof.LICENSE).
The model has its own license, downloaded with it.
