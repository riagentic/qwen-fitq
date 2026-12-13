//! Qwen FITQ: one page, one model — Qwen4-35B-A3B FITQ 4.00 bpw served by
//! TensorFold (DFlash2 drafter + suffix drafting) on a GPU the user picks.
//!
//! Out of the box: at boot the app checks the model files, downloads what
//! is missing (resumable, SHA-256 verified), then brings the engine up.
//! The window shows the speed of every reply as a big number and a chart,
//! the chat itself, and the addresses OpenAI and Ollama clients connect to.
//!
//! The cell is the state: the messages, the draft, the engine's life, the
//! download's progress, the GPUs and the last replies' speed. Everything
//! that touches the world — downloading, starting the engine, streaming a
//! reply, asking nvidia-smi — is an effect around it.
use aio::kit::{Alert, Button, Input, Markdown, Opt, Progress, Select, Size, Spinner, Tone, use_interval, Variant};
use aio::prelude::*;
use aio::ui::prelude::*;
use std::io::{BufRead, Read};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// One chat turn. `#[data]`: saved and sent through aio's serde.
#[aio::data]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Message {
    pub role: String,
    pub text: String,
    /// What the model thought before answering, when reasoning is on.
    /// `#[serde(default)]`: a talk saved before the picker loads as is.
    #[serde(default)]
    pub thinking: String,
    /// What a finished reply cost: its tokens, its wall time in ms and its
    /// tokens per second. Zero on a question, and on a reply that was cut.
    #[serde(default)]
    pub tokens: u64,
    #[serde(default)]
    pub ms: u64,
    #[serde(default)]
    pub tps: u64,
}

impl Message {
    fn user(text: String) -> Self {
        Self { role: "user".into(), text, ..Default::default() }
    }
    fn assistant(text: String) -> Self {
        Self { role: "assistant".into(), text, ..Default::default() }
    }
}

/// One GPU, as nvidia-smi reports it. `#[data]`: the picker's options.
#[aio::data]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Gpu {
    pub index: u32,
    pub name: String,
    pub total_mib: u64,
    pub used_mib: u64,
    /// A monitor is connected to it, or it draws the desktop.
    /// Absent in a list saved before it was asked for.
    #[serde(default)]
    pub display: bool,
    /// Why the engine cannot run on it; empty when it can.
    #[serde(default)]
    pub problem: String,
}

/// A FITQ pack the search found on this computer: its folder, the size of
/// its weights, and whether they are the official pack's.
#[aio::data]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Found {
    pub dir: String,
    pub bytes: u64,
    pub official: bool,
}

/// The first run's life: nothing to ask, asking to search, searching,
/// several packs to pick from, or nothing found.
const SETUP_ASK: &str = "ask";
const SETUP_SEARCHING: &str = "searching";
const SETUP_PICK: &str = "pick";
const SETUP_MISSING: &str = "missing";

/// The engine's life, as words the window shows.
const STOPPED: &str = "stopped";
const STARTING: &str = "starting";
const READY: &str = "ready";
const FAILED: &str = "failed";

/// The model plan's life, as words the window shows.
const DL_IDLE: &str = "idle";
const DL_FETCHING: &str = "fetching";
const DL_VERIFYING: &str = "verifying";
const DL_PAUSED: &str = "paused";

/// The reply a request belongs to: each send takes a new number, `stop`
/// takes one too, and the reading thread lets go of its connection when
/// its number is no longer the newest. The engine serves one request at
/// a time: a stopped reply must not keep its slot, and a quick new send
/// must not wake the old reader. Global because the reader is a detached
/// blocking thread; one chat runs at a time (`busy` guards).
static STREAM_GEN: AtomicU64 = AtomicU64::new(0);

/// The download's generation, same idea: every start or cancel takes a
/// new number, and the downloading thread lets go of its file when its
/// number is no longer the newest — two downloads never write one file.
static PREP_GEN: AtomicU64 = AtomicU64::new(0);
/// The search's generation: a cancel bumps it, and the walk stops.
static SEARCH_GEN: AtomicU64 = AtomicU64::new(0);

/// How many of the conversation's messages go to the server at most: the
/// last turns, never the whole file — 32K context is a window, not a disk.
const HISTORY: usize = 40;

/// How many replies' speeds the chart keeps.
const SPEED_HISTORY: usize = 24;

/// The engine's window: a prompt and its answer together.
const CONTEXT: usize = 32_768;

/// The longest answer: half the window, the talk needs the rest.
const MAX_ANSWER: u32 = 16_384;

/// The turns that leave room for the answer: the engine refuses a request
/// longer than its window. The oldest go first, a question with its answer;
/// the newest question always stays. Three bytes a token is more than text
/// takes in any language.
fn fitting(history: &[Message], max_tokens: u32) -> &[Message] {
    let room = CONTEXT.saturating_sub(max_tokens as usize);
    let tokens = |turns: &[Message]| turns.iter().map(|m| m.text.len() / 3 + 16).sum::<usize>();
    let from = (0..history.len()).step_by(2).find(|i| tokens(&history[*i..]) <= room);
    &history[from.unwrap_or(history.len().saturating_sub(1))..]
}

/// The tail of a conversation that fits the window. The window's start
/// moves half a window at a time, never one turn at a time: between two
/// moves every request begins with the same messages, so the engine's
/// prefix cache answers from where the last reply ended instead of reading
/// the whole talk again. The start is always even: a user turn.
fn recent(history: &[Message]) -> &[Message] {
    let step = HISTORY / 2;
    let start = (history.len().saturating_sub(1) / step).saturating_sub(1) * step;
    &history[start..]
}

/// Where a file of the plan goes: the model pack's folder, the drafter's,
/// or the engine's own place.
#[derive(Clone, Copy, PartialEq)]
enum Place {
    Pack,
    Drafter,
    Engine,
}

/// The plan: every file a chat needs, in download order — the engine, the
/// small pack files, then the drafter, then the 40 GB pack last, so a
/// cancel near the end costs the least. Each is one version of its file,
/// by commit, size and SHA-256: it downloads under another name
/// (`part_of`) and takes its place once its hash is proved.
struct Asset {
    repo: &'static str,
    name: &'static str,
    bytes: u64,
    sha: &'static str,
    to: Place,
}

impl Asset {
    fn url(&self) -> String {
        format!("{}/{}", self.repo, self.name)
    }
}

const PACK_NAME: &str = "Qwen4-35B-A3B-FITQ-4.00bpw";
const DRAFT_NAME: &str = "Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw";
/// The official pack's weights: their size and their SHA-256.
const PACK_BYTES: u64 = 39_960_516_608;
const PACK_SHA: &str = "1197886db8cc168643509cd2ab92762ff9b76936d09a872a943ed1a69244b796";
const ENGINE_NAME: &str = "tensorfold-native";
/// The engine's commit in aktor-lab/TensorFold: the release it is fetched
/// from and its folder here, so a newer app fetches its own.
const ENGINE_ID: &str = "1b61bf0da";
const ENGINE_REPO: &str = "https://github.com/riagentic/qwen-fitq/releases/download/engine-1b61bf0da";
const ENGINE_BYTES: u64 = 107_601_800;
const ENGINE_SHA: &str = "f4c510cf36eeb475d5490d282a312c996c6336b6a30bef962a28daec105366dd";
const PACK_REPO: &str = "https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw/resolve/f7e5182ba370ba6b237108970e8ced55d3ef7318";
const DRAFT_REPO: &str = "https://huggingface.co/aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/resolve/98f6b1502e848fa31fbfda15c1e6c0beb19cba36";

fn plan() -> Vec<Asset> {
    vec![
        Asset { repo: ENGINE_REPO, name: "tensorfold-native-linux-x64", bytes: ENGINE_BYTES, sha: ENGINE_SHA, to: Place::Engine },
        Asset { repo: PACK_REPO, name: "config.json", bytes: 3_831, sha: "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba", to: Place::Pack },
        Asset { repo: PACK_REPO, name: "tokenizer.json", bytes: 13_305_274, sha: "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e", to: Place::Pack },
        Asset { repo: PACK_REPO, name: "chat_template.jinja", bytes: 11_897, sha: "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0", to: Place::Pack },
        Asset { repo: PACK_REPO, name: "tokenizer_config.json", bytes: 7_334, sha: "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15", to: Place::Pack },
        Asset { repo: PACK_REPO, name: "model.fitq.sha256", bytes: 77, sha: "64e417472552bf3208a64d7d3fe5cb60991c616b20247516b75895f1cb46196f", to: Place::Pack },
        // The engine refuses a pack whose meta.source_files siblings are
        // absent beside the weights (only fitq_stats.json may be absent):
        // every one of them ships with the pack.
        Asset { repo: PACK_REPO, name: "LICENSE", bytes: 11_544, sha: "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a", to: Place::Pack },
        Asset { repo: PACK_REPO, name: "encoding_qwen4.py", bytes: 32_745, sha: "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7", to: Place::Pack },
        Asset { repo: PACK_REPO, name: "generation_config.json", bytes: 201, sha: "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc", to: Place::Pack },
        Asset { repo: PACK_REPO, name: "preprocessor_config.json", bytes: 476, sha: "87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b", to: Place::Pack },
        Asset { repo: PACK_REPO, name: "processing_qwen4.py", bytes: 31_336, sha: "8dc71255f89c3011b1b5ff58fc273b924c758a7cc08b80655a319d41b582bef8", to: Place::Pack },
        Asset { repo: PACK_REPO, name: "processor_config.json", bytes: 132, sha: "7d9a7834fe6f1b1510142f99002d51cef1654761976925642f08997b4dc276af", to: Place::Pack },
        Asset { repo: PACK_REPO, name: "qwen4_detector.py", bytes: 7_781, sha: "c2d6667ed07497bda43030ad7e5b971d5248dd36a1e95f85fa2d80c8f42c3e05", to: Place::Pack },
        Asset { repo: PACK_REPO, name: "tiktoken.model", bytes: 4_827_458, sha: "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315", to: Place::Pack },
        Asset { repo: PACK_REPO, name: "tokenization_qwen4.py", bytes: 14_766, sha: "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18", to: Place::Pack },
        Asset { repo: PACK_REPO, name: "video_preprocessor_config.json", bytes: 471, sha: "c84e9c5e79d3d05b7cdd19362a03d9b41cc1cc1af4c41b7ddabe399c1628a85a", to: Place::Pack },
        Asset { repo: DRAFT_REPO, name: "config.json", bytes: 2_072, sha: "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f", to: Place::Drafter },
        Asset { repo: DRAFT_REPO, name: "drafter.fitq.sha256", bytes: 79, sha: "bfb53418e824aca78f03d75f9e293f67e1a85726d1a9f2a567924fd8d1b3dc85", to: Place::Drafter },
        Asset { repo: DRAFT_REPO, name: "drafter.fitq", bytes: 455_691_840, sha: "47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2", to: Place::Drafter },
        Asset { repo: PACK_REPO, name: "model.fitq", bytes: PACK_BYTES, sha: PACK_SHA, to: Place::Pack },
    ]
}

/// Every byte of the plan: the progress bar's whole.
const DL_TOTAL: u64 = 40_434_465_922 + ENGINE_BYTES;

/// What the app keeps. Coalesced: each keystroke, each streamed chunk and
/// each download tick shows at once, and the writes land within 100 ms.
#[aio::cell(persist, coalesce, id = "chat")]
pub struct Chat {
    pub messages: Vec<Message>,
    pub draft: String,
    /// A reply is streaming.
    pub busy: bool,
    #[default("stopped")] // STOPPED; the test pins the two together
    pub engine: String,
    /// Dark or light, as the person chose; the system's until they do.
    pub dark: Option<bool>,
    /// The engine's log shows while it starts: the person's choice, kept.
    pub show_log: bool,
    /// The engine's last log lines, while it starts.
    pub engine_log: Vec<String>,
    /// Wall-clock ms when the last reply was sent, and its cost.
    pub sent_at: i64,
    pub last_tokens: u64,
    pub last_ms: u64,
    pub last_ttft_ms: u64,
    /// The last replies' tokens per second, newest last: the big number
    /// and the chart read this.
    pub speeds: Vec<u64>,
    pub error: Option<String>,
    /// The model plan's life: DL_IDLE, DL_FETCHING, DL_VERIFYING, DL_PAUSED.
    #[default("idle")]
    pub dl: String,
    /// The file the download is on, as the window names it.
    pub dl_item: String,
    /// Bytes of the whole plan in place (skipped, resumed and new alike).
    pub dl_got: u64,
    /// The download's recent rate, bytes per second.
    pub dl_rate: f64,
    /// How far the hash pass has read, 0..=100.
    pub verify_pct: u8,
    /// The prepare flow (download, then engine) is running.
    pub preparing: bool,
    /// The machine's GPUs, as nvidia-smi says, and the picked one.
    pub gpus: Vec<Gpu>,
    #[default("0")]
    pub gpu: String,
    /// The person chose the GPU: until then the app takes the card with
    /// the most free memory, each time it asks the machine.
    pub gpu_picked: bool,
    /// How deeply the model reasons before answering: the Qwen4
    /// template's off, low, high or xhigh. A setting, not part of the
    /// talk: it survives a new chat, and state saved before the picker
    /// lands on the default.
    #[default("off")]
    pub reasoning: String,
    /// The reply's answer budget in tokens. max_tokens limits the answer
    /// alone — the engine's thinking reserve gives reasoning its own,
    /// larger room on top — so a deep think can never starve the reply.
    /// The window's input sets it; a reply in flight keeps the number it
    /// was sent with. Four times the engine's 4096 default: complex
    /// reasoning answers are long.
    #[default(16384)]
    pub max_tokens: u32,
    /// What the engine's load is doing, in the engine log's own words —
    /// "Loading layers 12/48" — and how far it has come, 0..=100. The
    /// bar reads these while the engine starts; a finished load leaves
    /// them at rest, and the next start begins them again.
    #[default("Starting the engine")]
    pub load_phase: String,
    #[default(0)]
    pub load_pct: u8,
    /// Wall-clock ms when the load began: the bar's clock counts from it.
    #[default(0)]
    pub load_started: i64,
    /// How the running engine holds the model: GPU_ONLY (all on the card,
    /// the fastest) or HYBRID (the rarely used experts in host memory, for
    /// a card with less room). Empty while no engine runs.
    pub mode: String,
    /// What the engine holds right now, in MiB: read every few seconds
    /// while it runs, so the window shows where the model lives.
    pub vram_mib: u64,
    pub ram_mib: u64,
    /// Where the model and the engine were found on this computer; empty:
    /// the default place. `model_own`: the pack is not the official one.
    pub model_dir: String,
    pub model_own: bool,
    /// The person said yes to the download: later launches go on with it.
    pub dl_allowed: bool,
    /// The first run's life (SETUP_*); empty: nothing to ask.
    pub setup: String,
    /// What the boot's look found in place, and the search's finds.
    pub has_model: bool,
    pub has_engine: bool,
    pub found: Vec<Found>,
    /// The folder the search is in right now.
    pub search_at: String,
    /// Bytes the download still needs, and bytes free where they would go.
    pub dl_need: u64,
    pub disk_free: u64,
}

/// Where the engine and the model live: every piece overridable with an
/// environment variable, the defaults the FITQ recipes use. Resolved
/// inside effects (methods never touch the world). The GPU comes from
/// the window's picker, not from an environment variable.
#[derive(Clone)]
struct EngineCfg {
    bin: String,
    model: String,
    drafter: String,
    host: String,
    port: u16,
    model_id: String,
    /// The model folder is the user's own (QWEN_FITQ_MODEL_DIR): a pack
    /// they converted, not the official one. Its files are theirs — never
    /// downloaded, never measured against the official sizes.
    own_pack: bool,
}

/// The pack's weights in a model folder: `model.fitq`, else the one
/// `.fitq` a converter named after its publisher.
fn pack_file(dir: &std::path::Path) -> Option<std::path::PathBuf> {
    let named = dir.join("model.fitq");
    if named.is_file() {
        return Some(named);
    }
    std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).find(|p| p.extension().is_some_and(|x| x == "fitq"))
}

/// The name a model folder is served under: the engine's own rule, the
/// folder's name.
fn folder_name(dir: &str) -> String {
    std::path::Path::new(dir).file_name().map_or_else(|| dir.to_string(), |n| n.to_string_lossy().into_owned())
}

/// The packs' home: the recipe's /opt/models/fitq where it exists, else a
/// folder the user owns — a fresh machine downloads with no root and no
/// setup.
fn packs_home() -> std::path::PathBuf {
    let shared = std::path::Path::new("/opt/models/fitq");
    if shared.is_dir() { shared.to_path_buf() } else { aio::paths::xdg_data_home().join("fitq") }
}

/// The engine's own place, where the download puts it.
fn engine_home() -> String {
    aio::paths::xdg_data_home().join("fitq/engine").join(ENGINE_ID).join(ENGINE_NAME).display().to_string()
}

/// A download's name until its hash is proved: a half file is never run,
/// read, or taken for the whole one.
fn part_of(path: &std::path::Path) -> std::path::PathBuf {
    let mut part = path.as_os_str().to_owned();
    part.push(".part");
    part.into()
}

/// The packs the model picker offers: what is in `home` now, then the
/// `known` finds of an earlier search whose weights are still there. No
/// search of the computer: one folder is read. Blocking.
fn local_packs(home: &std::path::Path, known: &[Found]) -> Vec<Found> {
    let mut packs = scan(&[home.to_path_buf()], &[], &|_| true);
    for p in known {
        if !packs.iter().any(|q| q.dir == p.dir) && pack_file(std::path::Path::new(&p.dir)).is_some() {
            packs.push(p.clone());
        }
    }
    packs
}

impl EngineCfg {
    /// Where everything is, most explicit first: an environment variable,
    /// then the pack the search found on this computer (`dir`, `own`; empty
    /// when it found none) while it is still there, then the default place.
    fn of(dir: &str, own: bool) -> Self {
        let env = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
        let bin = env("QWEN_FITQ_ENGINE_BIN").unwrap_or_else(engine_home);
        let found = (!dir.is_empty() && pack_file(std::path::Path::new(dir)).is_some()).then(|| dir.to_string());
        let home = packs_home();
        let env_model = env("QWEN_FITQ_MODEL_DIR");
        let own_pack = env_model.is_some() || (found.is_some() && own);
        let model = env_model.or(found).unwrap_or_else(|| home.join(PACK_NAME).display().to_string());
        // The drafter beside a found pack, when one is there; else the packs' home.
        let beside = std::path::Path::new(&model).parent().map(|p| p.join(DRAFT_NAME)).filter(|p| p.is_dir());
        let drafter = env("QWEN_FITQ_DRAFTER_DIR")
            .unwrap_or_else(|| beside.unwrap_or_else(|| home.join(DRAFT_NAME)).display().to_string());
        Self {
            bin,
            drafter,
            host: env("QWEN_FITQ_HOST").unwrap_or_else(|| "127.0.0.1".into()),
            port: env("QWEN_FITQ_PORT").and_then(|p| p.parse().ok()).unwrap_or(8000),
            model_id: folder_name(&model),
            own_pack,
            model,
        }
    }

    /// Where a file of the plan belongs.
    fn file(&self, a: &Asset) -> std::path::PathBuf {
        match a.to {
            Place::Pack => std::path::Path::new(&self.model).join(a.name),
            Place::Drafter => std::path::Path::new(&self.drafter).join(a.name),
            Place::Engine => (&self.bin).into(),
        }
    }

    /// Whether the plan has to fetch it: not into the person's own pack, not
    /// an engine they named, and nothing that is there already. A small file
    /// that is there is taken as it stands; weights must have their size.
    fn lacks(&self, a: &Asset) -> bool {
        let ours = match a.to {
            Place::Pack => !self.own_pack,
            Place::Drafter => true,
            Place::Engine => self.bin == engine_home(),
        };
        let there = |m: std::fs::Metadata| m.is_file() && (m.len() == a.bytes || !a.name.ends_with(".fitq"));
        ours && !std::fs::metadata(self.file(a)).is_ok_and(there)
    }

    /// What this machine's programs connect to.
    fn base(&self) -> String {
        format!("http://{}:{}", if self.host == "0.0.0.0" { "127.0.0.1" } else { &self.host }, self.port)
    }
}

/// What one SSE line said, when it said something the stream must act on.
#[derive(Debug, PartialEq)]
enum SseEvent {
    Error(String),
    Done,
}

/// How often a streaming reply reaches the window.
const FLUSH: Duration = Duration::from_millis(40);

/// Parses one SSE line; the answer's tokens go into `batch` and the
/// reasoning's into `thinking` (the stream hands them to the window every
/// FLUSH, not every token), and the server's own completion count into
/// `tokens`. Pure: the tests feed it real chunks.
fn sse_line(line: &str, thinking: &mut String, batch: &mut String, tokens: &mut u64) -> Option<SseEvent> {
    let rest = line.strip_prefix("data:")?.trim();
    if rest.is_empty() {
        return None;
    }
    if rest == "[DONE]" {
        return Some(SseEvent::Done);
    }
    let Ok(v) = aio::serde_json::from_str::<aio::serde_json::Value>(rest) else { return None };
    if let Some(err) = v.get("error").and_then(|e| e.get("message")).and_then(|m| m.as_str()) {
        return Some(SseEvent::Error(err.to_string()));
    }
    let delta = &v["choices"][0]["delta"];
    if let Some(rc) = delta["reasoning_content"].as_str() && !rc.is_empty() {
        thinking.push_str(rc);
    }
    if let Some(content) = delta["content"].as_str() && !content.is_empty() {
        batch.push_str(content);
    }
    if let Some(ct) = v.get("usage").and_then(|u| u.get("completion_tokens")).and_then(|t| t.as_u64()) {
        *tokens = ct;
    }
    None
}

/// The request the recipe serves: greedy, the picked reasoning level, the
/// answer budget, usage in the stream, one request at a time. Off is the
/// template's `enable_thinking: false`; a level rides `enable_thinking: true`
/// with its effort — the two shapes the template accepts, never both at once
/// (off with an effort, or thinking on with off, it raises on). max_tokens
/// limits the answer: the engine serves with a thinking reserve, so the
/// reasoning gets its own, larger room and the two never compete.
fn chat_request(cfg: &EngineCfg, history: &[Message], reasoning: &str, max_tokens: u32) -> aio::serde_json::Value {
    let kwargs = if reasoning == "off" {
        aio::serde_json::json!({ "enable_thinking": false })
    } else {
        aio::serde_json::json!({ "enable_thinking": true, "reasoning_effort": reasoning })
    };
    aio::serde_json::json!({
        "model": cfg.model_id,
        "messages": history
            .iter()
            .map(|m| aio::serde_json::json!({ "role": m.role, "content": m.text }))
            .collect::<Vec<_>>(),
        "stream": true,
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": kwargs,
        "stream_options": { "include_usage": true },
    })
}

/// POSTs the request and reads the SSE stream, calling `delta_thinking`
/// on the cell every batch of reasoning and `delta` every batch of
/// answer, and returning what the server reported. Blocking:
/// it runs on `aio::rt()`'s blocking pool.
fn stream_chat(body: &aio::serde_json::Value, url: &str, h: &aio::Handle<Chat>, epoch: u64) -> Result<u64, String> {
    if STREAM_GEN.load(Ordering::Relaxed) != epoch {
        return Ok(0); // stopped before the request went out
    }
    let cfg = aio::ureq::Agent::config_builder()
        .timeout_global(None)
        .timeout_per_read(Some(Duration::from_secs(300)))
        .http_status_as_error(false)
        .build();
    let agent = aio::capabilities::agent("qwen-fitq", cfg);
    let mut res = agent
        .post(url)
        .header("content-type", "application/json")
        .send(body.to_string())
        .map_err(|e| format!("{url}: {e}"))?;
    let status = res.status();
    if status != 200 {
        let text = res.body_mut().read_to_string().unwrap_or_default();
        return Err(format!("HTTP {status}: {}", text.trim()));
    }
    let mut reader = std::io::BufReader::new(res.into_body().into_reader());
    let mut think = String::new();
    let mut batch = String::new();
    let mut tokens = 0u64;
    let mut line = String::new();
    let live = || STREAM_GEN.load(Ordering::Relaxed) == epoch;
    let flush = |think: &mut String, batch: &mut String| {
        if !think.is_empty() {
            _ = h.delta_thinking(std::mem::take(think));
        }
        if !batch.is_empty() {
            _ = h.delta(std::mem::take(batch));
        }
    };
    // The first text goes at once (the first-token time stays honest),
    // then at most one call per FLUSH: a slow reply shows token by token,
    // a fast one costs the window ~25 updates a second, not hundreds.
    let mut sent = None::<Instant>;
    while live() {
        line.clear();
        if reader.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            break;
        }
        if !live() {
            break; // stopped while this line was read: it belongs to no reply
        }
        match sse_line(&line, &mut think, &mut batch, &mut tokens) {
            Some(SseEvent::Error(msg)) => return Err(msg),
            Some(SseEvent::Done) => break,
            None => {}
        }
        if sent.is_none_or(|t| t.elapsed() >= FLUSH) && !(think.is_empty() && batch.is_empty()) {
            flush(&mut think, &mut batch);
            sent = Some(Instant::now());
        }
    }
    if live() {
        flush(&mut think, &mut batch);
    }
    Ok(tokens)
}

/// `/health` is open and says the server is up once the model is loaded.
fn health_ok(body: &str) -> bool {
    match aio::serde_json::from_str::<aio::serde_json::Value>(body) {
        Ok(v) => {
            v.get("status").and_then(|s| s.as_str()) == Some("ok")
                || v.get("ok").and_then(|o| o.as_bool()) == Some(true)
        }
        Err(_) => body.contains("\"ok\""),
    }
}

/// One of /proc's sizes in kB: "MemTotal:  32614532 kB" under the key
/// "MemTotal:" — /proc/meminfo and /proc/<pid>/status write them alike.
fn proc_kb(text: &str, key: &str) -> Option<u64> {
    text.lines().find_map(|l| l.strip_prefix(key))?.split_whitespace().next()?.parse().ok()
}

fn meminfo_gib(meminfo: &str, key: &str) -> Option<u64> {
    proc_kb(meminfo, key).map(|kb| kb / (1024 * 1024))
}

/// How the engine holds the model, as words the window shows.
const GPU_ONLY: &str = "gpu-only";
const HYBRID: &str = "hybrid";

/// The recipe's ranking of the model's experts, most used first: hybrid
/// keeps the top of it on the card. Apache-2.0, from Qwen4-TensorFold-FITQ's
/// configs/profiles.
const EXPERT_PROFILE: &[u8] = include_bytes!("../assets/qwen4exp-40x256.prof");

/// Free GPU memory from which all-on-the-card is worth a try. Measured on
/// a 24 GB Blackwell card: 20.5 GiB free had no room, 23.9 GiB had.
const GPU_ONLY_FREE_MIB: u64 = 21_500;

/// Hybrid pins ~14.5 GiB of the model in host memory: the recipe asks for
/// a 32 GB machine.
/// Less the part its firmware and its own graphics keep.
const HYBRID_RAM_GIB: u64 = 28;

/// Free GPU memory under which not even hybrid starts: the engine keeps
/// 11.8 GiB of weights on the card whatever the plan, beside its reserve.
const HYBRID_FREE_MIB: u64 = 13_000;

/// One way to start the engine: its mode, and how many expert lines of
/// 256 stay on the card (0: all of the model does).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Plan {
    mode: &'static str,
    lines: u32,
}

/// The ways to start the engine, best first: all on the card when it has
/// the room — the fastest — then hybrid, holding less on the card at each
/// step (128 lines is the recipe's 4.00 bpw preset). A plan the card has
/// no room for ends in seconds, and the next is tried. With nothing that
/// should fit, there is no plan.
fn plans(free_mib: u64, ram_gib: u64) -> Vec<Plan> {
    let mut plans = vec![];
    if free_mib >= GPU_ONLY_FREE_MIB {
        plans.push(Plan { mode: GPU_ONLY, lines: 0 });
    }
    if free_mib >= HYBRID_FREE_MIB && ram_gib >= HYBRID_RAM_GIB {
        plans.extend([128, 96, 64].map(|lines| Plan { mode: HYBRID, lines }));
    }
    plans
}

/// How good a card is when the app chooses: one the engine runs on at all,
/// then room for the whole model,
/// then no display (a model on the desktop's card makes the desktop stall),
/// then the most free memory.
fn card_rank(g: &Gpu) -> (bool, bool, bool, u64) {
    let free = g.total_mib.saturating_sub(g.used_mib);
    (g.problem.is_empty(), free >= GPU_ONLY_FREE_MIB, !g.display, free)
}

/// Every try, in order: the picked card's plans first, then the other
/// cards', best first — a pick whose card another program has since
/// filled does not strand the app while the card beside it has room. With
/// no plan anywhere (or no GPU list at all), the picked card still gets
/// its one try: the engine says why not.
fn attempts(gpus: &[Gpu], picked: &str, ram_gib: u64) -> Vec<(String, Plan)> {
    let free = |g: &Gpu| g.total_mib.saturating_sub(g.used_mib);
    let mut cards: Vec<&Gpu> = gpus.iter().filter(|g| g.problem.is_empty()).collect();
    cards.sort_by_key(|g| (g.index.to_string() != picked, std::cmp::Reverse(card_rank(g))));
    let tries: Vec<(String, Plan)> = cards
        .iter()
        .flat_map(|g| plans(free(g), ram_gib).into_iter().map(|p| (g.index.to_string(), p)))
        .collect();
    if tries.is_empty() {
        return vec![(picked.to_string(), Plan { mode: GPU_ONLY, lines: 0 })];
    }
    tries
}

/// The card with room for the whole model while the engine runs hybrid:
/// the fastest mode is one restart away. The freest such card; none while
/// the engine is already GPU-only, or no card has the room.
fn faster_card(mode: &str, gpus: &[Gpu]) -> Option<u32> {
    let free = |g: &&Gpu| g.total_mib.saturating_sub(g.used_mib);
    gpus.iter().filter(|g| mode == HYBRID && g.problem.is_empty() && free(g) >= GPU_ONLY_FREE_MIB).max_by_key(|g| card_rank(g)).map(|g| g.index)
}

/// Folders a search never enters: not places a model is kept.
const SCAN_SKIP: [&str; 8] = ["proc", "sys", "dev", "node_modules", ".git", "target", "snap", "lost+found"];
const SCAN_DEPTH: usize = 12;
/// Weights smaller than this are a drafter, not a model.
const MIN_PACK_BYTES: u64 = 4 << 30;

/// A `.fitq` file as a find: weights of a model's size. The official
/// pack's half-finished download (its hash file beside it, its size
/// short) is not one — the download goes on with it instead.
fn found_pack(dir: &std::path::Path, bytes: u64, sidecar: &str) -> Option<Found> {
    let official = bytes == PACK_BYTES;
    if bytes < MIN_PACK_BYTES || (!official && sidecar.contains(PACK_SHA)) {
        return None;
    }
    Some(Found { dir: dir.display().to_string(), bytes, official })
}

/// The folders of `/proc/mounts` that are another machine's: network
/// shares and user-space mounts. A search stays off them — a walk there is
/// slow, and a 40 GB model is not run across a network.
fn network_mounts(mounts: &str) -> Vec<std::path::PathBuf> {
    const REMOTE: [&str; 9] = ["nfs", "nfs4", "cifs", "smb3", "smbfs", "9p", "afs", "ceph", "glusterfs"];
    mounts
        .lines()
        .filter_map(|l| {
            let mut f = l.split(' ');
            let (at, kind) = (f.nth(1)?, f.next()?);
            (REMOTE.contains(&kind) || kind.starts_with("fuse.")).then(|| at.replace("\\040", " ").into())
        })
        .collect()
}

/// Walks `roots` for FITQ packs, by name and size
/// alone: no file is opened but a pack's small hash file. Links are not
/// followed, the `skip` folders are not entered, and `live` is asked at
/// every folder: false ends the walk. The official pack comes first, then
/// the largest. Blocking.
fn scan(
    roots: &[std::path::PathBuf],
    skip: &[std::path::PathBuf],
    live: &dyn Fn(&std::path::Path) -> bool,
) -> Vec<Found> {
    let mut packs = vec![];
    let mut stack: Vec<(std::path::PathBuf, usize)> = roots.iter().rev().map(|r| (r.clone(), 0)).collect();
    while let Some((dir, depth)) = stack.pop() {
        if !live(&dir) {
            break;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for e in entries.flatten() {
            let Ok(kind) = e.file_type() else { continue };
            let name = e.file_name().to_string_lossy().into_owned();
            if kind.is_dir() {
                let path = e.path();
                if depth < SCAN_DEPTH && !SCAN_SKIP.contains(&name.as_str()) && !skip.contains(&path) {
                    stack.push((path, depth + 1));
                }
            } else if kind.is_file() && name.ends_with(".fitq") {
                let bytes = e.metadata().map_or(0, |m| m.len());
                let sidecar = std::fs::read_to_string(dir.join("model.fitq.sha256")).unwrap_or_default();
                packs.extend(found_pack(&dir, bytes, &sidecar));
            }
        }
    }
    packs.sort_by_key(|p: &Found| (!p.official, std::cmp::Reverse(p.bytes), p.dir.clone()));
    packs.dedup();
    packs
}

/// Where a search looks: the home folder, then the places models and
/// attached drives are kept.
fn scan_roots() -> Vec<std::path::PathBuf> {
    let mut roots = vec![aio::paths::user_home()];
    roots.extend(["/opt", "/mnt", "/media", "/run/media", "/data", "/srv"].map(std::path::PathBuf::from));
    roots.retain(|r| r.is_dir());
    roots
}

/// Bytes free on the disk `path` will live on (its nearest folder that
/// exists), as `df` says; 0 when it cannot say. Blocking.
fn disk_free(path: &std::path::Path) -> u64 {
    let at = path.ancestors().find(|p| p.exists()).unwrap_or(std::path::Path::new("/"));
    std::process::Command::new("df")
        .args(["-B1", "--output=avail"])
        .arg(at)
        .output()
        .ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).lines().nth(1)?.trim().parse().ok())
        .unwrap_or(0)
}

/// What is in place for `cfg`: the model's weights whole (an own pack: any
/// weights), the engine's binary, the bytes the plan still has to fetch
/// and the bytes free for them. Blocking.
fn in_place(cfg: &EngineCfg) -> (bool, bool, u64, u64) {
    let dir = std::path::Path::new(&cfg.model);
    let size = |p: std::path::PathBuf| std::fs::metadata(p).map_or(0, |m| m.len());
    let model = pack_file(dir).map(size).is_some_and(|n| cfg.own_pack || n == PACK_BYTES);
    let need = plan()
        .iter()
        .filter(|a| cfg.lacks(a))
        .map(|a| a.bytes.saturating_sub(size(part_of(&cfg.file(a)))))
        .sum();
    (model, std::path::Path::new(&cfg.bin).is_file(), need, disk_free(dir))
}

/// The engine's port is free to bind. Asked for a few seconds: an engine
/// just stopped lets go of it within a beat. Blocking.
fn port_free(host: &str, port: u16) -> bool {
    (0..15).any(|n| {
        if n > 0 {
            std::thread::sleep(Duration::from_millis(200));
        }
        std::net::TcpListener::bind((host, port)).is_ok()
    })
}

/// Said when the person named an engine that is not there.
fn engine_missing_text(bin: &str) -> String {
    format!("QWEN_FITQ_ENGINE_BIN names {bin}, and no engine is there. Unset it, and the app fetches its own.")
}

/// The engine's GPU memory in MiB, from nvidia-smi's per-process CSV
/// ("3968054, 15696"): the line of its pid.
fn parse_app_vram(out: &str, pid: u32) -> Option<u64> {
    out.lines().find_map(|line| {
        let (p, mib) = line.split_once(',')?;
        (p.trim().parse::<u32>().ok()? == pid).then(|| mib.trim().parse().ok())?
    })
}

/// What the engine holds right now: (GPU memory, RAM) in MiB. `None` once
/// its process is gone. Blocking.
fn engine_usage(pid: u32) -> Option<(u64, u64)> {
    let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    let ram = proc_kb(&status, "VmRSS:")? / 1024;
    let vram = std::process::Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .and_then(|o| parse_app_vram(&String::from_utf8_lossy(&o.stdout), pid))
        .unwrap_or(0);
    Some((vram, ram))
}

/// RAM that must stay free beyond the model file for the read-ahead to
/// run: the engine's own ~20.8 GB copy of the n-gram table, and room to
/// breathe. Under it, the read-ahead would only push the machine to swap.
const WARM_SPARE_GIB: u64 = 28;

/// Reads the model file end to end on several threads, into the page
/// cache: the engine maps the file and would otherwise fault it in page
/// by page, at a tenth of what the disk gives — measured on NVMe, 40 GB
/// in 9 s here against 2 to 3 minutes there. Reports its progress to the
/// load bar, and lets go the moment the prepare is cancelled. Blocking.
fn warm_file(path: &std::path::Path, epoch: u64, h: &aio::Handle<Chat>) {
    use std::io::Seek;
    let Ok(size) = std::fs::metadata(path).map(|m| m.len()) else { return };
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16) as u64;
    let part = size.div_ceil(threads).max(1);
    let done = AtomicU64::new(0);
    let live = || PREP_GEN.load(Ordering::Relaxed) == epoch;
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|i| {
                let (done, live) = (&done, &live);
                scope.spawn(move || {
                    let Ok(mut file) = std::fs::File::open(path) else { return };
                    let (mut at, end) = (i * part, size.min((i + 1) * part));
                    if file.seek(std::io::SeekFrom::Start(at)).is_err() {
                        return;
                    }
                    let mut buf = vec![0u8; 8 << 20];
                    while at < end && live() {
                        let want = buf.len().min((end - at) as usize);
                        match file.read(&mut buf[..want]) {
                            Ok(0) | Err(_) => return,
                            Ok(n) => {
                                at += n as u64;
                                done.fetch_add(n as u64, Ordering::Relaxed);
                            }
                        }
                    }
                })
            })
            .collect();
        while workers.iter().any(|w| !w.is_finished()) {
            let got = done.load(Ordering::Relaxed);
            _ = h.load_tick(
                format!("Reading the model from disk · {} of {}", human_bytes(got), human_bytes(size)),
                (got * 100 / size.max(1)) as u8,
            );
            std::thread::sleep(Duration::from_millis(200));
        }
    });
}

/// The engine's two ways of saying the card has no room: for a stream
/// ("fits no stream"), or for the weights themselves ("do not fit").
fn no_room_line(line: &str) -> bool {
    line.contains("fits no stream") || (line.contains("do not fit") && line.contains("memory budget"))
}

/// Why the engine left without serving, in the window's words, when its
/// log says the card has no room: what each card has free and what the
/// model needs — the answer is on the screen, not in a log.
fn no_room_text(gpus: &[Gpu]) -> String {
    let free = |g: &Gpu| g.total_mib.saturating_sub(g.used_mib) as f64 / 1024.0;
    let cards: Vec<String> = gpus.iter().map(|g| format!("GPU {} has {:.1} GB free", g.index, free(g))).collect();
    let cards = if cards.is_empty() { "the GPU is full".to_string() } else { cards.join(", ") };
    format!(
        "No GPU has room for the model: {cards}. It needs about 22 GB all on a card, or about 16 GB in hybrid mode. Close what is using a card, then press Start."
    )
}

/// Why the engine cannot run on a card: its generation (Blackwell is
/// compute capability 12.0, the one the engine is built for), its driver
/// (CUDA 13 came with 580), its memory, and the computer's when the model
/// has to be shared with it. What nvidia-smi did not say is no reason
/// against it.
fn card_problem(total_mib: u64, cap: &str, driver: &str, ram_gib: u64) -> &'static str {
    let major = driver.split('.').next().and_then(|v| v.parse::<u32>().ok());
    if cap.parse::<f32>().is_ok() && cap != "12.0" {
        "it is not a Blackwell card (RTX 50 series or RTX PRO Blackwell)"
    } else if major.is_some_and(|v| v < 580) {
        "its NVIDIA driver is too old: update it to 580 or newer"
    } else if total_mib < HYBRID_FREE_MIB {
        "it has less than 16 GB of memory"
    } else if total_mib < GPU_ONLY_FREE_MIB && ram_gib < HYBRID_RAM_GIB {
        "it cannot hold the whole model, and sharing it with the computer takes 32 GB of RAM"
    } else {
        ""
    }
}

/// What to say when no card here can run the engine; nothing when one can.
fn no_card_text(gpus: &[Gpu]) -> Option<String> {
    if gpus.is_empty() {
        return Some("No NVIDIA card was found. The model needs a Blackwell card (RTX 50 series or RTX PRO Blackwell) with 16 GB or more, and its driver, 580 or newer.".into());
    }
    if gpus.iter().any(|g| g.problem.is_empty()) {
        return None;
    }
    Some(gpus.iter().map(|g| format!("The model cannot run on the {}: {}.", g.name, g.problem)).collect::<Vec<_>>().join(" "))
}

/// nvidia-smi's CSV into GPUs: "0, NVIDIA RTX PRO 4000 Blackwell, 24576, 1024".
/// Pure; a line that does not parse is skipped, and no GPU at all is an
/// empty list (the picker stays hidden).
fn parse_nvidia_smi(out: &str, ram_gib: u64) -> Vec<Gpu> {
    out.lines()
        .filter_map(|line| {
            let f: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
            if f.len() < 4 {
                return None;
            }
            let total_mib = f[2].parse().ok()?;
            Some(Gpu {
                index: f[0].parse().ok()?,
                name: f[1].into(),
                total_mib,
                used_mib: f[3].parse().ok()?,
                display: f.get(4).is_some_and(|v| *v == "Yes") || f.get(5).is_some_and(|v| *v == "Enabled"),
                problem: card_problem(total_mib, f.get(6).copied().unwrap_or(""), f.get(7).copied().unwrap_or(""), ram_gib).into(),
            })
        })
        .collect()
}

/// The process of the engine started last, 0 before the first.
static ENGINE_PID: AtomicU32 = AtomicU32::new(0);

/// Waits until a stopped engine is gone, 15 s at most: until then its card
/// looks full and its port taken, and a restart would move to another card.
async fn engine_gone(pid: u32) {
    let proc = std::path::PathBuf::from(format!("/proc/{pid}"));
    for _ in 0..150 {
        if pid == 0 || !proc.exists() {
            return;
        }
        aio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// The machine's GPUs, one question to nvidia-smi. Blocking.
fn query_gpus() -> Vec<Gpu> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let ram_gib = meminfo_gib(&meminfo, "MemTotal:").unwrap_or(u64::MAX);
    match std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=index,name,memory.total,memory.used,display_attached,display_active,compute_cap,driver_version", "--format=csv,noheader,nounits"])
        .output()
    {
        Ok(o) if o.status.success() => parse_nvidia_smi(&String::from_utf8_lossy(&o.stdout), ram_gib),
        _ => vec![],
    }
}

/// One line of the picker: "GPU 0 · RTX PRO 4000 Blackwell · 22.5 GB free".
fn gpu_label(g: &Gpu) -> String {
    let mut s = format!("GPU {} · {}", g.index, g.name.trim_start_matches("NVIDIA "));
    if g.total_mib > 0 {
        let free = g.total_mib.saturating_sub(g.used_mib) as f64 / 1024.0;
        s.push_str(&format!(" · {free:.1} GB free"));
    }
    if g.display {
        s.push_str(" · display");
    }
    s
}

/// Bytes the way a person reads them.
fn human_bytes(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.2} GB", n as f64 / 1e9)
    } else if n >= 1_000_000 {
        format!("{:.1} MB", n as f64 / 1e6)
    } else {
        format!("{n} B")
    }
}

fn rate_text(rate: f64) -> String {
    format!("{:.1} MB/s", rate / 1_000_000.0)
}

fn eta_text(remaining: u64, rate: f64) -> String {
    if rate <= 0.0 {
        return String::new();
    }
    let secs = remaining as f64 / rate;
    if secs < 60.0 {
        "under a minute".into()
    } else if secs < 3600.0 {
        format!("~{} min", (secs / 60.0).round() as u64)
    } else {
        format!("~{:.1} h", secs / 3600.0)
    }
}

/// The download card's line: "12.00 GB of 40.54 GB · 8.0 MB/s · ~1 h left".
fn progress_line(got: u64, rate: f64) -> String {
    let mut s = format!("{} of {}", human_bytes(got), human_bytes(DL_TOTAL));
    if rate > 0.0 {
        s.push_str(&format!(" · {}", rate_text(rate)));
        let eta = eta_text(DL_TOTAL.saturating_sub(got), rate);
        if !eta.is_empty() {
            s.push_str(&format!(" · {eta} left"));
        }
    }
    s
}

/// What one engine log line says about the load: the phase in the
/// engine's own words, and how far along it is, 0..=100. `None` when the
/// line says nothing about the load. The caller keeps the percent
/// monotonic: the log's phases overlap — the n-gram copy settles beside
/// the last layers — and the bar only ever moves forward.
fn load_step(line: &str) -> Option<(String, u8)> {
    // The packs verify before anything maps them. The model's payload is
    // tens of GB; the drafter's is a fraction of one — and the drafter's
    // verify is the load's last move, so the same line shape lands in two
    // places. "verified … skipped" is the fast path, "checked in … s" the
    // hashing pass: both speak of the same phase.
    if line.contains("payload bytes") && (line.contains("verified") || line.contains("checked in")) {
        let bytes: u64 = payload_digits(line).unwrap_or(0);
        return Some(if bytes > 1_000_000_000 {
            ("Verifying the weights".into(), 2)
        } else {
            ("Loading the drafter".into(), 99)
        });
    }
    if line.contains("n-gram table:") && line.contains("shards") {
        return Some(("Mapping the n-gram table".into(), 4));
    }
    if line.contains("load: kits") {
        return Some(("Kernels ready".into(), 9));
    }
    if line.contains("token table (embedding)") {
        return Some(("Reading the token table".into(), 12));
    }
    if line.contains("load: embedding, mixer, head") {
        return Some(("Heads and mixer loaded".into(), 16));
    }
    if let Some((_, rest)) = line.split_once("loaded layer ") {
        // "rank 1/1 loaded layer 12/48": the one line that walks —
        // 16 + 80·n/m carries the layers across the load's long middle.
        let mut sides = rest.split('/');
        let now = sides.next()?.split_whitespace().next()?.parse::<u32>().ok()?;
        let all = sides.next()?.split_whitespace().next()?.parse::<u32>().ok()?;
        if all == 0 || now > all {
            return None;
        }
        let pct = 16 + (80 * now / all) as u8;
        return Some((format!("Loading layers {now}/{all}"), pct));
    }
    if line.contains("load: layers") {
        return Some(("Layers on the card".into(), 96));
    }
    if line.contains("n-gram table warm:") || line.contains("n-gram table held") || line.contains("n-gram rows built") {
        return Some(("Warming the n-gram table".into(), 97));
    }
    if line.contains("n-gram table settled") {
        return Some(("Mapping the n-gram table to the card".into(), 98));
    }
    if line.contains("dflash2: drafter") {
        return Some(("Loading the drafter".into(), 99));
    }
    if line.contains("serving ") && line.contains("/v1") {
        return Some(("Ready to answer".into(), 99));
    }
    None
}

/// The pack's payload size: the digits just before "payload bytes" in a
/// fitq log line — the size leads, the words follow.
fn payload_digits(line: &str) -> Option<u64> {
    let (head, _) = line.split_once("payload bytes")?;
    let digits: String = head
        .chars()
        .rev()
        .skip_while(|c| c.is_whitespace())
        .take_while(|c| c.is_ascii_digit())
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    digits.parse().ok()
}

/// The chart's bars: each reply's speed as (tokens, style). The newest bar
/// is full strength, older ones fade back; every bar keeps a visible height.
fn chart_bars(speeds: &[u64]) -> Vec<(u64, String)> {
    let max = speeds.iter().copied().max().unwrap_or(0);
    let n = speeds.len();
    speeds
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let pct = if max == 0 {
                6
            } else {
                (((*v as f64) / max as f64) * 100.0).round() as u32
            }
            .clamp(6, 100);
            let o = if n <= 1 { 1.0 } else { 0.4 + 0.6 * (i as f64 / (n - 1) as f64) };
            (*v, format!("height: {pct}%; opacity: {o:.2}"))
        })
        .collect()
}

/// A reply's tokens per second: the generation's own rate. The wait for
/// the first token is the prompt's cost and has its own number in the
/// window; a reply too short to time apart counts its whole wall time.
fn speed(tokens: u64, ms: u64, ttft_ms: u64) -> u64 {
    let generating = ms.saturating_sub(ttft_ms);
    tokens.saturating_mul(1000) / if generating >= 100 { generating } else { ms.max(1) }
}

/// The speed history keeps its tail: the chart is a window, not a disk.
fn push_speed(speeds: &mut Vec<u64>, v: u64) {
    if v == 0 {
        return;
    }
    speeds.push(v);
    let n = speeds.len();
    if n > SPEED_HISTORY {
        speeds.drain(..n - SPEED_HISTORY);
    }
}

/// A file downloaded whole and not proved yet: what it is, and where it
/// belongs.
struct Fresh {
    name: &'static str,
    sha: &'static str,
    path: std::path::PathBuf,
    program: bool,
}

/// Why a file did not arrive: worth another try (the network), or not (the
/// server refuses it, the disk is full).
struct Broken {
    why: String,
    again: bool,
}

/// The download's end: cancelled by the user, or complete with the list
/// of files to prove.
enum PlanDone {
    Cancelled,
    Complete(Vec<Fresh>),
}

/// Streams one asset to `path`, resuming a partial file when the server
/// honours Range. `base_done` is the plan's bytes already in place before
/// this asset, so the window's progress counts resumes too. Blocking.
fn fetch_one(
    agent: &aio::ureq::Agent,
    a: &Asset,
    path: &std::path::Path,
    base_done: u64,
    epoch: u64,
    h: &aio::Handle<Chat>,
) -> Result<bool, Broken> {
    let live = || PREP_GEN.load(Ordering::Relaxed) == epoch;
    let broken = |again: bool, e: &dyn std::fmt::Display| Broken { why: format!("{}: {e}", a.name), again };
    let start = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    _ = h.dl_tick(a.name.to_string(), base_done + start, 0.0);
    let mut req = agent.get(a.url().as_str());
    if start > 0 {
        req = req.header("range", format!("bytes={start}-"));
    }
    let mut res = req.call().map_err(|e| broken(true, &e))?;
    let status = res.status().as_u16();
    if status != 200 && status != 206 {
        let text = res.body_mut().read_to_string().unwrap_or_default();
        let text: String = text.trim().chars().take(200).collect();
        return Err(broken(status >= 500 || status == 408 || status == 429, &format!("HTTP {status} {text}")));
    }
    if !live() {
        return Ok(false);
    }
    let appending = status == 206; // else the Range was ignored: write from zero
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(appending)
        .truncate(!appending)
        .open(path)
        .map_err(|e| broken(false, &e))?;
    let mut reader = std::io::BufReader::new(res.into_body().into_reader());
    let mut buf = vec![0u8; 1 << 18];
    let mut written = if appending { start } else { 0 };
    let mut last_t = Instant::now();
    let mut last_w = written;
    let mut rate = 0.0f64;
    loop {
        let n = reader.read(&mut buf).map_err(|e| broken(true, &e))?;
        // Asked after the wait: the next run may have the file by now.
        if !live() {
            return Ok(false); // cancelled: the file stays, the next run resumes it
        }
        if n == 0 {
            break;
        }
        std::io::Write::write_all(&mut file, &buf[..n]).map_err(|e| broken(false, &e))?;
        written += n as u64;
        let now = Instant::now();
        if now.duration_since(last_t).as_millis() >= 400 {
            // Smoothed: one slow tick does not swing the time left.
            let tick = (written - last_w) as f64 / now.duration_since(last_t).as_secs_f64().max(0.001);
            rate = if rate == 0.0 { tick } else { 0.7 * rate + 0.3 * tick };
            last_t = now;
            last_w = written;
            _ = h.dl_tick(a.name.to_string(), base_done + written, rate);
        }
    }
    std::io::Write::flush(&mut file).map_err(|e| broken(false, &e))?;
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    if size != a.bytes {
        return Err(broken(size < a.bytes, &format!("{size} bytes on disk, {} expected", a.bytes)));
    }
    _ = h.dl_tick(a.name.to_string(), base_done + a.bytes, rate);
    Ok(true)
}

/// The whole plan, in order: fetch what is missing, and report it for
/// hashing. A broken connection is tried again, each time after a longer
/// wait: for minutes once anything has arrived, a few seconds when nothing
/// ever did. Cancelling leaves the partial file: the next run picks up
/// where this one stopped. Nothing that is there is written over. Blocking.
fn run_plan(cfg: &EngineCfg, epoch: u64, h: &aio::Handle<Chat>) -> Result<PlanDone, String> {
    let http = aio::ureq::Agent::config_builder()
        .timeout_global(None)
        .timeout_per_read(Some(Duration::from_secs(120)))
        .http_status_as_error(false)
        .build();
    let agent = aio::capabilities::agent("qwen-fitq", http);
    let mut done_bytes = 0u64;
    let mut fresh: Vec<Fresh> = vec![];
    let (mut fetching, mut arrived) = (false, false);
    let live = || PREP_GEN.load(Ordering::Relaxed) == epoch;
    let len = |p: &std::path::Path| std::fs::metadata(p).map_or(0, |m| m.len());
    // The user's own pack is taken as it stands: it must be there, and
    // only the drafter is the plan's to fetch.
    if cfg.own_pack && pack_file(std::path::Path::new(&cfg.model)).is_none() {
        let model_dir = &cfg.model;
        return Err(format!("no .fitq pack in {model_dir} (QWEN_FITQ_MODEL_DIR): name a folder with one, or unset it for the official pack"));
    }
    for a in &plan() {
        if !live() {
            return Ok(PlanDone::Cancelled);
        }
        if !cfg.lacks(a) {
            done_bytes += a.bytes;
            continue;
        }
        let path = cfg.file(a);
        if path.exists() {
            return Err(format!("{} is another file than the one to download: move it away, then press Start", path.display()));
        }
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        let part = part_of(&path);
        if len(&part) > a.bytes {
            let _ = std::fs::remove_file(&part); // larger than the pin: not this file
        }
        if !fetching {
            fetching = true;
            _ = h.prepare_fetching();
        }
        let mut tries = 0;
        while len(&part) != a.bytes {
            let before = len(&part);
            match fetch_one(&agent, a, &part, done_bytes, epoch, h) {
                Ok(true) => arrived = true,
                Ok(false) => return Ok(PlanDone::Cancelled),
                Err(e) => {
                    if len(&part) > before {
                        (tries, arrived) = (0, true); // it moved: 40 GB survive any number of blips
                    }
                    tries += 1;
                    if !e.again || tries >= if arrived || before > 0 { 12 } else { 3 } {
                        return Err(e.why);
                    }
                    // 2, 4, 8… seconds, a minute at most; a cancel is heard at once.
                    for _ in 0..4 * (1u64 << tries).min(60) {
                        if !live() {
                            return Ok(PlanDone::Cancelled);
                        }
                        std::thread::sleep(Duration::from_millis(250));
                    }
                }
            }
        }
        done_bytes += a.bytes;
        fresh.push(Fresh { name: a.name, sha: a.sha, path, program: a.to == Place::Engine });
    }
    Ok(PlanDone::Complete(fresh))
}

/// Hashes what was downloaded, as it reads it back, and puts each file
/// where it belongs once it is proved. A mismatch removes it: the retry
/// downloads it again from nothing. False when `live` ended it.
fn verify_fresh(fresh: &[Fresh], live: impl Fn() -> bool, tick: impl Fn(u8)) -> Result<bool, String> {
    use std::io::Write;
    use std::os::unix::fs::PermissionsExt;
    let total: u64 = fresh.iter().map(|f| std::fs::metadata(part_of(&f.path)).map_or(0, |m| m.len())).sum();
    let (mut read, mut shown) = (0u64, 0u8);
    let mut buf = vec![0u8; 1 << 20];
    for Fresh { name, sha, path, program } in fresh {
        let (part, broken) = (part_of(path), |e: std::io::Error| format!("{name}: {e}"));
        let mut file = std::fs::File::open(&part).map_err(broken)?;
        let mut hasher = aio::sha256::Sha256::new();
        loop {
            let n = file.read(&mut buf).map_err(broken)?;
            if !live() {
                return Ok(false);
            }
            if n == 0 {
                break;
            }
            hasher.write_all(&buf[..n]).map_err(broken)?;
            read += n as u64;
            // The bar moves a percent at a time: a hundred ticks, not forty thousand.
            let pct = (read * 100 / total.max(1)).min(100) as u8;
            if pct != shown {
                shown = pct;
                tick(pct);
            }
        }
        if aio::sha256::hex(&hasher.finalize()) != *sha {
            let _ = std::fs::remove_file(&part);
            return Err(format!(
                "{name} failed its SHA-256 check — the file was removed; press Start to download it again"
            ));
        }
        if *program {
            std::fs::set_permissions(&part, std::fs::Permissions::from_mode(0o755)).map_err(broken)?;
        }
        std::fs::rename(&part, path).map_err(broken)?;
    }
    Ok(true)
}

#[aio::methods]
impl Chat {
    /// Every keystroke: the draft, coalesced.
    pub fn type_draft(&mut self, text: String) {
        self.draft = text;
    }

    /// Sends the draft: its text becomes the last user message, an empty
    /// assistant message follows, and the `chat` effect streams into it.
    pub fn send(&mut self, cx: &Cx) -> aio::Result {
        aio::ensure!(!self.busy, "already generating");
        aio::ensure!(self.engine == READY, "the engine is not ready");
        let text = self.draft.trim().to_string();
        aio::ensure!(!text.is_empty(), "type a message first");
        self.draft = String::new();
        self.messages.push(Message::user(text));
        self.messages.push(Message::assistant(String::new()));
        self.busy = true;
        self.error = None;
        self.sent_at = cx.now();
        let history = fitting(recent(&self.messages[..self.messages.len() - 1]), self.max_tokens).to_vec();
        let reasoning = self.reasoning.clone();
        let max_tokens = self.max_tokens;
        let epoch = STREAM_GEN.fetch_add(1, Ordering::Relaxed) + 1;
        let cfg = self.cfg();
        cx.run(Effect::new("chat", move |h: Handle<Chat>| async move {
            let body = chat_request(&cfg, &history, &reasoning, max_tokens);
            let url = format!("{}/v1/chat/completions", cfg.base());
            let h2 = h.clone();
            let streamed = aio::rt().spawn_blocking(move || stream_chat(&body, &url, &h2, epoch)).await;
            match streamed {
                Ok(Ok(tokens)) => _ = h.finished(tokens),
                Ok(Err(msg)) => _ = h.chat_failed(msg),
                Err(e) => _ = h.chat_failed(format!("{e}")),
            }
        }));
        Ok(())
    }

    /// One batch of the reply's reasoning, as it streams in. The first
    /// token of either channel stamps the first-token time — and only
    /// the first: a later channel never overwrites it.
    pub fn delta_thinking(&mut self, cx: &Cx, text: String) {
        if self.busy && let Some(last) = self.messages.last_mut() {
            if last.thinking.is_empty() && last.text.is_empty() && !text.is_empty() {
                self.last_ttft_ms = cx.now().saturating_sub(self.sent_at).max(0) as u64;
            }
            last.thinking.push_str(&text);
        }
    }

    /// One batch of the reply's answer, as it streams in.
    pub fn delta(&mut self, cx: &Cx, text: String) {
        if self.busy && let Some(last) = self.messages.last_mut() {
            if last.text.is_empty() && last.thinking.is_empty() && !text.is_empty() {
                self.last_ttft_ms = cx.now().saturating_sub(self.sent_at).max(0) as u64;
            }
            last.text.push_str(&text);
        }
    }

    /// The reply ended: its token count and wall time become the speed,
    /// and the speed joins the chart's history.
    pub fn finished(&mut self, cx: &Cx, tokens: u64) {
        self.busy = false;
        self.last_tokens = tokens;
        self.last_ms = cx.now().saturating_sub(self.sent_at).max(1) as u64;
        let tps = speed(tokens, self.last_ms, self.last_ttft_ms);
        push_speed(&mut self.speeds, tps);
        // The reply keeps its own numbers: each answer says what it cost.
        if let Some(last) = self.messages.last_mut().filter(|m| m.role == "assistant") {
            (last.tokens, last.ms, last.tps) = (tokens, self.last_ms, tps);
        }
    }

    /// The stream broke: what the window shows, the partial reply stays.
    /// A reply that never began leaves no empty turn behind: the question
    /// returns to the composer, ready to send again.
    pub fn chat_failed(&mut self, msg: String) {
        let unanswered = self.busy
            && self.messages.last().is_some_and(|m| m.role == "assistant" && m.text.is_empty() && m.thinking.is_empty());
        self.busy = false;
        self.error = Some(msg);
        if unanswered {
            self.messages.pop();
            if let Some(asked) = self.messages.pop() {
                self.draft = if self.draft.is_empty() { asked.text } else { format!("{}\n{}", asked.text, self.draft) };
            }
        }
    }

    /// Cuts the reply: the effect's drop closes the stream with it, and
    /// the generation lets the reading thread go at once.
    pub fn stop(&mut self, cx: &Cx) {
        cx.abort("chat");
        STREAM_GEN.fetch_add(1, Ordering::Relaxed);
        self.busy = false;
        if let Some(last) = self.messages.last_mut()
            && last.role == "assistant" && last.text.is_empty() {
                last.text = "(stopped)".into();
            }
    }

    /// Dark or light from now on, whatever the system's.
    pub fn set_dark(&mut self, dark: bool) {
        self.dark = Some(dark);
    }

    /// Shows the engine's log, or hides it.
    pub fn toggle_log(&mut self) {
        self.show_log = !self.show_log;
    }

    /// Forgets the conversation.
    pub fn clear(&mut self) -> aio::Result {
        aio::ensure!(!self.busy, "wait for the reply, or stop it");
        self.messages = vec![];
        self.speeds = vec![];
        self.error = None;
        Ok(())
    }

    /// At boot: what was saved mid-reply or mid-engine cannot have
    /// survived the restart — the window starts quiet, the talk stays.
    /// Then the machine is asked for its GPUs, and the model plan and
    /// engine prepare themselves: out of the box, no pressing needed.
    #[on_start]
    pub fn wake(&mut self, cx: &Cx) {
        self.busy = false;
        self.engine = STOPPED.into();
        self.engine_log = vec![];
        self.error = None;
        self.dl = DL_IDLE.into();
        self.dl_item = String::new();
        self.dl_got = 0;
        self.dl_rate = 0.0;
        self.preparing = false;
        self.max_tokens = self.max_tokens.min(MAX_ANSWER); // an older version allowed more
        self.setup = String::new();
        self.search_at = String::new();
        self.idle();
        let _ = cx.after("boot-check", 400, "boot_check", ());
    }

    /// At shutdown: the effects drop with the app, and with them the
    /// engine's whole tree and the download's file. Asked for here so it
    /// happens at once, and the generations let the threads go with it.
    #[on_stop]
    pub fn halt(&mut self, cx: &Cx) {
        cx.abort("chat");
        cx.abort("prepare");
        STREAM_GEN.fetch_add(1, Ordering::Relaxed);
        PREP_GEN.fetch_add(1, Ordering::Relaxed);
    }

    /// Where everything is: the environment, the search's finds, the defaults.
    fn cfg(&self) -> EngineCfg {
        EngineCfg::of(&self.model_dir, self.model_own)
    }

    /// The boot's look, one beat after the window settles, and the Start
    /// button's: is the model in place, and the engine? Then
    /// `boot_checked` goes on, or asks.
    pub fn boot_check(&mut self, cx: &Cx) {
        let (cfg, known) = (self.cfg(), self.found.clone());
        cx.run(Effect::new("boot", move |h: Handle<Chat>| async move {
            let ((model, engine, need, free), gpus, packs) = aio::rt()
                .spawn_blocking(move || (in_place(&cfg), query_gpus(), local_packs(&packs_home(), &known)))
                .await
                .unwrap_or_default();
            _ = h.gpus_found(gpus);
            _ = h.packs_listed(packs);
            _ = h.boot_checked(model, engine, need, free);
        }));
    }

    /// What the look found. Everything in place (or a download the person
    /// already allowed): the engine prepares itself, no pressing needed.
    /// Else the window asks: search this computer, or download.
    pub fn boot_checked(&mut self, cx: &Cx, has_model: bool, has_engine: bool, dl_need: u64, disk_free: u64) {
        (self.has_model, self.has_engine, self.dl_need, self.disk_free) = (has_model, has_engine, dl_need, disk_free);
        // What is on its way (the download allowed) is as good as there.
        if self.dl_allowed || (has_model && has_engine) {
            self.setup = String::new();
            self.boot_prepare(cx);
        } else {
            self.setup = SETUP_ASK.into();
        }
    }

    /// The person allowed the search: this computer is walked for FITQ
    /// packs, by file name and size. Nothing leaves it.
    pub fn search(&mut self, cx: &Cx) -> aio::Result {
        aio::ensure!(self.setup != SETUP_SEARCHING, "already searching");
        aio::ensure!(!self.preparing && self.engine != STARTING && self.engine != READY, "the engine is running");
        self.setup = SETUP_SEARCHING.into();
        self.search_at = String::new();
        self.error = None;
        let epoch = SEARCH_GEN.fetch_add(1, Ordering::Relaxed) + 1;
        cx.run(Effect::new("search", move |h: Handle<Chat>| async move {
            let h_at = h.clone();
            let found = aio::rt()
                .spawn_blocking(move || {
                    let said = std::cell::Cell::new(Instant::now());
                    let remote = network_mounts(&std::fs::read_to_string("/proc/mounts").unwrap_or_default());
                    scan(&scan_roots(), &remote, &|dir| {
                        // Where it is, four times a second: the walk is seen moving.
                        if said.get().elapsed() >= Duration::from_millis(250) {
                            said.set(Instant::now());
                            _ = h_at.search_tick(dir.display().to_string());
                        }
                        SEARCH_GEN.load(Ordering::Relaxed) == epoch
                    })
                })
                .await
                .unwrap_or_default();
            if SEARCH_GEN.load(Ordering::Relaxed) == epoch {
                _ = h.search_done(found);
            }
        }));
        Ok(())
    }

    /// The folder the search is in.
    pub fn search_tick(&mut self, at: String) {
        if self.setup == SETUP_SEARCHING {
            self.search_at = at;
        }
    }

    /// Stops the search: the window asks again.
    pub fn cancel_search(&mut self, cx: &Cx) {
        cx.abort("search");
        SEARCH_GEN.fetch_add(1, Ordering::Relaxed);
        if self.setup == SETUP_SEARCHING {
            self.setup = SETUP_ASK.into();
        }
    }

    /// The search's end. One pack found: it is used, after a look at what it
    /// still lacks. Several: the person picks. None: the download is offered.
    pub fn search_done(&mut self, cx: &Cx, packs: Vec<Found>) {
        if self.setup != SETUP_SEARCHING {
            return;
        }
        self.search_at = String::new();
        self.found = packs;
        self.setup = if self.found.len() > 1 { SETUP_PICK } else { SETUP_MISSING }.into();
        if self.found.len() == 1 {
            self.take(0);
            self.setup = String::new();
            self.boot_check(cx);
        }
    }

    /// The pack at `i` of the finds becomes the model.
    fn take(&mut self, i: usize) {
        let pack = &self.found[i];
        (self.model_dir, self.model_own, self.has_model) = (pack.dir.clone(), !pack.official, true);
    }

    /// The person picked one of the found packs.
    pub fn use_pack(&mut self, cx: &Cx, dir: String) -> aio::Result {
        let i = self.found.iter().position(|p| p.dir == dir);
        aio::ensure!(i.is_some(), "no such pack");
        self.take(i.unwrap_or_default());
        self.setup = String::new();
        self.boot_check(cx);
        Ok(())
    }

    /// The packs the picker offers, as the boot's look listed them.
    pub fn packs_listed(&mut self, packs: Vec<Found>) {
        if self.setup != SETUP_SEARCHING && self.setup != SETUP_PICK {
            self.found = packs;
        }
    }

    /// The picker's choice: the engine stops, and starts again with that
    /// pack. The pack already in use: nothing happens.
    pub fn pick_model(&mut self, cx: &Cx, dir: String) -> aio::Result {
        aio::ensure!(!self.busy, "wait for the reply, or stop it");
        let i = self.found.iter().position(|p| p.dir == dir);
        aio::ensure!(i.is_some(), "no such pack");
        if self.cfg().model == dir {
            return Ok(());
        }
        self.stop_engine(cx);
        self.take(i.unwrap_or_default());
        self.setup = String::new();
        self.error = None;
        self.boot_check(cx);
        Ok(())
    }

    /// The person allowed the download: it begins, and later launches go
    /// on with it without asking.
    pub fn allow_download(&mut self, cx: &Cx) -> aio::Result {
        aio::ensure!(!self.preparing, "already preparing");
        self.dl_allowed = true;
        self.setup = String::new();
        self.boot_prepare(cx);
        Ok(())
    }

    /// The GPUs first, then the prepare — the engine starts on
    /// the card that is freest now, not the one that was at boot.
    pub fn boot_prepare(&mut self, cx: &Cx) {
        cx.run(Effect::new("gpus", move |h: Handle<Chat>| async move {
            engine_gone(ENGINE_PID.load(Ordering::Relaxed)).await;
            let list = aio::rt().spawn_blocking(query_gpus).await.unwrap_or_default();
            _ = h.gpus_found(list);
            _ = h.start_prepare();
        }));
    }

    /// The GPUs, fresh from nvidia-smi: the picker's options.
    pub fn refresh_gpus(&mut self, cx: &Cx) -> aio::Result {
        cx.run(Effect::new("gpus", move |h: Handle<Chat>| async move {
            let list = aio::rt().spawn_blocking(query_gpus).await.unwrap_or_default();
            _ = h.gpus_found(list);
        }));
        Ok(())
    }

    /// What nvidia-smi said: the picker's options. The person's pick is
    /// kept while it exists; with no pick yet, the best card is taken
    /// (`card_rank`): one without the desktop, when it has the room.
    pub fn gpus_found(&mut self, list: Vec<Gpu>) {
        if list.is_empty() {
            return;
        }
        self.gpus = list;
        let running = self.preparing || self.engine == STARTING || self.engine == READY;
        let gone = !self.gpus.iter().any(|g| g.index.to_string() == self.gpu);
        if gone || (!self.gpu_picked && !running) {
            // max_by_key keeps the last of equals: reversed, the lowest index wins a tie.
            if let Some(g) = self.gpus.iter().rev().max_by_key(|g| card_rank(g)) {
                self.gpu = g.index.to_string();
            }
        }
    }

    /// The picker: which GPU the engine runs on. Locked while it runs.
    pub fn pick_gpu(&mut self, index: String) -> aio::Result {
        aio::ensure!(
            !self.preparing && self.engine != STARTING && self.engine != READY,
            "the engine is running — stop it first"
        );
        aio::ensure!(
            self.gpus.is_empty() || self.gpus.iter().any(|g| g.index.to_string() == index),
            "no such GPU"
        );
        self.gpu = index;
        self.gpu_picked = true;
        Ok(())
    }

    /// The picker: how deeply the model thinks before answering — the
    /// Qwen4 template's four efforts. Free at any moment: a reply in
    /// flight keeps the level it was sent with, the next one takes the
    /// new one. The engine never needs a restart.
    pub fn pick_reasoning(&mut self, level: String) -> aio::Result {
        aio::ensure!(
            ["off", "low", "high", "xhigh"].contains(&level.as_str()),
            "no such reasoning level"
        );
        self.reasoning = level;
        Ok(())
    }

    /// The answer budget's setter: what is typed clamps into the sane range
    /// — half the engine's window above, the talk needs the rest, and a floor keeps a stray
    /// zero from starving every reply. Garbage changes nothing.
    pub fn set_max_tokens(&mut self, value: String) {
        if let Ok(n) = value.trim().parse::<u32>() {
            self.max_tokens = n.clamp(256, MAX_ANSWER);
        }
    }

    /// Starts the prepare flow: the model plan (download what is missing,
    /// hash what was downloaded), then the engine on the picked GPU.
    pub fn start_prepare(&mut self, cx: &Cx) -> aio::Result {
        aio::ensure!(!self.preparing, "already preparing");
        aio::ensure!(self.engine != READY, "the engine is already ready");
        aio::ensure!(self.engine != STARTING, "the engine is starting");
        PREP_GEN.fetch_add(1, Ordering::Relaxed); // any lingering downloader lets go
        let epoch = PREP_GEN.load(Ordering::Relaxed);
        let gpu = self.gpu.clone();
        self.preparing = true;
        self.error = None;
        let cfg = self.cfg();
        cx.run(Effect::new("prepare", move |h: Handle<Chat>| async move {
            // A beat for a cancelled downloader to let go of its file.
            aio::time::sleep(Duration::from_millis(120)).await;
            engine_gone(ENGINE_PID.load(Ordering::Relaxed)).await;
            let (want, h_dl) = (cfg.clone(), h.clone());
            let planned = aio::rt().spawn_blocking(move || run_plan(&want, epoch, &h_dl)).await;
            let fresh = match planned {
                Ok(Ok(PlanDone::Complete(f))) => f,
                Ok(Ok(PlanDone::Cancelled)) => {
                    _ = h.prepare_paused();
                    return;
                }
                Ok(Err(msg)) => {
                    _ = h.prepare_failed(msg);
                    return;
                }
                Err(e) => {
                    _ = h.prepare_failed(format!("{e}"));
                    return;
                }
            };
            if !fresh.is_empty() {
                let names = if let [one] = &fresh[..] { one.name.to_string() } else { format!("{} files", fresh.len()) };
                _ = h.prepare_verifying(names);
                let h_v = h.clone();
                let live = move || PREP_GEN.load(Ordering::Relaxed) == epoch;
                let hashed =
                    aio::rt().spawn_blocking(move || verify_fresh(&fresh, live, |pct| _ = h_v.verify_tick(pct))).await;
                match hashed {
                    Ok(Ok(true)) => {}
                    Ok(Ok(false)) => {
                        _ = h.prepare_paused();
                        return;
                    }
                    Ok(Err(msg)) => {
                        _ = h.prepare_failed(msg);
                        return;
                    }
                    Err(e) => {
                        _ = h.prepare_failed(format!("{e}"));
                        return;
                    }
                }
            }
            _ = h.model_present();
            // ---- the engine, on the GPU the window picked ----
            if !std::path::Path::new(&cfg.bin).is_file() {
                _ = h.engine_failed(engine_missing_text(&cfg.bin));
                return;
            }
            // The bar's clock: wall-clock ms now — an effect has no `Cx`,
            // and the cell wants a time that means the same everywhere.
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_millis() as i64);
            _ = h.engine_starting(now);
            // The model file into the page cache first, when the machine
            // has the RAM to hold it beside the engine: the load that
            // follows reads memory, not disk.
            let folder = std::path::PathBuf::from(&cfg.model);
            let (meminfo, weights) = aio::rt()
                .spawn_blocking(move || {
                    (
                        std::fs::read_to_string("/proc/meminfo").unwrap_or_default(),
                        pack_file(&folder).and_then(|p| Some((std::fs::metadata(&p).ok()?.len() >> 30, p))),
                    )
                })
                .await
                .unwrap_or_default();
            let (file_gib, weights) = weights.unwrap_or_default();
            if meminfo_gib(&meminfo, "MemAvailable:").is_some_and(|free| free >= file_gib + WARM_SPARE_GIB) {
                let h_warm = h.clone();
                _ = aio::rt().spawn_blocking(move || warm_file(&weights, epoch, &h_warm)).await;
                _ = h.load_tick("Starting the engine".to_string(), 0);
            }
            // How the model is held: all on the card when it has the room,
            // else hybrid — the plans in order, each tried until one serves.
            let ram_gib = meminfo_gib(&meminfo, "MemTotal:").unwrap_or(u64::MAX);
            let list = aio::rt().spawn_blocking(query_gpus).await.unwrap_or_default();
            if let Some(why) = no_card_text(&list) {
                _ = h.engine_failed(why);
                return;
            }
            let plans = attempts(&list, &gpu, ram_gib);
            _ = h.gpus_found(list);
            // Hybrid reads the recipe's expert ranking from a file: the
            // app carries it, and lays it down beside its cache.
            let profile = aio::paths::app_dirs().map(|d| d.cache.join("qwen4exp-40x256.prof")).unwrap_or_default();
            if plans.iter().any(|(_, p)| p.lines > 0) {
                let to = profile.clone();
                let wrote = aio::rt()
                    .spawn_blocking(move || {
                        if let Some(dir) = to.parent() {
                            std::fs::create_dir_all(dir)?;
                        }
                        std::fs::write(&to, EXPERT_PROFILE)
                    })
                    .await;
                if !matches!(wrote, Ok(Ok(()))) {
                    _ = h.engine_failed(format!("could not write the hybrid profile to {}", profile.display()));
                    return;
                }
            }
            // The recipe launcher's rule: under 48 GiB of RAM the ~20.8 GB
            // n-gram table stays in the page cache, not in anonymous
            // memory — a 32 GB host loads instead of being OOM-killed. A
            // value the user set themselves wins. Hybrid always maps it.
            let low_ram = ram_gib < 48 && std::env::var_os("TF_FLASHNEXT_PLE_HOLD").is_none();
            let url = format!("{}/health", cfg.base());
            // Another program on the port would answer the health probe in
            // the engine's place: the window would say ready over a model
            // still loading. Refused here, by name.
            let (host, port) = (cfg.host.clone(), cfg.port);
            if !aio::rt().spawn_blocking(move || port_free(&host, port)).await.unwrap_or(true) {
                _ = h.engine_failed(format!(
                    "port {port} is in use by another program — close it, or set QWEN_FITQ_PORT to a free port"
                ));
                return;
            }
            for (n, (gpu, plan)) in plans.iter().enumerate() {
                _ = h.engine_trying(plan.mode.to_string(), gpu.clone());
                let starting = Arc::new(AtomicBool::new(true));
                let no_room = Arc::new(AtomicBool::new(false));
                let (h_log, quiet, full) = (h.clone(), starting.clone(), no_room.clone());
                // The reply's answer quota (each request's max_tokens) is kept
                // aside: reasoning gets its own, larger room on top of it,
                // clamped by the window — a deep think can never starve the
                // answer to nothing, and a loop cannot run forever.
                let mut cmd = aio::process::Command::new(&cfg.bin)
                    .args([
                        "serve",
                        cfg.model.as_str(),
                        "--backend",
                        "cuda",
                        "--drafter",
                        cfg.drafter.as_str(),
                        "--context",
                        &CONTEXT.to_string(),
                        "--parallel",
                        "1",
                        "--kv-cache",
                        "fp8",
                        "--thinking-reserve",
                        "16384",
                        "--no-update-check",
                        "--host",
                        cfg.host.as_str(),
                        "--port",
                        &cfg.port.to_string(),
                    ])
                    .env("TF_DFLASH2_SUFFIX", "1")
                    .env("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
                    .env("CUDA_VISIBLE_DEVICES", gpu.as_str());
                if plan.lines > 0 {
                    // The recipe's cold-expert offload, as its 4.00 bpw
                    // preset sets it: the experts used most stay on the
                    // card, the rest are served from pinned host memory.
                    cmd = cmd
                        .env("TF_FITQ_EXPERT_OFFLOAD", "1")
                        .env("TF_FITQ_EXPERT_LINES", plan.lines.to_string())
                        .env("TF_FITQ_EXPERT_PROFILE", &profile)
                        .env("TF_FLASHNEXT_CHUNK", "512")
                        .env("TF_FLASHNEXT_PLE_HOLD", "mapped")
                        .env("TENSORFOLD_MEMORY_RESERVE_GIB", "0.75");
                } else if low_ram {
                    cmd = cmd.env("TF_FLASHNEXT_PLE_HOLD", "mapped");
                }
                let cmd = cmd.on_line(move |l, _| {
                    if no_room_line(l) {
                        full.store(true, Ordering::Relaxed);
                    }
                    if quiet.load(Ordering::Relaxed) {
                        _ = h_log.engine_line(l.to_string());
                    }
                });
                let mut child = match cmd.spawn() {
                    Ok(child) => child,
                    Err(e) => {
                        _ = h.engine_failed(format!("could not start the engine: {e}"));
                        return;
                    }
                };
                let pid = child.id();
                ENGINE_PID.store(pid, Ordering::Relaxed);
                // Up to 20 minutes: a 40 GB pack loads from disk into
                // VRAM. An engine that dies early says why in its log
                // lines (the window keeps the last ones), and Stop
                // works at any moment — the wait is never a trap.
                let mut ready = false;
                let mut died: Option<String> = None;
                for _ in 0..600 {
                    // One tick: the engine's exit races the clock. An
                    // engine that dies early says why in its log lines —
                    // the window learns in seconds, it does not stare at
                    // "starting" for the whole 20 minutes. aio's wait is
                    // re-askable: a cut-short tick leaves its reaper
                    // running, and the next tick picks the same wait up.
                    match aio::time::timeout(Duration::from_secs(2), child.wait()).await {
                        Ok(Ok(status)) => {
                            died = Some(format!("engine exited: {status} — see the engine log"));
                            break;
                        }
                        Ok(Err(e)) => {
                            died = Some(format!("engine could not be waited on: {e}"));
                            break;
                        }
                        Err(_) => {}
                    }
                    if let Ok(Some((vram, ram))) = aio::rt().spawn_blocking(move || engine_usage(pid)).await {
                        _ = h.engine_usage(vram, ram);
                    }
                    if let Ok(body) = aio::fetch(&url).await
                        && health_ok(&body) {
                            ready = true;
                            break;
                        }
                }
                starting.store(false, Ordering::Relaxed);
                if let Some(why) = died {
                    // No room this way: the next plan holds less on the card.
                    if no_room.load(Ordering::Relaxed) && n + 1 < plans.len() {
                        continue;
                    }
                    _ = h.engine_exited(why);
                    return;
                }
                if !ready {
                    _ = h.engine_failed("no healthy server within 20 min — see the engine log".to_string());
                    return;
                }
                _ = h.engine_ready();
                // Held from here on: the effect lives while the engine
                // does, reading what it uses every few seconds. A stop (or
                // the app's end) drops it, and its tree with it — never a
                // process match.
                loop {
                    match aio::time::timeout(Duration::from_secs(5), child.wait()).await {
                        Ok(Ok(status)) => _ = h.engine_exited(format!("engine exited: {status}")),
                        Ok(Err(e)) => _ = h.engine_exited(format!("engine could not be waited on: {e}")),
                        Err(_) => {
                            if let Ok(Some((vram, ram))) = aio::rt().spawn_blocking(move || engine_usage(pid)).await {
                                _ = h.engine_usage(vram, ram);
                            }
                            // The cards too: the picker's free memory stays
                            // true, and a card that empties is noticed.
                            if let Ok(list) = aio::rt().spawn_blocking(query_gpus).await {
                                _ = h.gpus_found(list);
                            }
                            continue;
                        }
                    }
                    return;
                }
            }
        }));
        Ok(())
    }

    /// Cuts the download: the partial file stays, and Resume (or the next
    /// launch) picks up where it stopped.
    pub fn cancel_download(&mut self, cx: &Cx) {
        cx.abort("prepare");
        PREP_GEN.fetch_add(1, Ordering::Relaxed);
        self.preparing = false;
        if self.dl == DL_FETCHING || self.dl == DL_VERIFYING {
            self.dl = DL_PAUSED.into();
        }
    }

    /// The hybrid engine restarts where the whole model fits: stopped, then
    /// started on the card that is freest now.
    pub fn switch_faster(&mut self, cx: &Cx) -> aio::Result {
        aio::ensure!(!self.busy, "wait for the reply, or stop it");
        aio::ensure!(faster_card(&self.mode, &self.gpus).is_some(), "no card has room for the whole model");
        self.stop_engine(cx);
        self.gpu_picked = false;
        self.boot_prepare(cx);
        Ok(())
    }

    /// Stops the engine: the prepare effect's drop kills its whole tree.
    pub fn stop_engine(&mut self, cx: &Cx) {
        if self.busy {
            self.stop(cx); // a reply in flight ends with its engine, not as an error
        }
        cx.abort("prepare");
        PREP_GEN.fetch_add(1, Ordering::Relaxed);
        if self.engine != STOPPED {
            self.engine = STOPPED.into();
            self.engine_log = vec![];
            self.load_phase = String::new();
            self.load_pct = 0;
        }
        self.idle();
        self.preparing = false;
    }

    /// The plan's download has begun: the card shows it.
    pub fn prepare_fetching(&mut self) {
        self.dl = DL_FETCHING.into();
        self.preparing = true;
    }

    /// Download ticks, ~2 per second: which file, how far, how fast.
    pub fn dl_tick(&mut self, item: String, got: u64, rate: f64) {
        if self.dl == DL_FETCHING {
            self.dl_item = item;
            self.dl_got = got;
            self.dl_rate = rate;
        }
    }

    /// The hash pass: the card says what it is proving.
    pub fn prepare_verifying(&mut self, item: String) {
        self.dl = DL_VERIFYING.into();
        self.dl_item = item;
        self.dl_rate = 0.0;
        self.verify_pct = 0;
    }

    /// The hash pass read this far.
    pub fn verify_tick(&mut self, pct: u8) {
        if self.dl == DL_VERIFYING {
            self.verify_pct = pct.min(100);
        }
    }

    /// The user cut the download: it waits for Resume.
    pub fn prepare_paused(&mut self) {
        if self.preparing {
            self.dl = DL_PAUSED.into();
            self.preparing = false;
        }
    }

    /// The plan broke: the window says why, and Start tries again.
    pub fn prepare_failed(&mut self, msg: String) {
        self.dl = DL_IDLE.into();
        self.preparing = false;
        self.error = Some(msg);
    }

    /// Every file is in place: the engine may start.
    pub fn model_present(&mut self) {
        self.dl = DL_IDLE.into();
        self.dl_item = String::new();
        self.dl_rate = 0.0;
        self.dl_allowed = false; // the yes was to this download, not to every later one
        self.preparing = false;
    }

    pub fn engine_line(&mut self, line: String) {
        if self.engine != STARTING {
            return;
        }
        // The bar reads the log's phases: whatever the line says about
        // the load moves the phase, and the percent only ever grows —
        // the log's phases overlap, and the bar never walks backwards.
        if let Some((phase, pct)) = load_step(&line) {
            self.load_phase = phase;
            self.load_pct = self.load_pct.max(pct);
        }
        self.engine_log.push(line);
        let n = self.engine_log.len();
        if n > 6 {
            self.engine_log.drain(..n - 6);
        }
    }

    /// The engine begins: the bar starts from this instant. `started_at`
    /// is wall-clock ms — the effect's own clock; a method never touches
    /// the world, and the cell wants a time that means the same anywhere.
    pub fn engine_starting(&mut self, started_at: i64) {
        self.engine = STARTING.into();
        self.engine_log = vec![];
        self.error = None;
        self.load_phase = "Starting the engine".into();
        self.load_pct = 0;
        self.load_started = started_at;
    }

    /// One plan's try begins: its mode and its card show, and the bar and
    /// the log start over — a plan before it that found no room left its lines.
    pub fn engine_trying(&mut self, mode: String, gpu: String) {
        if self.engine == STARTING {
            // A card other than the pick: the pick had no room. The picker
            // shows where the engine really runs, and the next start
            // chooses the freest card again.
            if gpu != self.gpu {
                self.gpu = gpu;
                self.gpu_picked = false;
            }
            self.mode = mode;
            self.engine_log = vec![];
            self.load_phase = "Starting the engine".into();
            self.load_pct = 0;
        }
    }

    /// What the engine holds, as the effect just read it.
    pub fn engine_usage(&mut self, vram_mib: u64, ram_mib: u64) {
        if self.engine == STARTING || self.engine == READY {
            self.vram_mib = vram_mib;
            self.ram_mib = ram_mib;
        }
    }

    /// No engine, no mode and nothing held.
    fn idle(&mut self) {
        self.mode = String::new();
        self.vram_mib = 0;
        self.ram_mib = 0;
    }

    /// The read-ahead's progress: the bar's phase and percent, set as they are.
    pub fn load_tick(&mut self, phase: String, pct: u8) {
        if self.engine == STARTING {
            self.load_phase = phase;
            self.load_pct = pct.min(100);
        }
    }

    pub fn engine_ready(&mut self) {
        self.engine = READY.into();
        self.load_pct = 100;
    }

    pub fn engine_failed(&mut self, msg: String) {
        self.engine = FAILED.into();
        self.preparing = false;
        self.idle();
        self.error = Some(msg);
    }

    /// The engine left. When its log says the card had no room, the window
    /// says which card and what each has free, not just an exit status.
    pub fn engine_exited(&mut self, msg: String) {
        self.engine = STOPPED.into();
        self.preparing = false;
        self.idle();
        let no_room = self.engine_log.iter().any(|l| no_room_line(l));
        self.error = Some(if no_room { no_room_text(&self.gpus) } else { msg });
    }
}

aio::client!(Chat, chat);

/// The window, top to bottom as a Mac app lays it out: the toolbar (the
/// app, the engine's life, its buttons), the settings bar (GPU, reasoning,
/// answer budget), then two panes — the speed and what the engine is doing
/// on the left, the conversation and the composer on the right — and the
/// status bar with the endpoint.
#[component]
pub fn App() -> View {
    use_live();
    let theme = aio::theme!();
    let dark = part(|c| &c.dark);
    rsx! {
        style { {aio::use_css!(dark.get().map_or_else(aio::ui::scheme, Into::into), &theme; "assets/style.css")} }
        main { class: "app",
            Toolbar {}
            div { class: "settings",
                ModelPicker {}
                GpuPicker {}
                ReasoningPicker {}
                MaxTokensPicker {}
            }
            // Two panes: what the engine is doing and how fast it is on
            // the left, the conversation on the right.
            div { class: "body",
                aside { class: "side", "aria-label": "Engine",
                    SpeedBar {}
                    Usage {}
                    LoadBar {}
                    PrepareCard {}
                    EngineLog {}
                }
                div { class: "column",
                    Setup {}
                    Conversation {}
                    Composer {}
                }
            }
            ApiStrip {}
        }
    }
}

#[component]
fn Toolbar() -> View {
    let engine = part(|c| &c.engine);
    let busy = part(|c| &c.busy);
    let dl = part(|c| &c.dl);
    let preparing = part(|c| &c.preparing);
    // Each condition is a memo read inside its `if` hole, so the button
    // appears when the state changes after mount — not just at mount.
    let starting = memo(move || engine.with(|e| e == STARTING));
    let ready = memo(move || engine.with(|e| e == READY));
    let fetching = memo(move || dl.with(|d| d == DL_FETCHING || d == DL_VERIFYING));
    let setup = part(|c| &c.setup);
    let show_start = memo(move || {
        !starting.get() && !ready.get() && !fetching.get() && !preparing.with(|p| *p) && setup.with(|s| s.is_empty())
    });
    // The official pack by its plain name; the user's own by its folder's.
    let (dir, own) = (part(|c| &c.model_dir), part(|c| &c.model_own));
    let model = memo(move || {
        let cfg = EngineCfg::of(&dir.get(), own.get());
        if cfg.own_pack { format!("{} · your own pack", cfg.model_id) } else { "Qwen4 35B-A3B · FITQ 4.00 bpw · DFlash2".to_string() }
    });
    rsx! {
        header { class: "toolbar",
            div { class: "title",
                h1 { "Qwen FITQ" }
                span { class: "model-note", "data-t": "model-note", "{model.get()}" }
            }
            div { class: "toolbar-actions",
                span { class: "engine-state {engine}", "data-t": "engine", "{engine}" }
                if fetching.get() {
                    Button { "data-t": "dl-cancel", variant: Variant::Ghost, size: Size::Sm,
                        onclick: move |_| _ = act!(cancel_download()), "Cancel" }
                }
                if starting.get() {
                    Button { "data-t": "stop-engine", variant: Variant::Ghost, size: Size::Sm,
                        onclick: move |_| _ = act!(stop_engine()), "Stop" }
                }
                if ready.get() {
                    Button { "data-t": "stop-engine-ready", variant: Variant::Ghost, size: Size::Sm,
                        onclick: move |_| _ = act!(stop_engine()), "Stop Engine" }
                }
                if show_start.get() {
                    Button { "data-t": "start-engine", variant: Variant::Primary, size: Size::Sm,
                        disabled: busy.get(), onclick: move |_| _ = act!(boot_check()), "Start" }
                }
                ThemeToggle {}
            }
        }
    }
}

/// The icon that turns the window dark or light: the side it goes to.
#[component]
fn ThemeToggle() -> View {
    let (chosen, system) = (part(|c| &c.dark), aio::ui::use_dark());
    let dark = memo(move || chosen.get().unwrap_or_else(|| system.get()));
    let to = memo(move || if dark.get() { "Light theme" } else { "Dark theme" });
    rsx! {
        button { class: "aio-plain icon", r#type: "button", "data-t": "theme", "aria-label": "{to}", title: "{to}",
            onclick: move |_| _ = act!(set_dark(!dark.get())), if dark.get() { "☀\u{fe0e}" } else { "☾\u{fe0e}" } }
    }
}

/// MiB the way the window says memory: "15.3 GB".
fn gb_text(mib: u64) -> String {
    format!("{:.1} GB", mib as f64 / 1024.0)
}

/// Where the model lives right now: the mode — GPU-only, or hybrid with
/// part of it in host memory — and what the engine holds of each, so the
/// mode is plain to see, not inferred from the speed.
#[component]
fn Usage() -> View {
    let mode = part(|c| &c.mode);
    let vram = part(|c| &c.vram_mib);
    let ram = part(|c| &c.ram_mib);
    let hybrid = memo(move || mode.with(|m| m == HYBRID));
    let gpus = part(|c| &c.gpus);
    let engine = part(|c| &c.engine);
    let busy = part(|c| &c.busy);
    let faster = memo(move || {
        if engine.with(|e| e == READY) { mode.with(|m| gpus.with(|g| faster_card(m, g))) } else { None }
    });
    rsx! {
        if !mode.with(|m| m.is_empty()) {
            div { class: "usage", "data-t": "usage",
                if let Some(card) = faster.get() {
                    Button { "data-t": "switch-faster", variant: Variant::Ghost, size: Size::Sm, disabled: busy.get(),
                        title: "GPU {card} now has room for the whole model. Restarts the engine there: the fastest mode.",
                        onclick: move |_| _ = act!(switch_faster()), "Switch to GPU-only on GPU {card}" }
                }
                span { class: if hybrid.get() { "mode hybrid" } else { "mode" }, "data-t": "mode",
                    title: if hybrid.get() { "Hybrid: the card holds the experts used most, host memory the rest. Slower than GPU-only." }
                        else { "GPU-only: the whole model is on the card. The fastest mode." },
                    if hybrid.get() { "Hybrid" } else { "GPU-only" } }
                span { "data-t": "vram", "VRAM {gb_text(vram.get())}" }
                span { "data-t": "ram", "RAM {gb_text(ram.get())}" }
            }
        }
    }
}

/// The icon that shows the engine's log, or hides it.
#[component]
fn LogToggle() -> View {
    let shown = part(|c| &c.show_log);
    rsx! {
        button { class: "aio-plain icon log-toggle", r#type: "button", "data-t": "log-toggle", "aria-label": "Engine log",
            "aria-pressed": if shown.get() { "true" } else { "false" },
            title: if shown.get() { "Hide the engine's log" } else { "Show the engine's log" },
            onclick: move |_| _ = act!(toggle_log()), "≡" }
    }
}

/// The engine's own last lines, while it starts and after it failed: what
/// it is doing, or why it stopped, when the person wants to see them. A
/// running engine needs no log. The load card has the icon; with no load
/// (the engine failed) it stands here.
#[component]
fn EngineLog() -> View {
    let engine = part(|c| &c.engine);
    let log = part(|c| &c.engine_log);
    let shown = part(|c| &c.show_log);
    let text = memo(move || if engine.with(|e| e == READY) { String::new() } else { log.with(|l| l.join("\n")) });
    let loading = memo(move || engine.with(|e| e == STARTING));
    rsx! {
        if !text.get().is_empty() && !loading.get() {
            div { class: "log-head", LogToggle {} }
        }
        if !text.get().is_empty() && shown.get() {
            pre { class: "engine-log", "data-t": "engine-log", "{text}" }
        }
    }
}

/// The engine's load, while it comes up: the phase the engine log names,
/// the bar, and a clock that ticks every second — the engine's quiet
/// stretches run to a minute and a half, and a still screen reads as a
/// frozen one.
#[component]
fn LoadBar() -> View {
    let engine = part(|c| &c.engine);
    let phase = part(|c| &c.load_phase);
    let pct = part(|c| &c.load_pct);
    let started = part(|c| &c.load_started);
    let starting = memo(move || engine.with(|e| e == STARTING));
    let beat = signal(|| 0u64);
    use_interval(Duration::from_secs(1), starting, move || beat.set(beat.get() + 1));
    // The clock's hand is the beat: each tick re-reads the wall. A load
    // that never began (0) shows no clock — old state, not a long wait.
    let elapsed = memo(move || {
        let _ = beat.get();
        if !starting.get() || started.get() <= 0 {
            return String::new();
        }
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as i64);
        let secs = ((now - started.get()) / 1000).max(0) as u64;
        format!("{}:{:02} elapsed", secs / 60, secs % 60)
    });
    rsx! {
        if starting.get() {
            section { class: "card load", "data-t": "load",
                div { class: "card-head",
                    strong { "data-t": "load-phase", "{phase.get()}" }
                    span { class: "card-line", "data-t": "load-elapsed", "{elapsed.get()}" }
                    LogToggle {}
                }
                Progress { value: Some(pct.get() as f64), max: 100.0, show_value: true } }
        }
    }
}

#[component]
fn GpuPicker() -> View {
    let gpus = part(|c| &c.gpus);
    let gpu = part(|c| &c.gpu);
    let preparing = part(|c| &c.preparing);
    let engine = part(|c| &c.engine);
    let locked = memo(move || preparing.get() || engine.with(|e| e == STARTING || e == READY));
    let empty = memo(move || gpus.with(|g| g.is_empty()));
    let options = memo(move || {
        gpus.with(|gs| {
            gs.iter()
                .map(|g| Opt { label: gpu_label(g), ..Opt::from(g.index.to_string()) })
                .collect::<Vec<Opt>>()
        })
    });
    rsx! {
        if !empty.get() {
            div { class: "pick gpu-pick",
                label { class: "pick",
                    span { "GPU" }
                    Select { "data-t": "gpu", "aria-label": "GPU", value: gpu.get(), disabled: locked.get(),
                        onchange: move |v| _ = act!(pick_gpu(v)), options: options.get() } }
                Button { "data-t": "gpus-refresh", "aria-label": "Refresh GPUs", title: "Refresh GPUs",
                    variant: Variant::Ghost, size: Size::Sm,
                    onclick: move |_| _ = act!(refresh_gpus()), "↻" }
            }
        }
    }
}

/// A pack as the picker names it: its folder, its size, and whether it is
/// the official one.
fn pack_label(p: &Found) -> String {
    format!("{} · {}{}", folder_name(&p.dir), human_bytes(p.bytes), if p.official { " · official" } else { "" })
}

/// The model picker: the packs on this computer, when there is more than
/// one. A pick restarts the engine with it. A model folder named by
/// QWEN_FITQ_MODEL_DIR wins over any pick, so then there is no picker.
#[component]
fn ModelPicker() -> View {
    let found = part(|c| &c.found);
    let (dir, own) = (part(|c| &c.model_dir), part(|c| &c.model_own));
    let busy = part(|c| &c.busy);
    let setup = part(|c| &c.setup);
    let current = memo(move || EngineCfg::of(&dir.get(), own.get()).model);
    let show = memo(move || {
        found.with(|f| f.len() > 1) && setup.with(|s| s.is_empty()) && std::env::var_os("QWEN_FITQ_MODEL_DIR").is_none()
    });
    let options = memo(move || {
        found.with(|f| f.iter().map(|p| Opt { label: pack_label(p), ..Opt::from(p.dir.clone()) }).collect::<Vec<Opt>>())
    });
    rsx! {
        if show.get() {
            div { class: "pick model-pick",
                label { class: "pick",
                    span { "Model" }
                    Select { "data-t": "model", "aria-label": "Model", value: current.get(), disabled: busy.get(),
                        onchange: move |v| _ = act!(pick_model(v)), options: options.get() } }
            }
        }
    }
}

/// The template's four efforts, in order: the value and what the window calls it.
const LEVELS: [(&str, &str); 4] = [("off", "Off"), ("low", "Low"), ("high", "High"), ("xhigh", "XHigh")];

/// The reasoning picker: how deeply the model thinks before answering, as
/// a segmented control — one Tab stop, the arrows walk and pick. Off is
/// the recipe's default; a level trades answer time for depth.
#[component]
fn ReasoningPicker() -> View {
    let reasoning = part(|c| &c.reasoning);
    rsx! {
        div { class: "pick",
            span { id: "reasoning-label", "Reasoning" }
            div { class: "seg", role: "radiogroup", "aria-labelledby": "reasoning-label", "data-t": "reasoning",
                "data-aio-roving": "horizontal click",
                for (value, label) in LEVELS {
                    button { key: "{value}", class: "aio-plain", r#type: "button", role: "radio",
                        "data-t": "reasoning-{value}",
                        "aria-checked": if reasoning.with(|r| r == value) { "true" } else { "false" },
                        onclick: move |_| _ = act!(pick_reasoning(value.to_string())), "{label}" }
                }
            }
        }
    }
}

/// The answer budget: max_tokens limits the reply's answer — the engine's
/// thinking reserve gives reasoning its own, larger room. Typed numbers
/// clamp into 256..=16384; the field shows what the next reply will use.
#[component]
fn MaxTokensPicker() -> View {
    let max_tokens = part(|c| &c.max_tokens);
    let text = memo(move || max_tokens.get().to_string());
    rsx! {
        label { class: "pick tokens-pick",
            span { "Max tokens" }
            Input { "data-t": "max-tokens", "aria-label": "Max tokens", r#type: "number",
                "min": "256", "max": "16384", "step": "256",
                value: Some(text.get()),
                onchange: move |v| _ = act!(set_max_tokens(v)) } }
    }
}

#[component]
fn SpeedBar() -> View {
    let speeds = part(|c| &c.speeds);
    let busy = part(|c| &c.busy);
    let tokens = part(|c| &c.last_tokens);
    let ms = part(|c| &c.last_ms);
    let ttft = part(|c| &c.last_ttft_ms);
    let last = memo(move || speeds.with(|s| s.last().copied().unwrap_or(0)));
    let best = memo(move || speeds.with(|s| s.iter().copied().max().unwrap_or(0)));
    let avg = memo(move || speeds.with(|s| if s.is_empty() { 0 } else { s.iter().sum::<u64>() / s.len() as u64 }));
    let bars = memo(move || speeds.with(|s| chart_bars(s)));
    let count = memo(move || speeds.with(|s| s.len()));
    // No reply yet: the pane keeps the number's place, with a dash.
    let num = memo(move || if count.get() > 0 { last.get().to_string() } else { "–".to_string() });
    rsx! {
        section { class: "card speedbar", "data-t": "speedbar",
            div { class: "speed-now",
                span { class: "speed-num", "data-t": "speed-num", "{num.get()}" }
                span { class: "speed-unit", "tok/s" }
            }
            if count.get() == 0 {
                div { class: "speed-meta", "data-t": "speed-empty", "The speed of each reply shows here." }
            }
            if count.get() > 0 {
                div { class: "speed-side",
                    div { class: "chart", "data-t": "chart",
                        for (i, (v, style)) in bars.get().into_iter().enumerate() {
                            div { key: "{i}", class: "bar", style: "{style}", title: "{v} tok/s" }
                        } }
                    div { class: "speed-meta", "data-t": "speed-meta",
                        if busy.get() {
                            "Generating… · best {best.get()} · avg {avg.get()}"
                        } else {
                            "best {best.get()} · avg {avg.get()} · last {tokens.get()} tokens in {secs_text(ms.get())} · first token {secs_text(ttft.get())}"
                        } }
                }
            }
        }
    }
}

/// No card here runs the model: said where the download is offered.
#[component]
fn NoCard(text: Option<String>) -> View {
    rsx! {
        if let Some(why) = text {
            Alert { tone: Tone::Error, title: "This computer's card cannot run it", "data-t": "no-card", "{why}" }
        }
    }
}

/// The download has no room: said where it is offered.
#[component]
fn DiskShort(shown: bool) -> View {
    rsx! {
        if shown {
            Alert { tone: Tone::Error, title: "Not enough disk space", "data-t": "disk-short",
                "Free some space, then start the app again." }
        }
    }
}

/// Room kept free beyond the download itself.
const DISK_SPARE: u64 = 2 << 30;

/// The first run: what is missing, and the two ways to get it — a search
/// of this computer the person allows with a press, or the download.
#[component]
fn Setup() -> View {
    let setup = part(|c| &c.setup);
    let has_model = part(|c| &c.has_model);
    let has_engine = part(|c| &c.has_engine);
    let found = part(|c| &c.found);
    let at = part(|c| &c.search_at);
    let need = part(|c| &c.dl_need);
    let free = part(|c| &c.disk_free);
    let (dir, own) = (part(|c| &c.model_dir), part(|c| &c.model_own));
    let target = memo(move || EngineCfg::of(&dir.get(), own.get()).model);
    let engine_at = memo(|| EngineCfg::of("", false).bin);
    let ask = memo(move || setup.with(|s| s == SETUP_ASK));
    let searching = memo(move || setup.with(|s| s == SETUP_SEARCHING));
    let pick = memo(move || setup.with(|s| s == SETUP_PICK));
    let missing = memo(move || setup.with(|s| s == SETUP_MISSING));
    let gpus = part(|c| &c.gpus);
    // Said before 40 GB are fetched for nothing, not after.
    let no_card = memo(move || gpus.with(|g| no_card_text(g)));
    let full = memo(move || need.get() > 0 && free.get() < need.get() + DISK_SPARE);
    let short = memo(move || full.get() || no_card.with(|n| n.is_some()));
    // A folder the environment names is the person's own pack: never downloaded into.
    let can_download = memo(move || need.get() > 0 && (has_model.get() || std::env::var_os("QWEN_FITQ_MODEL_DIR").is_none()));
    let wants = memo(move || match (has_model.get(), has_engine.get()) {
        (false, false) => "It needs the Qwen4 model (about 40 GB) and the engine that runs it. Neither is in its folder yet.",
        (false, true) => "It needs the Qwen4 model (about 40 GB), which is not in its folder yet.",
        _ => "The model is here. Only the engine that runs it is missing.",
    });
    rsx! {
        if ask.get() {
            section { class: "card setup", "data-t": "setup-ask",
                h2 { "Welcome to Qwen FITQ" }
                p { "{wants.get()}" }
                NoCard { text: no_card.get() }
                if !has_model.get() {
                    p { class: "note", "Already on this computer? The search finds it. It looks at file names and sizes in your home folder, /opt and attached drives. Nothing leaves this computer." }
                }
                if has_model.get() && !can_download.get() {
                    p { "data-t": "engine-missing", "{engine_missing_text(&engine_at.get())}" }
                }
                DiskShort { shown: full.get() }
                div { class: "setup-actions",
                    if !has_model.get() {
                        Button { "data-t": "ask-search", variant: Variant::Primary, onclick: move |_| _ = act!(search()), "Search this computer" }
                    }
                    if can_download.get() {
                        Button { "data-t": "ask-download", variant: if has_model.get() { Variant::Primary } else { Variant::Ghost }, disabled: short.get(),
                            onclick: move |_| _ = act!(allow_download()), "Download {human_bytes(need.get())}" }
                    }
                }
            }
        }
        if searching.get() {
            section { class: "card setup", "data-t": "setup-searching",
                Spinner { label: "Searching this computer…" }
                span { class: "card-line path", "data-t": "search-at", "{at.get()}" }
                div { class: "setup-actions",
                    Button { "data-t": "search-cancel", variant: Variant::Ghost, onclick: move |_| _ = act!(cancel_search()), "Cancel" } }
            }
        }
        if pick.get() {
            section { class: "card setup", "data-t": "setup-pick",
                h2 { "Found {found.with(|f| f.len())} models" }
                p { "Pick the one to run." }
                for f in found.get() {
                    div { key: "{f.dir}", class: "found",
                        div { class: "found-name",
                            strong { "{folder_name(&f.dir)}" }
                            span { class: "card-line path",
                                if f.official { "Official pack · {human_bytes(f.bytes)} · {f.dir}" } else { "{human_bytes(f.bytes)} · {f.dir}" } }
                        }
                        Button { "data-t": "use-pack", variant: Variant::Primary, size: Size::Sm,
                            onclick: move |_| _ = act!(use_pack(f.dir.clone())), "Use" }
                    }
                }
            }
        }
        if missing.get() {
            section { class: "card setup", "data-t": "setup-missing",
                if !can_download.get() {
                    h2 { "No model in that folder" }
                    p { "QWEN_FITQ_MODEL_DIR names {target.get()}, and no FITQ pack is there. Name a folder with one, or unset it for the official pack." }
                }
                if can_download.get() {
                    h2 { "No model found on this computer" }
                    p { "Download what is missing: {human_bytes(need.get())}. {human_bytes(free.get())} are free. A download that stops goes on where it was." }
                    NoCard { text: no_card.get() }
                    DiskShort { shown: full.get() }
                }
                div { class: "setup-actions",
                    if can_download.get() {
                        Button { "data-t": "download", variant: Variant::Primary, disabled: short.get(),
                            onclick: move |_| _ = act!(allow_download()), "Download {human_bytes(need.get())}" }
                    }
                    Button { "data-t": "search-again", variant: Variant::Ghost, onclick: move |_| _ = act!(search()), "Search again" }
                }
            }
        }
    }
}

#[component]
fn PrepareCard() -> View {
    let dl = part(|c| &c.dl);
    let item = part(|c| &c.dl_item);
    let got = part(|c| &c.dl_got);
    let rate = part(|c| &c.dl_rate);
    let preparing = part(|c| &c.preparing);
    let verified = part(|c| &c.verify_pct);
    let pct = memo(move || ((got.get() as f64) / (DL_TOTAL as f64) * 100.0).clamp(0.0, 100.0));
    let line = memo(move || progress_line(got.get(), rate.get()));
    // Each branch condition is a memo read inside its `if` hole, so the
    // card appears the moment the plan's life changes after mount.
    let fetching = memo(move || dl.with(|d| d == DL_FETCHING));
    let verifying = memo(move || dl.with(|d| d == DL_VERIFYING));
    let paused = memo(move || dl.with(|d| d == DL_PAUSED));
    let checking = memo(move || preparing.with(|p| *p) && dl.with(|d| d == DL_IDLE));
    rsx! {
        if checking.get() {
            section { class: "card prepare", "data-t": "prepare-checking",
                Spinner { label: "Checking the model files…" } }
        }
        if fetching.get() {
            section { class: "card prepare", "data-t": "prepare",
                div { class: "card-head",
                    strong { "Downloading {item.get()}" }
                    span { class: "card-line", "data-t": "prepare-line", "{line.get()}" }
                }
                Progress { value: Some(pct.get()), max: 100.0, show_value: false } }
        }
        if verifying.get() {
            section { class: "card prepare", "data-t": "prepare-verify",
                div { class: "card-head",
                    strong { "Verifying {item.get()}" }
                    span { class: "card-line", "SHA-256 check" } }
                Progress { value: Some(verified.get() as f64), max: 100.0, show_value: true } }
        }
        if paused.get() {
            section { class: "card prepare paused", "data-t": "prepare-paused",
                span { "Paused at {} — {}", human_bytes(got.get()), pct_text(pct.get()) }
                Button { "data-t": "dl-resume", variant: Variant::Primary, size: Size::Sm,
                    onclick: move |_| _ = act!(boot_check()), "Resume" } }
        }
    }
}

/// A reply's time the way a person reads it: "420 ms", "12.4 s".
fn secs_text(ms: u64) -> String {
    if ms < 1000 { format!("{ms} ms") } else { format!("{:.1} s", ms as f64 / 1000.0) }
}

fn pct_text(pct: f64) -> String {
    format!("{:.0}%", pct)
}

#[component]
fn Conversation() -> View {
    let messages = part(|c| &c.messages);
    let busy = part(|c| &c.busy);
    let error = part(|c| &c.error);
    let engine = part(|c| &c.engine);
    let count = memo(move || messages.with(|m| m.len()));
    let setup = part(|c| &c.setup);
    // The reply has not said a word yet: the dots hold its place.
    let waiting = memo(move || busy.get() && messages.with(|m| m.last().is_some_and(|x| x.text.is_empty() && x.thinking.is_empty())));
    rsx! {
        section { class: "chat", "data-t": "chat",
            if count.get() > 0 || error.with(|e| e.is_some()) {
                header { class: "chat-head",
                    strong { "Chat" }
                    Button { "data-t": "clear", variant: Variant::Ghost, size: Size::Sm,
                        title: "Clear the chat", disabled: busy.get(), onclick: move |_| _ = act!(clear()), "Clear" }
                }
            }
            if count.get() == 0 && setup.with(|s| s.is_empty()) {
                div { class: "empty",
                    h2 { "Qwen FITQ" }
                    p { if engine.with(|e| e == READY) { "Ask anything. Your model, your GPU, nothing leaves this machine." }
                        else { "The model prepares itself when the app starts. Chat unlocks when the engine is ready." } }
                }
            }
            // `messages` lays its one child out bottom-up (column-reverse):
            // the view stays on the newest line while a reply grows, and
            // stays where the reader scrolled when they went back up. A new
            // turn (the count) brings the end back into view.
            div { class: "messages",
                div { class: "turns",
                    for (i, m) in messages.get().into_iter().enumerate() {
                        Bubble { key: "{i}", m: m }
                    }
                    if waiting.get() {
                        div { class: "typing", "aria-label": "Generating", span {} span {} span {} }
                    }
                    for n in [count.get()] {
                        div { key: "{n}", class: "scroll-end", "data-aio-reveal": "" }
                    }
                }
            }
            if let Some(err) = error.get() {
                Alert { tone: Tone::Error, title: "Error", "data-t": "error", "{err}" }
            }
        }
    }
}

/// One turn: the question as typed in its bubble; the answer as markdown
/// on the page itself, what it thought (when reasoning is on) above it.
#[component]
fn Bubble(m: Message) -> View {
    let user = m.role == "user";
    // The thought is open while it is all there is, and folds away once
    // the answer begins: one press brings it back.
    let thought = !m.text.is_empty();
    let copied = signal(|| false);
    let answer = m.text.clone();
    rsx! {
        div { class: if user { "msg user" } else { "msg assistant" },
            if !m.thinking.is_empty() {
                details { class: "thinking", "data-t": "thinking", open: !thought,
                    summary { class: "think-tag", if thought { "Thought" } else { "Thinking…" } }
                    div { class: "think-body", "{m.thinking}" } }
            }
            if user {
                div { class: "text", "{m.text}" }
            } else if !m.text.is_empty() {
                Markdown { class: "text", source: m.text.clone() }
                div { class: "msg-foot",
                    if m.tps > 0 {
                        span { "data-t": "msg-stats", "{m.tps} tok/s · {m.tokens} tokens · {secs_text(m.ms)}" }
                    }
                    button { class: "aio-plain copy", r#type: "button", "data-t": "copy", title: "Copy the answer",
                        onclick: move |_| {
                            let answer = answer.clone();
                            async move { copied.set(aio_shell::page::copy(&answer).await) }
                        },
                        if copied.get() { "Copied" } else { "Copy" } }
                }
            }
        }
    }
}

/// The composer: one rounded field, its round button inside — the arrow
/// sends, and while a reply streams the same place stops it. Enter sends
/// and Shift+Enter adds a line: the page keeps Enter from the field
/// (`data-aio-prevent`: a handler's prevent_default comes too late in a
/// window), so the view types the line break itself, at the caret, as the
/// browser would.
#[component]
fn Composer() -> View {
    let draft = part(|c| &c.draft);
    let busy = part(|c| &c.busy);
    let engine = part(|c| &c.engine);
    let field = signal(|| None::<std::rc::Rc<MountedData>>);
    let ready = memo(move || engine.with(|e| e == READY));
    let can_send = memo(move || ready.get() && !busy.get() && draft.with(|d| !d.trim().is_empty()));
    rsx! {
        footer { class: "composer",
            div { class: "composer-box",
                textarea { class: "aio-plain", "data-t": "draft", "aria-label": "Message", rows: 1,
                    value: draft.get(),
                    placeholder: if ready.get() { "Message Qwen FITQ" } else { "Chat unlocks when the engine is ready" },
                    "data-aio-prevent": "Enter",
                    oninput: move |e| _ = act!(type_draft(e.value())),
                    onmounted: move |e| *field.write() = Some(e.data()),
                    onkeydown: move |e: KeyboardEvent| async move {
                        if e.key() != Key::Enter {
                            return;
                        }
                        if e.modifiers().shift() {
                            if let Some(f) = field.get() {
                                _ = f.insert_text("\n").await;
                            }
                        } else if can_send.get() {
                            _ = act!(send());
                        }
                    } }
                if busy.get() {
                    button { class: "aio-plain round stop", r#type: "button", "data-t": "stop",
                        "aria-label": "Stop", title: "Stop",
                        onclick: move |_| _ = act!(stop()), span {} }
                } else {
                    button { class: "aio-plain round send", r#type: "button", "data-t": "send",
                        "aria-label": "Send", title: "Send (Enter)", disabled: !can_send.get(),
                        onclick: move |_| _ = act!(send()), "↑" }
                }
            }
            p { class: "hint", "Enter to send · Shift+Enter for a new line" }
        }
    }
}

/// The status bar: where other programs reach the model, once it answers.
/// The engine speaks both the OpenAI API and the Ollama one.
#[component]
fn ApiStrip() -> View {
    let engine = part(|c| &c.engine);
    let (dir, own) = (part(|c| &c.model_dir), part(|c| &c.model_own));
    let base = memo(|| EngineCfg::of("", false).base());
    let model_id = memo(move || EngineCfg::of(&dir.get(), own.get()).model_id);
    rsx! {
        footer { class: "api",
            if engine.with(|e| e == READY) {
                div { class: "api-ways", "data-t": "api",
                    span { class: "api-label", "OpenAI API" }
                    CopyCode { t: "api-url", text: format!("{}/v1", base.get()) }
                    span { class: "api-label", "Ollama API" }
                    CopyCode { t: "api-ollama", text: base.get() }
                    span { class: "api-label", "Model" }
                    CopyCode { t: "api-model", text: model_id.get() } }
            }
            span { class: "credit", "by riagentic" }
        }
    }
}

/// A value another program needs, copied by a press.
#[component]
fn CopyCode(t: String, text: String) -> View {
    // What was copied, not that something was: another model is not.
    let copied = signal(String::new);
    let (value, shown) = (text.clone(), text.clone());
    let done = memo(move || copied.with(|c| *c == shown));
    rsx! {
        button { class: "aio-plain code", r#type: "button", "data-t": "{t}", title: if done.get() { "Copied" } else { "Copy" },
            onclick: move |_| {
                let value = value.clone();
                async move {
                    if aio_shell::page::copy(&value).await {
                        copied.set(value);
                    }
                }
            },
            "{text}"
            span { class: "copy-mark", "aria-hidden": "true", if done.get() { "✓" } else { "⧉" } } }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aio::serde_json::json;
    use aio::testing::{seeded_source, Mount, TestCells};

    /// The SSE parser on the engine's real chunk shapes: reasoning goes
    /// to its own channel, the answer to another, the count from usage.
    #[test]
    fn the_sse_parser_batches_and_counts() {
        let mut thinking = String::new();
        let mut batch = String::new();
        let mut tokens = 0;
        assert!(sse_line(": keep-alive", &mut thinking, &mut batch, &mut tokens).is_none());
        assert!(sse_line("data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Hmm, \"}}]}", &mut thinking, &mut batch, &mut tokens).is_none());
        assert!(sse_line("data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"try 17*23\"}}]}", &mut thinking, &mut batch, &mut tokens).is_none());
        assert_eq!(thinking, "Hmm, try 17*23");
        assert_eq!(batch, "", "reasoning never lands in the answer");
        assert!(sse_line("data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}", &mut thinking, &mut batch, &mut tokens).is_none());
        assert_eq!(batch, "Hello");
        assert!(sse_line("data: {\"choices\":[{\"delta\":{\"content\":\" world, enough\"}}]}", &mut thinking, &mut batch, &mut tokens).is_none());
        assert_eq!(batch, "Hello world, enough");
        assert!(sse_line("data: {\"choices\":[],\"usage\":{\"completion_tokens\":42}}", &mut thinking, &mut batch, &mut tokens).is_none());
        assert_eq!(tokens, 42);
        assert_eq!(sse_line("data: [DONE]", &mut thinking, &mut batch, &mut tokens), Some(SseEvent::Done));
        assert!(sse_line("data: {\"error\":{\"message\":\"context exceeded\"}}", &mut thinking, &mut batch, &mut tokens).is_some());
    }

    /// The request is the recipe's: greedy, the picked reasoning level,
    /// the answer budget, usage streamed. Off is the template's
    /// `enable_thinking: false` with no effort; a level rides
    /// `enable_thinking: true` with it.
    #[test]
    fn the_request_is_the_recipes() {
        let cfg = EngineCfg {
            bin: String::new(),
            model: String::new(),
            drafter: String::new(),
            host: "127.0.0.1".into(),
            port: 8000,
            model_id: "Qwen4-35B-A3B-FITQ-4.00bpw".into(),
            own_pack: false,
        };
        let history = vec![Message::user("hi".into())];
        let off = chat_request(&cfg, &history, "off", 4096);
        assert_eq!(off["temperature"], 0);
        assert_eq!(off["stream"], true);
        assert_eq!(off["max_tokens"], 4096, "the answer budget rides the request");
        assert_eq!(off["chat_template_kwargs"]["enable_thinking"], false);
        assert!(off["chat_template_kwargs"].get("reasoning_effort").is_none(), "off carries no effort");
        assert_eq!(off["stream_options"]["include_usage"], true);
        assert_eq!(off["messages"][0]["role"], "user");
        assert_eq!(off["messages"][0]["content"], "hi");
        for level in ["low", "high", "xhigh"] {
            let v = chat_request(&cfg, &history, level, 16384);
            assert_eq!(v["chat_template_kwargs"]["enable_thinking"], true);
            assert_eq!(v["chat_template_kwargs"]["reasoning_effort"], level);
            assert_eq!(v["max_tokens"], 16384);
        }
    }

    /// The speed is the generation's rate: the wait for the first token
    /// is not part of it, unless the reply is too short to time apart.
    #[test]
    fn the_speed_leaves_the_first_token_wait_out() {
        assert_eq!(speed(300, 2000, 1000), 300, "300 tokens in the 1 s after the first");
        assert_eq!(speed(300, 2000, 0), 150);
        assert_eq!(speed(2, 1050, 1000), 1, "too short to time apart: the whole wall");
        assert_eq!(speed(0, 0, 0), 0);
    }

    /// A folder of this test's own, empty.
    fn folder(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("qwen-fitq-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A file takes its place only once its hash is proved, the engine as a
    /// program; a wrong hash removes it, and an ended pass leaves it waiting.
    #[test]
    fn a_download_takes_its_place_once_proved() {
        use std::os::unix::fs::PermissionsExt;
        let dir = folder("verify");
        let (path, part) = (dir.join("f"), dir.join("f.part"));
        assert_eq!(part_of(&path), part);
        let fresh = |sha, program| vec![Fresh { name: "f", sha, path: path.clone(), program }];
        let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let ticks = std::cell::RefCell::new(vec![]);

        std::fs::write(&part, b"abc").unwrap();
        assert_eq!(verify_fresh(&fresh(abc, true), || false, |_| {}), Ok(false));
        assert!(part.exists() && !path.exists(), "ended: proved another time");
        assert_eq!(verify_fresh(&fresh(abc, true), || true, |p| ticks.borrow_mut().push(p)), Ok(true));
        assert_eq!(*ticks.borrow(), [100]);
        assert!(!part.exists());
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o755);

        std::fs::remove_file(&path).unwrap();
        std::fs::write(&part, b"abd").unwrap();
        assert!(verify_fresh(&fresh(abc, false), || true, |_| {}).is_err());
        assert!(!part.exists() && !path.exists(), "the bad file is gone, and never was in place");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// What the plan fetches: only what is not there. A person's file is
    /// never written over, and what they named is left to them.
    #[test]
    fn the_plan_fetches_only_what_is_missing() {
        let dir = folder("plan");
        let at = |name: &str| dir.join(name).display().to_string();
        let cfg = EngineCfg { bin: at("engine"), model: at(""), drafter: at("drafter"), ..EngineCfg::of("", false) };
        let (plan, lacks) = (plan(), |cfg: &EngineCfg, name: &str| cfg.lacks(super::plan().iter().find(|a| a.name == name).unwrap()));
        assert!(lacks(&cfg, "model.fitq") && lacks(&cfg, "LICENSE"));
        assert!(!lacks(&cfg, plan[0].name), "an engine the person named is theirs");
        std::fs::write(dir.join("LICENSE"), b"theirs").unwrap();
        assert!(!lacks(&cfg, "LICENSE"), "a small file there is taken as it stands");
        std::fs::write(dir.join("model.fitq"), b"short").unwrap();
        assert!(lacks(&cfg, "model.fitq"), "weights must have their size");
        let own = EngineCfg { own_pack: true, ..cfg.clone() };
        assert!(!lacks(&own, "model.fitq") && lacks(&own, "drafter.fitq"), "only the drafter comes to an own pack");

        // A pack that is gone (a drive unplugged) is no pack: the default again.
        let gone = EngineCfg::of("/nowhere/pack", true);
        assert!(!gone.own_pack && gone.model.ends_with(PACK_NAME));
        assert!(EngineCfg::of(&at(""), true).own_pack);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The prompt leaves room for its answer: the oldest turns go first, a
    /// question with its answer, and the newest question always stays.
    #[test]
    fn the_talk_fits_the_engines_window() {
        let turn = |role: &str, len| Message { role: role.into(), text: "x".repeat(len), ..Message::default() };
        let talk = [turn("user", 30_000), turn("assistant", 30_000), turn("user", 300)];
        assert_eq!(fitting(&talk, 4096).len(), 3);
        assert_eq!(fitting(&talk, 16384).len(), 1);
        assert_eq!(fitting(&[turn("user", 900_000)], 16384).len(), 1, "too long by itself: the engine says so");
    }

    /// The search finds packs by name and size: the official
    /// pack first, a drafter and a half-finished download never, a link
    /// not followed, a skipped folder not entered, and a cancel ends it.
    #[test]
    fn the_search_finds_packs() {
        use std::path::Path;
        assert_eq!(found_pack(Path::new("/a"), 1 << 30, ""), None, "a drafter's size is no model");
        assert_eq!(found_pack(Path::new("/a"), 20 << 30, PACK_SHA), None, "the official pack, half downloaded");
        assert_eq!(
            found_pack(Path::new("/a"), PACK_BYTES, PACK_SHA),
            Some(Found { dir: "/a".into(), bytes: PACK_BYTES, official: true })
        );
        assert!(found_pack(Path::new("/b"), 38 << 30, "").is_some_and(|f| !f.official), "a pack of one's own");

        // On disk: sparse files give the sizes without the bytes.
        let root = std::env::temp_dir().join(format!("qwen-fitq-scan-{}", std::process::id()));
        let sparse = |path: std::path::PathBuf, len: u64| {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::File::create(path).unwrap().set_len(len).unwrap();
        };
        sparse(root.join("models/Swift-FITQ/model.fitq"), 38 << 30);
        sparse(root.join("models/official/model.fitq"), PACK_BYTES);
        sparse(root.join("models/drafter/drafter.fitq"), 400 << 20);
        sparse(root.join("node_modules/x/model.fitq"), 38 << 30);
        std::os::unix::fs::symlink(root.join("models"), root.join("again")).unwrap();
        sparse(root.join("nas/model.fitq"), 38 << 30);
        let found = scan(std::slice::from_ref(&root), &[root.join("nas")], &|_| true);
        let dirs: Vec<&str> = found.iter().map(|p| p.dir.rsplit('/').next().unwrap()).collect();
        assert_eq!(dirs, ["official", "Swift-FITQ"], "the official pack first; no drafter, link, skipped folder or network share");
        assert!(found[0].official && !found[1].official);
        assert_eq!(scan(std::slice::from_ref(&root), &[], &|_| false), [], "a cancel ends the walk");
        let mounts = "/dev/nvme0n1p4 / ext4 rw 0 0\n//nas/share /mnt/my\\040nas cifs rw 0 0\nportal /run/user/1000/doc fuse.portal rw 0 0\n";
        assert_eq!(network_mounts(mounts), [Path::new("/mnt/my nas"), Path::new("/run/user/1000/doc")]);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The first run: with the model and the engine in place the engine
    /// prepares itself; without, the window asks. One find is used, several
    /// are picked from, none offers the download — and a yes to the
    /// download is remembered.
    #[test]
    fn the_first_run_asks_searches_and_goes() {
        let pack = |dir: &str, official| Found { dir: dir.into(), bytes: PACK_BYTES, official };
        let mut t = TestCells::new();
        let h = t.seeded::<Chat>(json!({}));
        h.boot_checked(true, true, 0, 0).unwrap();
        assert_eq!(h.state().setup, "", "all in place: nothing to ask");

        let h = t.seeded::<Chat>(json!({}));
        h.boot_checked(false, true, DL_TOTAL, 500 << 30).unwrap();
        assert_eq!(h.state().setup, SETUP_ASK);
        assert_eq!(h.state().dl_need, DL_TOTAL);
        h.search_done(vec![pack("/x", true)]).unwrap();
        assert_eq!(h.state().setup, SETUP_ASK, "no search runs: its end is ignored");

        // One find: used at once.
        h.search().unwrap();
        assert_eq!(h.state().setup, SETUP_SEARCHING);
        assert!(h.search().is_err(), "one search at a time");
        h.search_tick("/home/me/models".into()).unwrap();
        assert_eq!(h.state().search_at, "/home/me/models");
        h.search_done(vec![pack("/data/own", false)]).unwrap();
        let s = h.state();
        assert_eq!((s.setup.as_str(), s.model_dir.as_str(), s.model_own, s.has_model), ("", "/data/own", true, true));

        // Several: picked from. None: the download is offered, and remembered.
        let h = t.seeded::<Chat>(json!({}));
        h.boot_checked(false, true, DL_TOTAL, 500 << 30).unwrap();
        h.search().unwrap();
        h.cancel_search().unwrap();
        assert_eq!(h.state().setup, SETUP_ASK, "a cancelled search asks again");
        h.search().unwrap();
        h.search_done(vec![pack("/a", true), pack("/b", false)]).unwrap();
        assert_eq!(h.state().setup, SETUP_PICK);
        assert!(h.use_pack("/nowhere".into()).is_err());
        h.use_pack("/a".into()).unwrap();
        assert_eq!((h.state().setup.as_str(), h.state().model_dir.as_str(), h.state().model_own), ("", "/a", false));

        let h = t.seeded::<Chat>(json!({}));
        h.boot_checked(false, true, DL_TOTAL, 500 << 30).unwrap();
        h.search().unwrap();
        h.search_done(vec![]).unwrap();
        assert_eq!(h.state().setup, SETUP_MISSING);
        h.allow_download().unwrap();
        assert!(h.state().dl_allowed);
        assert_eq!(h.state().setup, "");
        h.boot_checked(false, true, DL_TOTAL, 500 << 30).unwrap();
        assert_eq!(h.state().setup, "", "the download was allowed: the next launch goes on with it");

        // No engine: offered with the download, also when the search found
        // the model, and the yes ends with its download.
        let h = t.seeded::<Chat>(json!({}));
        h.boot_checked(true, false, ENGINE_BYTES, 500 << 30).unwrap();
        assert_eq!((h.state().setup.as_str(), h.state().dl_need), (SETUP_ASK, ENGINE_BYTES));
        h.allow_download().unwrap();
        h.model_present().unwrap();
        assert!(!h.state().dl_allowed);
    }

    /// The picker: the listed packs are offered, a pick becomes the model,
    /// and the list reads one folder plus the earlier finds still there.
    #[test]
    fn the_model_picker_switches_the_pack() {
        let pack = |dir: &str, official| Found { dir: dir.into(), bytes: PACK_BYTES, official };
        let mut t = TestCells::new();
        let h = t.seeded::<Chat>(json!({}));
        h.packs_listed(vec![pack("/p/official", true), pack("/p/swift", false)]).unwrap();
        assert!(h.pick_model("/nowhere".into()).is_err());
        h.pick_model("/p/swift".into()).unwrap();
        assert_eq!((h.state().model_dir.as_str(), h.state().model_own), ("/p/swift", true));
        h.pick_model("/p/official".into()).unwrap();
        assert_eq!((h.state().model_dir.as_str(), h.state().model_own), ("/p/official", false));
        assert_eq!(pack_label(&pack("/p/swift", false)), format!("swift · {}", human_bytes(PACK_BYTES)));
        assert!(pack_label(&pack("/p/official", true)).ends_with(" · official"));

        let home = std::env::temp_dir().join(format!("qwen-fitq-packs-{}", std::process::id()));
        let (a, b) = (home.join("in/a"), home.join("elsewhere/b"));
        for d in [&a, &b] {
            std::fs::create_dir_all(d).unwrap();
            std::fs::File::create(d.join("model.fitq")).unwrap().set_len(MIN_PACK_BYTES).unwrap();
        }
        let known = [pack(&b.display().to_string(), false), pack("/gone", false)];
        let dirs: Vec<String> = local_packs(&home.join("in"), &known).into_iter().map(|p| p.dir).collect();
        assert_eq!(dirs, [a.display().to_string(), b.display().to_string()], "the folder's, then the finds still there");
        std::fs::remove_dir_all(&home).unwrap();
    }

    /// A port another program holds is not free; once let go, it is.
    #[test]
    fn a_held_port_is_not_free() {
        let held = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = held.local_addr().unwrap().port();
        let asked = Instant::now();
        assert!(!port_free("127.0.0.1", port));
        assert!(asked.elapsed() >= Duration::from_secs(2), "it waited for a stopped engine to let go");
        drop(held);
        assert!(port_free("127.0.0.1", port));
    }

    /// Hybrid with a card that has since emptied: the faster mode is offered
    /// there. Never while GPU-only, never with no room.
    #[test]
    fn the_faster_card_is_offered_to_a_hybrid_engine() {
        let gpu = |index, used_mib| Gpu { index, name: "x".into(), total_mib: 24_467, used_mib, display: false, problem: String::new() };
        let cards = [gpu(0, 19_000), gpu(1, 400)];
        assert_eq!(faster_card(HYBRID, &cards), Some(1));
        assert_eq!(faster_card(GPU_ONLY, &cards), None);
        assert_eq!(faster_card(HYBRID, &[gpu(0, 19_000), gpu(1, 16_500)]), None);
        assert_eq!(faster_card("", &cards), None, "no engine, no offer");
    }

    /// The plans, best first: all on the card when it has the room, then
    /// hybrid holding less at each step; hybrid only with the RAM for it;
    /// and never no plan at all.
    #[test]
    fn the_plans_start_with_the_fastest_that_fits() {
        let modes = |free, ram| plans(free, ram).iter().map(|p| (p.mode, p.lines)).collect::<Vec<_>>();
        assert_eq!(modes(24_450, 186), [(GPU_ONLY, 0), (HYBRID, 128), (HYBRID, 96), (HYBRID, 64)]);
        assert_eq!(modes(20_991, 186), [(HYBRID, 128), (HYBRID, 96), (HYBRID, 64)], "20.5 GiB free: hybrid");
        assert_eq!(modes(24_450, 16), [(GPU_ONLY, 0)], "a 16 GB machine cannot pin the experts");
        assert!(modes(7_270, 186).is_empty(), "7 GiB free: not even hybrid's weights fit");

        // The cards in order: the pick first, then the freest; a full pick
        // is passed over for the card beside it.
        let card = |index, used_mib| Gpu { index, name: "A".into(), total_mib: 24467, used_mib, display: false, problem: String::new() };
        let desk_and_busy = [card(0, 3476), card(1, 17197)];
        let tries = attempts(&desk_and_busy, "1", 186);
        assert_eq!(tries[0], ("0".to_string(), Plan { mode: HYBRID, lines: 128 }), "the full pick has no plan");
        let both_free = [card(0, 3476), card(1, 17)];
        let tries = attempts(&both_free, "0", 186);
        assert_eq!(tries[0], ("0".to_string(), Plan { mode: HYBRID, lines: 128 }), "the pick comes first");
        assert_eq!(tries[3], ("1".to_string(), Plan { mode: GPU_ONLY, lines: 0 }), "then the other card");
        let full = [card(0, 20000), card(1, 20000)];
        assert_eq!(attempts(&full, "1", 186), [("1".to_string(), Plan { mode: GPU_ONLY, lines: 0 })], "no plan: the engine says why");
        assert_eq!(attempts(&[], "0", 186).len(), 1, "no GPU list: one try on the pick");
        assert!(no_room_line("tensorfold: the CUDA memory budget fits no stream: one at a 32768-token window"));
        assert!(no_room_line("tensorfold: the checkpoint's 11.8 GiB of weights do not fit the 6.3 GiB the CUDA memory budget grants"));
        assert!(!no_room_line("info: flashnext: load: layers 5.1 s"));
    }

    /// What the engine holds: its line of nvidia-smi's per-process CSV,
    /// and its resident memory from /proc.
    #[test]
    fn the_engine_usage_reads() {
        let out = "3254938, 310\n3968054, 15696\n";
        assert_eq!(parse_app_vram(out, 3968054), Some(15696));
        assert_eq!(parse_app_vram(out, 42), None);
        assert_eq!(proc_kb("Name:\ttensorfold\nVmRSS:\t24154172 kB\n", "VmRSS:"), Some(24154172));
        assert_eq!(gb_text(15696), "15.3 GB");
    }

    /// The low-RAM rule reads the machine's RAM from /proc/meminfo.
    #[test]
    fn the_ram_reads_from_meminfo() {
        let info = "MemTotal:       32614532 kB\nMemFree: 1 kB\nMemAvailable:   164626432 kB\n";
        assert_eq!(meminfo_gib(info, "MemTotal:"), Some(31));
        assert_eq!(meminfo_gib(info, "MemAvailable:"), Some(157));
        assert_eq!(meminfo_gib("nothing here", "MemTotal:"), None);
    }

    /// A model folder's pack: `model.fitq` first, else the one `.fitq` a
    /// converter named itself; none in a folder without one. And a folder
    /// is served under its own name.
    #[test]
    fn the_pack_is_found_in_its_folder() {
        let dir = std::env::temp_dir().join(format!("qwen-fitq-pack-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(pack_file(&dir), None, "an empty folder holds no pack");
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        std::fs::write(dir.join("Swift-FITQ-4.00bpw-me.fitq"), "x").unwrap();
        assert_eq!(pack_file(&dir), Some(dir.join("Swift-FITQ-4.00bpw-me.fitq")));
        std::fs::write(dir.join("model.fitq"), "x").unwrap();
        assert_eq!(pack_file(&dir), Some(dir.join("model.fitq")), "model.fitq wins");
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(folder_name("/opt/models/fitq/Swift-Qwen4-35B-A3B-FITQ-4.00bpw"), "Swift-Qwen4-35B-A3B-FITQ-4.00bpw");
    }

    /// The health probe reads both shapes the server answers with.
    #[test]
    fn the_health_probe_reads_both_shapes() {
        assert!(health_ok("{\"status\":\"ok\"}"));
        assert!(health_ok("{\"ok\": true, \"backend\": \"tensorfold\"}"));
        assert!(!health_ok("{\"status\":\"loading\"}"));
        assert!(!health_ok("not json"));
    }

    /// The window follows the system until the person picks a side.
    #[test]
    fn the_theme_follows_the_system_until_chosen() {
        let mount = |os: Mount, state| os.before(move || *HANDLE.write() = seeded_source(state)).app(App);
        let ui = mount(Mount::default(), json!({}));
        let (light, to) = (ui.style("theme", "color"), ui.attr("theme", "aria-label"));
        assert_eq!(to.as_deref(), Some("Dark theme"));
        let ui = mount(Mount::default(), json!({ "dark": true }));
        assert_ne!(ui.style("theme", "color"), light, "dark on a light system");
        assert_eq!(ui.attr("theme", "aria-label").as_deref(), Some("Light theme"));
        let ui = mount(Mount::default().dark(), json!({ "dark": false }));
        assert_eq!(ui.style("theme", "color"), light, "light on a dark system");

        let h = TestCells::new().seeded::<Chat>(json!({}));
        h.set_dark(true).unwrap();
        assert_eq!(h.state().dark, Some(true));
    }

    /// The plan is the recipe's, pinned: the files, their sizes, the two
    /// SHA-256s, and a whole that adds up.
    #[test]
    fn the_plan_is_pinned_and_adds_up() {
        let plan = plan();
        let sum: u64 = plan.iter().map(|a| a.bytes).sum();
        assert_eq!(sum, DL_TOTAL, "the bar's whole is the plan's sum");
        let model = plan.iter().find(|a| a.name == "model.fitq").unwrap();
        assert_eq!(model.bytes, 39_960_516_608);
        assert_eq!(model.sha, "1197886db8cc168643509cd2ab92762ff9b76936d09a872a943ed1a69244b796");
        assert!(model.to == Place::Pack);
        let drafter = plan.iter().find(|a| a.name == "drafter.fitq").unwrap();
        assert_eq!(drafter.bytes, 455_691_840);
        assert_eq!(drafter.sha, "47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2");
        assert!(drafter.to == Place::Drafter);
        assert_eq!(plan.last().unwrap().name, "model.fitq", "the 40 GB comes last");
        assert!(model.url().starts_with("https://huggingface.co/aktor-lab/"));
        assert!(plan[0].to == Place::Engine && plan[0].url().ends_with("/engine-1b61bf0da/tensorfold-native-linux-x64"));
        assert!(plan[0].url().contains(ENGINE_ID) && plan[0].sha.len() == 64, "a program is never run unproved");
        // The engine's meta.source_files siblings: every one must ship
        // beside the weights, or the engine refuses the pack at load.
        for name in ["LICENSE", "encoding_qwen4.py", "generation_config.json",
            "preprocessor_config.json", "processing_qwen4.py", "processor_config.json",
            "qwen4_detector.py", "tiktoken.model", "tokenization_qwen4.py",
            "video_preprocessor_config.json"] {
            assert!(plan.iter().any(|a| a.name == name), "{name} ships beside the weights");
        }
    }

    /// nvidia-smi's CSV into the picker's options; junk is skipped.
    #[test]
    fn the_gpu_list_parses() {
        let out = "0, NVIDIA RTX PRO 4000 Blackwell, 24576, 1024, Yes, Enabled\n1, NVIDIA RTX PRO 4000 Blackwell, 24576, 20480, No, Disabled\n";
        let gpus = parse_nvidia_smi(out, 64);
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].index, 0);
        assert_eq!(gpus[1].name, "NVIDIA RTX PRO 4000 Blackwell");
        assert_eq!(gpus[1].used_mib, 20480);
        assert_eq!(no_card_text(&gpus), None, "what nvidia-smi does not say is no reason against a card");
        let card = |rest: &str| parse_nvidia_smi(&format!("0, NVIDIA GeForce RTX X, {rest}"), 31);
        assert_eq!(no_card_text(&card("16303, 10, Yes, Enabled, 12.0, 595.112.07")), None);
        for (rest, why) in [
            ("24564, 10, Yes, Enabled, 8.9, 595.112.07", "not a Blackwell card"),
            ("16303, 10, Yes, Enabled, 12.0, 570.10", "driver is too old"),
            ("8151, 10, Yes, Enabled, 12.0, 595.112.07", "less than 16 GB"),
        ] {
            assert!(no_card_text(&card(rest)).unwrap().contains(why), "{why}");
        }
        let small_ram = |mib: u32| no_card_text(&parse_nvidia_smi(&format!("0, X, {mib}, 10, No, Disabled, 12.0, 595.1"), 15));
        assert!(small_ram(16_303).unwrap().contains("32 GB of RAM"), "said before 40 GB are fetched");
        assert_eq!(small_ram(24_467), None, "the whole model on the card");
        assert!(no_card_text(&[]).unwrap().contains("No NVIDIA card"));
        let two = parse_nvidia_smi("0, old, 24564, 10, No, Disabled, 8.9, 595.1\n1, new, 24467, 900, Yes, Enabled, 12.0, 595.1\n", 64);
        assert_eq!(no_card_text(&two), None, "one that can is enough");
        assert_eq!(attempts(&two, "0", 186)[0].0, "1", "the old card is never tried");
        assert!(parse_nvidia_smi("garbage\n\n0, only, three", 64).is_empty());
        assert_eq!(gpu_label(&gpus[0]), "GPU 0 · RTX PRO 4000 Blackwell · 23.0 GB free · display");
        assert_eq!(gpu_label(&gpus[1]), "GPU 1 · RTX PRO 4000 Blackwell · 4.0 GB free");
    }

    /// The download card's words: sizes, rate, ETA.
    #[test]
    fn the_download_words_read() {
        assert_eq!(human_bytes(999), "999 B");
        assert_eq!(human_bytes(13_305_274), "13.3 MB");
        assert_eq!(human_bytes(DL_TOTAL), "40.54 GB");
        assert_eq!(rate_text(8_400_000.0), "8.4 MB/s");
        assert_eq!(eta_text(20_000_000_000, 8_000_000.0), "~42 min");
        assert_eq!(eta_text(30_000_000_000, 8_000_000.0), "~1.0 h");
        assert_eq!(eta_text(1_000_000, 8_000_000.0), "under a minute");
        assert_eq!(eta_text(1_000_000, 0.0), "");
        let line = progress_line(20_000_000_000, 8_000_000.0);
        assert!(line.contains("20.00 GB of 40.54 GB"), "{line}");
        assert!(line.contains("8.0 MB/s"), "{line}");
        assert!(line.contains("left"), "{line}");
        assert_eq!(progress_line(1000, 0.0), "1000 B of 40.54 GB");
    }

    /// The load bar reads the engine log: every phase line of the recipe's
    /// load lands where it walked, and a line that says nothing about the
    /// load moves nothing.
    #[test]
    fn the_load_steps_read_the_engine_log() {
        let step = |l: &str| load_step(l);
        // The model pack's verify: tens of GB, the load's first move. The
        // hashing pass speaks the same phase in other words.
        assert_eq!(
            step("info: fitq: 33166 records, 39943662848 payload bytes: payload verified just now (record model.fitq); skipped"),
            Some(("Verifying the weights".to_string(), 2))
        );
        assert_eq!(
            step("info: fitq: 33166 records, 39943662848 payload bytes checked in 41.2 s on 16 threads"),
            Some(("Verifying the weights".to_string(), 2))
        );
        // The drafter's pack is the same shape under a GB — and its
        // verify is the load's last move.
        assert_eq!(
            step("info: fitq: 128 records, 455648512 payload bytes: payload verified just now (record drafter.fitq); skipped"),
            Some(("Loading the drafter".to_string(), 99))
        );
        assert_eq!(
            step("info: flashnext: n-gram table: 128 shards, stored int8row [160003584, 128] in all"),
            Some(("Mapping the n-gram table".to_string(), 4))
        );
        assert_eq!(
            step("info: flashnext: load: kits (kernels, n-gram table mapped) 17.1 s (load so far 17.1 s)"),
            Some(("Kernels ready".to_string(), 9))
        );
        assert_eq!(
            step("info: flashnext: token table (embedding) [248320, 2048]: 248320 rows of 2048"),
            Some(("Reading the token table".to_string(), 12))
        );
        assert_eq!(
            step("info: flashnext: load: embedding, mixer, head 14.8 s (load so far 31.9 s)"),
            Some(("Heads and mixer loaded".to_string(), 16))
        );
        // The one line that walks: 16 + 80·n/m.
        assert_eq!(
            step("info: flashnext: rank 1/1 loaded layer 1/48"),
            Some(("Loading layers 1/48".to_string(), 17))
        );
        assert_eq!(
            step("info: flashnext: rank 1/1 loaded layer 24/48"),
            Some(("Loading layers 24/48".to_string(), 56))
        );
        assert_eq!(
            step("info: flashnext: rank 1/1 loaded layer 48/48"),
            Some(("Loading layers 48/48".to_string(), 96))
        );
        assert_eq!(
            step("info: flashnext: load: layers 162.8 s (load so far 194.8 s)"),
            Some(("Layers on the card".to_string(), 96))
        );
        // The warm copy settles beside the last layers: 97, then 98.
        assert_eq!(
            step("info: flashnext: n-gram table warm: 20800465920 bytes read in 183812 ms"),
            Some(("Warming the n-gram table".to_string(), 97))
        );
        assert_eq!(
            step("info: flashnext: n-gram table held in anonymous memory (TF_FLASHNEXT_PLE_HOLD=anon): 20800465920 bytes at 0x7f0000000000-0x7f04ffffffff, copied on 16 threads, not locked (anon)"),
            Some(("Warming the n-gram table".to_string(), 97))
        );
        assert_eq!(
            step("info: flashnext: n-gram rows built on the card (TF_FLASHNEXT_PLE_HOLD=anon=1): the table's 20800465920 bytes mapped for it in 6800 ms"),
            Some(("Warming the n-gram table".to_string(), 97))
        );
        assert_eq!(
            step("info: flashnext: load: n-gram table settled, card mapping 6.8 s (load so far 201.5 s)"),
            Some(("Mapping the n-gram table to the card".to_string(), 98))
        );
        assert_eq!(
            step("info: dflash2: drafter from /opt/models/Qwen4-DFlash2-FITQ"),
            Some(("Loading the drafter".to_string(), 99))
        );
        assert_eq!(
            step("[tensorfold] serving Qwen4-35B-A3B-FITQ-4.00bpw at http://127.0.0.1:8000/v1 (loaded in 202.8s)"),
            Some(("Ready to answer".to_string(), 99))
        );
        // Lines that say nothing about the load move nothing.
        assert_eq!(step("warning: libtfgrammar.so is required for grammar constraints"), None);
        assert_eq!(step("info: cuda: device 0: RTX PRO 4000 Blackwell"), None);
    }

    /// The chart: one bar per reply, visible heights, the newest at full
    /// strength; the speed history keeps its last 24.
    #[test]
    fn the_chart_and_the_speed_history() {
        let speeds: Vec<u64> = (1..=30).collect();
        let mut kept = vec![];
        for v in &speeds {
            push_speed(&mut kept, *v);
        }
        assert_eq!(kept.len(), SPEED_HISTORY);
        assert_eq!(kept.first(), Some(&7u64), "the oldest three fell off");
        push_speed(&mut kept, 0);
        assert_eq!(kept.len(), SPEED_HISTORY, "a zero reply adds nothing");

        let bars = chart_bars(&[100, 200, 50]);
        assert_eq!(bars.len(), 3);
        assert_eq!(bars[1].0, 200);
        assert!(bars[0].1.contains("height: 50%"), "{:?}", bars[0]);
        assert!(bars[2].1.contains("height: 25%"), "{:?}", bars[2]);
        assert!(bars[0].1.contains("opacity: 0.40"), "{:?}", bars[0]);
        assert!(bars[2].1.contains("opacity: 1.00"), "{:?}", bars[2]);
        let tiny = chart_bars(&[1]);
        assert!(tiny[0].1.contains("height: 100%"), "{:?}", tiny[0]);
        assert!(chart_bars(&[]).is_empty());
    }

    /// The cell alone: what a send does to the state, and the refusals.
    /// Effects are asked for but never started (no `settle`), so nothing
    /// here touches the world.
    #[test]
    fn the_chat_cell_sends_stops_and_clears() {
        let mut t = TestCells::new();
        let h = t.seeded::<Chat>(json!({}));
        h.engine_ready().unwrap(); // the engine came up after boot
        h.type_draft("hi there".into()).unwrap();
        h.send().unwrap();
        assert!(h.state().busy);
        assert_eq!(h.state().messages.len(), 2);
        assert_eq!(h.state().messages[0].text, "hi there");
        assert_eq!(h.state().draft, "");
        assert!(h.send().is_err(), "one request at a time");

        h.delta_thinking("Let me think.".into()).unwrap();
        h.delta("Hello!".into()).unwrap();
        h.delta(" How are you?".into()).unwrap();
        assert_eq!(h.state().messages[1].thinking, "Let me think.", "the thought lands beside the answer");
        assert_eq!(h.state().messages[1].text, "Hello! How are you?");
        h.finished(30).unwrap();
        assert!(!h.state().busy);
        assert_eq!(h.state().last_tokens, 30);
        assert!(h.state().last_ms >= 1);
        assert_eq!(h.state().speeds.len(), 1, "the reply joined the chart");
        assert!(h.state().speeds[0] > 0);
        let reply = h.state().messages[1].clone();
        assert_eq!((reply.tokens, reply.tps), (30, h.state().speeds[0]), "the reply keeps its own cost");
        assert_eq!(h.state().messages[0].tps, 0, "a question costs nothing");

        let epoch = STREAM_GEN.load(Ordering::Relaxed);
        h.type_draft("again".into()).unwrap();
        h.send().unwrap();
        assert!(STREAM_GEN.load(Ordering::Relaxed) > epoch, "a reply is live");
        h.stop().unwrap();
        assert!(STREAM_GEN.load(Ordering::Relaxed) > epoch, "stop lets the reader go");
        assert!(!h.state().busy);
        assert_eq!(h.state().messages.last().unwrap().text, "(stopped)");

        h.clear().unwrap();
        assert!(h.state().messages.is_empty());
        assert!(h.state().speeds.is_empty(), "a new chat starts a new chart");

        h.chat_failed("broken pipe".into()).unwrap();
        assert_eq!(h.state().error.as_deref(), Some("broken pipe"));

        let mut t2 = TestCells::new();
        let h2 = t2.seeded::<Chat>(json!({}));
        assert_eq!(h2.state().engine, STOPPED, "a new cell starts stopped");
        assert!(h2.send().is_err(), "no engine yet");
        h2.type_draft("x".into()).unwrap();
        assert!(h2.send().is_err(), "still no engine");
        h2.engine_failed("no CUDA device".into()).unwrap();
        assert_eq!(h2.state().engine, FAILED);
        assert!(!h2.state().preparing, "a failure is not a prepare");
    }

    /// A reply that never began leaves no empty turn: the question returns
    /// to the composer. One that began stays as it is. And stopping the
    /// engine ends a reply in flight without an error.
    #[test]
    fn a_broken_reply_gives_the_question_back() {
        let mut t = TestCells::new();
        let h = t.seeded::<Chat>(json!({}));
        h.engine_ready().unwrap();
        h.type_draft("why?".into()).unwrap();
        h.send().unwrap();
        h.chat_failed("connection refused".into()).unwrap();
        assert!(h.state().messages.is_empty(), "no empty turn stays");
        assert_eq!(h.state().draft, "why?", "the question is ready to send again");
        assert!(!h.state().busy);

        h.send().unwrap();
        h.delta("Because".into()).unwrap();
        h.chat_failed("broken pipe".into()).unwrap();
        assert_eq!(h.state().messages.len(), 2, "a reply that began stays");
        assert_eq!(h.state().messages[1].text, "Because");

        h.type_draft("more".into()).unwrap();
        h.send().unwrap();
        h.stop_engine().unwrap();
        assert!(!h.state().busy, "the reply ends with its engine");
        assert_eq!(h.state().engine, STOPPED);
        assert_eq!(h.state().error, None, "and adds no error of its own");
    }

    /// An engine that left because the card had no room says so in the
    /// window's words: which card, what each has free. Any other exit
    /// keeps its own message. And the read-ahead moves the bar only while
    /// the engine starts.
    #[test]
    fn a_full_card_is_named_not_an_exit_status() {
        let mut t = TestCells::new();
        let h = t.seeded::<Chat>(json!({ "gpu": "0", "gpus": [
            { "index": 0, "name": "A", "total_mib": 24467, "used_mib": 3476 },
            { "index": 1, "name": "B", "total_mib": 24467, "used_mib": 16531 }
        ] }));
        h.load_tick("Reading".into(), 40).unwrap();
        assert_eq!(h.state().load_pct, 0, "no engine starting: the tick is ignored");
        h.engine_starting(1).unwrap();
        h.load_tick("Reading the model from disk · 20.00 GB of 40.00 GB".into(), 50).unwrap();
        assert_eq!(h.state().load_pct, 50);
        h.load_tick("Starting the engine".into(), 0).unwrap();
        assert_eq!(h.state().load_pct, 0, "the engine's own load begins from zero");
        h.engine_line("tensorfold: the CUDA memory budget fits no stream: one at a 32768-token window takes 0.64 GiB".into()).unwrap();
        h.engine_exited("engine exited: exit status: 1".into()).unwrap();
        let said = h.state().error.clone().unwrap();
        assert!(said.starts_with("No GPU has room for the model: GPU 0 has 20.5 GB free, GPU 1 has 7.8 GB free."), "{said}");

        h.engine_starting(2).unwrap();
        h.pick_gpu("1".into()).unwrap_err(); // locked while it starts: the pick below is the engine's
        h.engine_trying(HYBRID.into(), "1".into()).unwrap();
        h.engine_usage(15696, 23588).unwrap();
        assert_eq!(h.state().mode, HYBRID);
        assert_eq!(h.state().gpu, "1", "the picker shows the card the engine runs on");
        assert_eq!((h.state().vram_mib, h.state().ram_mib), (15696, 23588));
        h.engine_exited("engine exited: exit status: 2".into()).unwrap();
        assert_eq!(h.state().error.as_deref(), Some("engine exited: exit status: 2"));
        assert_eq!(h.state().mode, "", "no engine, no mode");
        assert_eq!(h.state().vram_mib, 0);
        h.engine_usage(1, 1).unwrap();
        assert_eq!(h.state().ram_mib, 0, "a late reading of a gone engine is ignored");
    }

    /// The plan's cell logic: ticks only while fetching, pause keeps the
    /// partial file's story, failure and presence reset the card.
    #[test]
    fn the_prepare_cell_lives_its_plan() {
        let mut t = TestCells::new();
        let h = t.seeded::<Chat>(json!({}));
        h.dl_tick("model.fitq".into(), 1000, 5.0).unwrap();
        assert_eq!(h.state().dl_got, 0, "no fetching yet: the tick is ignored");
        h.prepare_fetching().unwrap();
        h.dl_tick("model.fitq".into(), 1000, 8_000_000.0).unwrap();
        assert_eq!(h.state().dl, DL_FETCHING);
        assert_eq!(h.state().dl_item, "model.fitq");
        assert_eq!(h.state().dl_got, 1000);
        assert!(h.start_prepare().is_err(), "already preparing");
        h.verify_tick(40).unwrap();
        assert_eq!(h.state().verify_pct, 0, "no hash pass yet: the tick is ignored");
        h.prepare_verifying("model.fitq".into()).unwrap();
        assert_eq!(h.state().dl, DL_VERIFYING);
        h.verify_tick(40).unwrap();
        assert_eq!(h.state().verify_pct, 40);
        h.prepare_paused().unwrap();
        assert_eq!(h.state().dl, DL_PAUSED, "a cut run waits for Resume");
        h.model_present().unwrap();
        assert!(!h.state().preparing);
        h.prepare_paused().unwrap();
        assert_eq!(h.state().dl, DL_IDLE, "a pause outside a run is no pause");
        h.prepare_fetching().unwrap();
        h.cancel_download().unwrap();
        assert_eq!(h.state().dl, DL_PAUSED, "the cut download waits for Resume");
        assert!(!h.state().preparing);
        h.prepare_failed("disk full".into()).unwrap();
        assert_eq!(h.state().dl, DL_IDLE);
        assert_eq!(h.state().error.as_deref(), Some("disk full"));
        h.model_present().unwrap();
        assert!(!h.state().preparing);
    }

    /// The reasoning picker: the template's four levels land, anything
    /// else is refused, and the pick is free while the engine runs — a
    /// reply in flight keeps the level it was sent with.
    #[test]
    fn the_reasoning_pick_keeps_the_four_levels() {
        let mut t = TestCells::new();
        let h = t.seeded::<Chat>(json!({}));
        assert_eq!(h.state().reasoning, "off", "the recipe's default: no thinking");
        h.engine_ready().unwrap();
        for level in ["low", "high", "xhigh"] {
            h.pick_reasoning(level.into()).unwrap();
            assert_eq!(h.state().reasoning, level);
        }
        assert!(h.pick_reasoning("medium".into()).is_err(), "the template knows four levels");
        h.pick_reasoning("off".into()).unwrap();
        assert_eq!(h.state().reasoning, "off");
    }

    /// The answer budget: what is typed clamps into the sane range — a
    /// floor keeps a stray zero from starving every reply, the 32K context
    /// is the hard bound above — and garbage changes nothing.
    #[test]
    fn the_answer_budget_clamps_what_is_typed() {
        let mut t = TestCells::new();
        let h = t.seeded::<Chat>(json!({}));
        assert_eq!(h.state().max_tokens, 16384, "four times the engine's default");
        h.set_max_tokens("8000".into()).unwrap();
        assert_eq!(h.state().max_tokens, 8000);
        h.set_max_tokens("0".into()).unwrap();
        assert_eq!(h.state().max_tokens, 256, "a stray zero cannot starve a reply");
        h.set_max_tokens("999999".into()).unwrap();
        assert_eq!(h.state().max_tokens, 16384, "half the window is the talk's");
        h.set_max_tokens("lots".into()).unwrap();
        assert_eq!(h.state().max_tokens, 16384, "garbage changes nothing");
    }

    /// The load bar's cell logic: a start begins the walk from zero, the
    /// log's lines move the phase and only ever grow the percent, a stop
    /// clears it, and readiness finishes it.
    #[test]
    fn the_load_walks_forward_and_resets() {
        let mut t = TestCells::new();
        let h = t.seeded::<Chat>(json!({}));
        h.engine_starting(1_000).unwrap();
        assert_eq!(h.state().engine, STARTING);
        assert_eq!(h.state().load_phase, "Starting the engine");
        assert_eq!(h.state().load_pct, 0);
        assert_eq!(h.state().load_started, 1_000);

        h.engine_line("info: fitq: 33166 records, 39943662848 payload bytes: payload verified; skipped".into()).unwrap();
        assert_eq!(h.state().load_phase, "Verifying the weights");
        assert_eq!(h.state().load_pct, 2);
        h.engine_line("info: flashnext: rank 1/1 loaded layer 12/48".into()).unwrap();
        assert_eq!(h.state().load_phase, "Loading layers 12/48");
        assert_eq!(h.state().load_pct, 36);
        // The warm copy settles while layers still walk: the phase names
        // the newest line, the bar keeps the farther point.
        h.engine_line("info: flashnext: n-gram table warm: 1 bytes read in 1 ms".into()).unwrap();
        assert_eq!(h.state().load_phase, "Warming the n-gram table");
        assert_eq!(h.state().load_pct, 97);
        h.engine_line("info: flashnext: rank 1/1 loaded layer 20/48".into()).unwrap();
        assert_eq!(h.state().load_phase, "Loading layers 20/48", "the phase follows the log");
        assert_eq!(h.state().load_pct, 97, "the bar never walks back");
        // A line outside the load moves nothing.
        h.engine_line("warning: libtfgrammar.so is required".into()).unwrap();
        assert_eq!(h.state().load_phase, "Loading layers 20/48");
        // Lines after the engine is up are not the load's anymore.
        h.engine_ready().unwrap();
        assert_eq!(h.state().load_pct, 100);
        h.engine_line("info: flashnext: rank 1/1 loaded layer 1/48".into()).unwrap();
        assert_eq!(h.state().load_pct, 100, "a late line cannot rewind the bar");

        h.engine_starting(2_000).unwrap();
        assert_eq!(h.state().load_pct, 0, "a new start begins from zero");
        assert_eq!(h.state().load_started, 2_000);
        h.engine_line("info: flashnext: load: kits (kernels) 1.0 s".into()).unwrap();
        assert_eq!(h.state().load_pct, 9);
        h.stop_engine().unwrap();
        assert_eq!(h.state().load_phase, "");
        assert_eq!(h.state().load_pct, 0);
    }

    /// State saved before the picker existed loads whole: a message
    /// without `thinking` and a cell without `reasoning` fall to their
    /// defaults — the talk survives the upgrade.
    #[test]
    fn saved_state_without_the_picker_loads() {
        let m: Message = aio::serde_json::from_str(r#"{"role":"user","text":"hi"}"#).unwrap();
        assert_eq!(m.thinking, "");
        let c: Chat = aio::serde_json::from_str(r#"{"messages":[{"role":"user","text":"hi"}]}"#).unwrap();
        assert_eq!(c.reasoning, "off", "the missing pick lands on the default");
        assert_eq!(c.messages[0].text, "hi");
        assert_eq!(c.max_tokens, 16384, "the missing budget lands on the default");
        assert_eq!(c.load_phase, "Starting the engine");
        assert_eq!(c.load_pct, 0);
        assert_eq!(c.load_started, 0, "the talk survives the upgrade");
    }

    /// The GPUs: the picker's pick is kept when it still exists, replaced
    /// when it does not, and locked while the engine runs.
    #[test]
    fn a_restart_waits_for_the_old_engine() {
        let mut old = std::process::Command::new("sleep").arg("0.5").spawn().unwrap();
        let pid = old.id();
        let reaper = std::thread::spawn(move || old.wait());
        aio::rt().block_on(engine_gone(pid));
        assert!(!std::path::Path::new(&format!("/proc/{pid}")).exists(), "it returned before the end");
        assert!(reaper.join().unwrap().is_ok());
    }

    #[test]
    fn the_gpu_pick_follows_the_machine() {
        let mut t = TestCells::new();
        let h = t.seeded::<Chat>(json!({}));
        let gpus = vec![
            Gpu { index: 0, name: "A".into(), total_mib: 24576, used_mib: 0, display: false, problem: String::new() },
            Gpu { index: 1, name: "B".into(), total_mib: 24576, used_mib: 0, display: false, problem: String::new() },
        ];
        h.gpus_found(gpus.clone()).unwrap();
        assert_eq!(h.state().gpu, "0", "equally free: the first card");
        let mut desktop = gpus.clone();
        desktop[0].used_mib = 3000;
        h.gpus_found(desktop).unwrap();
        assert_eq!(h.state().gpu, "1", "no pick yet: the freest card is taken");
        let mut screen = gpus.clone();
        (screen[0].display, screen[1].used_mib) = (true, 1200);
        h.gpus_found(screen.clone()).unwrap();
        assert_eq!(h.state().gpu, "1", "a little less free, but no desktop on it");
        screen[1].used_mib = 9000;
        h.gpus_found(screen).unwrap();
        assert_eq!(h.state().gpu, "0", "only the display's card holds the whole model");
        h.pick_gpu("0".into()).unwrap();
        h.gpus_found(gpus.clone()).unwrap();
        assert_eq!(h.state().gpu, "0", "the person's pick is kept");
        h.pick_gpu("1".into()).unwrap();
        assert_eq!(h.state().gpu, "1");
        assert!(h.pick_gpu("7".into()).is_err(), "no such GPU");
        h.gpus_found(vec![gpus[0].clone()]).unwrap();
        assert_eq!(h.state().gpu, "0", "the pick fell off the machine");
        h.gpus_found(vec![]).unwrap();
        assert_eq!(h.state().gpus.len(), 1, "an empty answer keeps the list");
        h.engine_ready().unwrap();
        assert!(h.pick_gpu("0".into()).is_err(), "the engine runs: the picker is locked");
    }

    /// What people have saved opens in the next release too: a field that
    /// changes shape or name shows here first.
    #[test]
    fn the_saved_shape_holds() {
        aio::testing::saved_shape("saved-shape.json").cell::<Chat>().check();
    }

    /// Boot cleans what cannot have survived: a state saved mid-reply or
    /// mid-engine does not wake the window into a dead engine. (The boot's
    /// prepare ask is a schedule; nothing here advances the clock, so no
    /// effect runs.)
    #[test]
    fn the_boot_wakes_into_a_quiet_window() {
        let mut t = TestCells::new();
        let h = t.seeded::<Chat>(json!({
            "engine": "ready", "busy": true, "error": "old failure", "draft": "keep me",
            "dl": "fetching", "dl_got": 999, "preparing": true
        }));
        assert_eq!(h.state().engine, STOPPED);
        assert!(!h.state().busy);
        assert_eq!(h.state().error, None);
        assert_eq!(h.state().draft, "keep me", "the talk stays");
        assert_eq!(h.state().dl, DL_IDLE);
        assert_eq!(h.state().dl_got, 0);
        assert!(!h.state().preparing);
    }

    /// The history window keeps the tail: a long talk never overflows it.
    #[test]
    fn the_history_window_keeps_the_tail() {
        let msgs: Vec<Message> = (0..60).map(|i| Message::user(format!("m{i}"))).collect();
        let tail = recent(&msgs[..50]);
        assert_eq!(tail.first().unwrap().text, "m20", "the window starts on a step");
        assert_eq!(tail.last().unwrap().text, "m49");
        assert_eq!(recent(&msgs[..40]).len(), HISTORY, "a full window is the most");
        assert_eq!(recent(&msgs[..41]).first().unwrap().text, "m20", "one past it, the start steps");
        assert_eq!(recent(&msgs[..59]).first().unwrap().text, "m20", "and holds: the prefix cache stays warm");
        let few = vec![Message::user("only".into())];
        assert_eq!(recent(&few).len(), 1);
    }

    /// The window, drawn: a ready engine with a reply in flight shows
    /// its life — the talk, the speed, the stop, the endpoint — and sends
    /// nothing. (Boot's wake is covered by `the_boot_wakes_into_a_quiet_window`:
    /// TestUi seeds the source after the cell went live.)
    #[test]
    fn the_window_shows_the_engine_and_the_chat() {
        let mut ui = Mount::default()
            .before(|| {
                *HANDLE.write() = seeded_source(json!({
                    "engine": "ready",
                    "busy": true,
                    "messages": [
                        { "role": "user", "text": "hi" },
                        { "role": "assistant", "text": "Hello!", "thinking": "Hmm…" }
                    ],
                    "last_tokens": 12,
                    "last_ms": 400,
                    "last_ttft_ms": 90,
                    "speeds": [200, 300],
                    "gpus": [
                        { "index": 0, "name": "RTX A", "total_mib": 24576, "used_mib": 1024 },
                        { "index": 1, "name": "RTX B", "total_mib": 24576, "used_mib": 2048 }
                    ],
                    "gpu": "1",
                    "mode": "hybrid",
                    "vram_mib": 15696,
                    "ram_mib": 23588
                }))
            })
            .app(App);
        assert_eq!(ui.text("engine"), READY);
        assert_eq!(ui.text("mode"), "Hybrid", "the mode is plain to see");
        assert_eq!(ui.text("vram"), "VRAM 15.3 GB");
        assert_eq!(ui.text("ram"), "RAM 23.0 GB");
        assert!(ui.present("stop"), "the reply can be cut");
        ui.type_text("draft", "again");
        assert!(!ui.present("send"), "busy: one request at a time — the stop holds the send's place");
        assert!(ui.present("css=.chat [data-t=clear]"), "Clear sits with the talk it empties");
        assert!(ui.disabled("clear"), "busy: the talk stays");
        assert_eq!(ui.text("speed-num"), "300", "the last reply's speed, big");
        assert_eq!(ui.count(".chart .bar"), 2, "one bar per reply");
        assert!(ui.text("speed-meta").contains("best 300"), "the history reads");
        assert_eq!(ui.value("gpu"), "1", "the picked GPU shows");
        assert_eq!(ui.text("css=.seg [aria-checked=true]"), "Off", "the recipe's default shows");
        assert_eq!(ui.count(".msg .thinking"), 1, "what it thought shows beside the answer");
        assert!(ui.text("api-url").contains("/v1"), "the endpoint any client uses");
        assert!(ui.text("api-model").contains("Qwen4-35B-A3B-FITQ-4.00bpw"));
        assert!(!ui.text("api-ollama").contains("/v1"), "an Ollama client takes the bare address");
        ui.click("api-url");
        assert!(ui.text("api-url").contains('✓'), "a press copies it, and says so");
        assert!(!ui.text("api-model").contains('✓'), "only what was pressed");
        assert!(!ui.present("load"), "no load bar once the engine is up");
        assert_eq!(ui.value("max-tokens"), "16384", "the answer budget shows");
    }

    /// The window mid-download: the card names the file, shows the plan's
    /// progress and offers the cut; the chat waits below it.
    #[test]
    fn the_window_shows_the_download() {
        let ui = Mount::default()
            .before(|| {
                *HANDLE.write() = seeded_source(json!({
                    "preparing": true,
                    "dl": "fetching",
                    "dl_item": "model.fitq",
                    "dl_got": 20_000_000_000u64,
                    "dl_rate": 8_000_000.0,
                    "gpus": [
                        { "index": 0, "name": "RTX A", "total_mib": 24576, "used_mib": 1024 }
                    ],
                    "gpu": "0"
                }))
            })
            .app(App);
        assert!(ui.present("prepare"), "the download card shows");
        let head = ui.text("prepare");
        assert!(head.contains("model.fitq"), "{head}");
        assert!(head.contains("20.00 GB of 40.54 GB"), "{head}");
        assert!(head.contains("8.0 MB/s"), "{head}");
        assert!(ui.present("dl-cancel"), "it can be cut");
        assert!(ui.disabled("send"), "no chat until the engine is up");
        assert!(!ui.present("api"), "the endpoint shows once it runs");
    }

    /// The window's cards follow the state *after* mount, the way the live
    /// app's download and engine do: a hole re-runs when what it read
    /// commits, so the card and the buttons appear on the change, not only
    /// at mount. (The body-level `let x = signal.with()` this replaces froze
    /// each condition at mount, so a card that began life hidden never
    /// showed — the bug the live download smoke caught.)
    #[test]
    fn the_window_follows_the_state_after_mount() {
        let mut ui = Mount::default()
            .before(|| *HANDLE.write() = seeded_source(json!({ "preparing": false, "dl": "idle" })))
            .app(App);
        assert!(!ui.present("prepare"), "nothing is downloading yet");
        assert!(!ui.present("clear"), "no talk: nothing to clear");
        assert!(ui.present("start-engine"), "Start is offered while idle");
        assert!(!ui.present("stop-engine"), "no engine to stop yet");
        assert!(!ui.present("load"), "no load bar while the engine sleeps");

        // The plan begins: dl -> fetching, preparing -> true, committed as
        // an effect would. The download card must appear, Start must yield.
        ui.run(|| {
            *HANDLE.write() = seeded_source(json!({
                "preparing": true, "dl": "fetching", "dl_item": "model.fitq",
                "dl_got": 1_000_000_000u64, "dl_rate": 8_000_000.0
            }));
        });
        assert!(ui.present("prepare"), "the download card appears when the plan starts");
        assert!(ui.text("prepare").contains("model.fitq"), "{}", ui.text("prepare"));
        assert!(!ui.present("start-engine"), "Start yields to the download");

        // The engine begins: dl -> idle, engine -> starting. The Stop button
        // must appear (the `starting` hole re-runs), Start stays away.
        ui.run(|| {
            *HANDLE.write() =
                seeded_source(json!({ "preparing": true, "dl": "idle", "engine": "starting" }));
        });
        assert!(!ui.present("prepare"), "the download card retires");
        assert!(ui.present("stop-engine"), "Stop appears as the engine starts");
        assert_eq!(ui.text("engine"), STARTING, "the engine's state reads");
        assert!(!ui.present("start-engine"), "Start stays away while it starts");
        assert!(ui.present("load"), "the load bar shows while the engine starts");
        assert_eq!(ui.text("load-phase"), "Starting the engine");

        // The log is there for who asks for it.
        let loading = |show: bool| json!({ "engine": "starting", "engine_log": ["info: loading"], "show_log": show });
        ui.run(|| *HANDLE.write() = seeded_source(loading(false)));
        assert!(ui.present("log-toggle") && !ui.present("engine-log"), "hidden until asked for");
        ui.run(|| *HANDLE.write() = seeded_source(loading(true)));
        assert_eq!(ui.text("engine-log"), "info: loading");
    }
}