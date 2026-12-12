//! Qwen FITQ: one page, one model — Qwen4-35B-A3B FITQ 4.00 bpw served by
//! TensorFold (DFlash2 drafter + suffix drafting) on a GPU the user picks.
//!
//! Out of the box: at boot the app checks the model files, downloads what
//! is missing (resumable, SHA-256 verified), then brings the engine up.
//! The window shows the speed of every reply as a big number and a chart,
//! the chat itself, and the OpenAI-compatible endpoint any client can use.
//!
//! The cell is the state: the messages, the draft, the engine's life, the
//! download's progress, the GPUs and the last replies' speed. Everything
//! that touches the world — downloading, starting the engine, streaming a
//! reply, asking nvidia-smi — is an effect around it.
use aio::kit::{Alert, Button, EmptyState, Field, Input, Opt, Progress, Select, Size, Spinner, Textarea, Tone, use_interval, Variant};
use aio::prelude::*;
use aio::ui::prelude::*;
use std::io::{BufRead, Read};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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
}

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

/// How many of the conversation's messages go to the server: the last
/// turns, never the whole file — 32K context is a window, not a disk.
const HISTORY: usize = 40;

/// How many replies' speeds the chart keeps.
const SPEED_HISTORY: usize = 24;

/// The tail of a conversation that fits the window.
fn recent(history: &[Message]) -> &[Message] {
    if history.len() > HISTORY {
        &history[history.len() - HISTORY..]
    } else {
        history
    }
}

/// The model plan: every file the engine needs, in download order — the
/// small pack files, then the drafter, then the 40 GB pack last, so a
/// cancel near the end costs the least. Sizes and SHA-256s are pinned by
/// the recipe's ENGINE_PIN.json; a file whose size matches is trusted,
/// one this run downloads is hashed before the engine may use it.
struct Asset {
    repo: &'static str,
    name: &'static str,
    bytes: u64,
    sha: &'static str,
    pack: bool,
}

impl Asset {
    fn url(&self) -> String {
        format!("{}/{}", self.repo, self.name)
    }
}

const PACK_REPO: &str = "https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw/resolve/main";
const DRAFT_REPO: &str = "https://huggingface.co/aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/resolve/main";

fn plan() -> Vec<Asset> {
    vec![
        Asset { repo: PACK_REPO, name: "config.json", bytes: 3_831, sha: "", pack: true },
        Asset { repo: PACK_REPO, name: "tokenizer.json", bytes: 13_305_274, sha: "", pack: true },
        Asset { repo: PACK_REPO, name: "chat_template.jinja", bytes: 11_897, sha: "", pack: true },
        Asset { repo: PACK_REPO, name: "tokenizer_config.json", bytes: 7_334, sha: "", pack: true },
        Asset { repo: PACK_REPO, name: "model.fitq.sha256", bytes: 77, sha: "", pack: true },
        // The engine refuses a pack whose meta.source_files siblings are
        // absent beside the weights (only fitq_stats.json may be absent):
        // every one of them ships with the pack.
        Asset { repo: PACK_REPO, name: "LICENSE", bytes: 11_544, sha: "", pack: true },
        Asset { repo: PACK_REPO, name: "encoding_qwen4.py", bytes: 32_745, sha: "", pack: true },
        Asset { repo: PACK_REPO, name: "generation_config.json", bytes: 201, sha: "", pack: true },
        Asset { repo: PACK_REPO, name: "preprocessor_config.json", bytes: 476, sha: "", pack: true },
        Asset { repo: PACK_REPO, name: "processing_qwen4.py", bytes: 31_336, sha: "", pack: true },
        Asset { repo: PACK_REPO, name: "processor_config.json", bytes: 132, sha: "", pack: true },
        Asset { repo: PACK_REPO, name: "qwen4_detector.py", bytes: 7_781, sha: "", pack: true },
        Asset { repo: PACK_REPO, name: "tiktoken.model", bytes: 4_827_458, sha: "", pack: true },
        Asset { repo: PACK_REPO, name: "tokenization_qwen4.py", bytes: 14_766, sha: "", pack: true },
        Asset { repo: PACK_REPO, name: "video_preprocessor_config.json", bytes: 471, sha: "", pack: true },
        Asset { repo: DRAFT_REPO, name: "config.json", bytes: 2_072, sha: "", pack: false },
        Asset { repo: DRAFT_REPO, name: "drafter.fitq.sha256", bytes: 79, sha: "", pack: false },
        Asset { repo: DRAFT_REPO, name: "drafter.fitq", bytes: 455_691_840, sha: "47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2", pack: false },
        Asset { repo: PACK_REPO, name: "model.fitq", bytes: 39_960_516_608, sha: "1197886db8cc168643509cd2ab92762ff9b76936d09a872a943ed1a69244b796", pack: true },
    ]
}

/// Every byte of the plan: the progress bar's whole.
const DL_TOTAL: u64 = 40_434_465_922;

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
    /// Every plan file is in place: the engine may start.
    pub model_ready: bool,
    /// The prepare flow (download, then engine) is running.
    pub preparing: bool,
    /// The machine's GPUs, as nvidia-smi says, and the picked one.
    pub gpus: Vec<Gpu>,
    #[default("0")]
    pub gpu: String,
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
}

/// Where the engine and the model live: every piece overridable with an
/// environment variable, the defaults the FITQ recipes use. Resolved
/// inside effects (methods never touch the world). The GPU comes from
/// the window's picker, not from an environment variable.
struct EngineCfg {
    bin: String,
    model: String,
    drafter: String,
    host: String,
    port: u16,
    model_id: String,
}

impl EngineCfg {
    fn resolve() -> Self {
        let bin = std::env::var("QWEN_FITQ_ENGINE_BIN").unwrap_or_else(|_| {
            aio::paths::user_home()
                .join("Qwen4-TensorFold-FITQ/engine/TensorFold/out/native/bin/tensorfold-native")
                .display()
                .to_string()
        });
        Self {
            bin,
            model: std::env::var("QWEN_FITQ_MODEL_DIR")
                .unwrap_or_else(|_| "/opt/models/fitq/Qwen4-35B-A3B-FITQ-4.00bpw".into()),
            drafter: std::env::var("QWEN_FITQ_DRAFTER_DIR")
                .unwrap_or_else(|_| "/opt/models/fitq/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw".into()),
            host: std::env::var("QWEN_FITQ_HOST").unwrap_or_else(|_| "127.0.0.1".into()),
            port: std::env::var("QWEN_FITQ_PORT").ok().and_then(|p| p.parse().ok()).unwrap_or(8000),
            model_id: std::env::var("QWEN_FITQ_MODEL_ID")
                .unwrap_or_else(|_| "Qwen4-35B-A3B-FITQ-4.00bpw".into()),
        }
    }

    /// What a client connects to: this app always serves its own machine.
    fn base(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }
}

/// What one SSE line said, when it said something the stream must act on.
#[derive(Debug, PartialEq)]
enum SseEvent {
    Error(String),
    Done,
}

/// Parses one SSE line; the answer's tokens go into `batch` and the
/// reasoning's into `thinking`, so the window gets a call every ~24
/// characters per channel, not every token, and the server's own
/// completion count into `tokens`. Pure: the tests feed it real chunks.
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
    let mut first_think = true;
    let mut first = true;
    loop {
        if STREAM_GEN.load(Ordering::Relaxed) != epoch {
            break; // stopped mid-reply: drop the reader, free the server
        }
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        if let Some(SseEvent::Error(msg)) = sse_line(&line, &mut think, &mut batch, &mut tokens) {
            return Err(msg);
        }
        // The first batch of each channel goes at once: the reply starts
        // moving, and the window's first-token time stays honest.
        if (first_think && !think.is_empty()) || (!first_think && think.len() >= 24) {
            first_think = false;
            let take = std::mem::take(&mut think);
            _ = h.delta_thinking(take);
        }
        if (first && !batch.is_empty()) || (!first && batch.len() >= 24) {
            first = false;
            let take = std::mem::take(&mut batch);
            _ = h.delta(take);
        }
    }
    if !think.is_empty() {
        let take = std::mem::take(&mut think);
        _ = h.delta_thinking(take);
    }
    if !batch.is_empty() {
        let take = std::mem::take(&mut batch);
        _ = h.delta(take);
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

/// nvidia-smi's CSV into GPUs: "0, NVIDIA RTX PRO 4000 Blackwell, 24576, 1024".
/// Pure; a line that does not parse is skipped, and no GPU at all is an
/// empty list (the picker stays hidden, the engine keeps its default).
fn parse_nvidia_smi(out: &str) -> Vec<Gpu> {
    out.lines()
        .filter_map(|line| {
            let f: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
            if f.len() < 4 {
                return None;
            }
            Some(Gpu {
                index: f[0].parse().ok()?,
                name: f[1].into(),
                total_mib: f[2].parse().ok()?,
                used_mib: f[3].parse().ok()?,
            })
        })
        .collect()
}

/// The machine's GPUs, one question to nvidia-smi. Blocking.
fn query_gpus() -> Vec<Gpu> {
    match std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=index,name,memory.total,memory.used", "--format=csv,noheader,nounits"])
        .output()
    {
        Ok(o) if o.status.success() => parse_nvidia_smi(&String::from_utf8_lossy(&o.stdout)),
        _ => vec![],
    }
}

/// One line of the picker: "GPU 0 · RTX PRO 4000 Blackwell · 22.5 GB free".
fn gpu_label(g: &Gpu) -> String {
    let mut s = format!("GPU {} · {}", g.index, g.name);
    if g.total_mib > 0 {
        let free = g.total_mib.saturating_sub(g.used_mib) as f64 / 1024.0;
        s.push_str(&format!(" · {free:.1} GB free"));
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

/// The download card's line: "12.00 GB of 40.43 GB · 8.0 MB/s · ~1 h left".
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

/// A file this run downloaded: its name, its path and the SHA-256 it must
/// match before the engine may use it.
type Fresh = (String, std::path::PathBuf, String);

/// The download's end: cancelled by the user, or complete with the list
/// of files freshly downloaded (and so hashed).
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
) -> Result<bool, String> {
    let start = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    _ = h.dl_tick(a.name.to_string(), base_done + start, 0.0);
    let mut req = agent.get(a.url().as_str());
    if start > 0 {
        req = req.header("range", format!("bytes={start}-"));
    }
    let mut res = req.call().map_err(|e| format!("{}: {e}", a.name))?;
    let status = res.status();
    if status != 200 && status != 206 {
        let text = res.body_mut().read_to_string().unwrap_or_default();
        return Err(format!("HTTP {status}: {}", text.trim()));
    }
    let appending = status == 206; // else the Range was ignored: write from zero
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(appending)
        .truncate(!appending)
        .open(path)
        .map_err(|e| format!("{}: {e}", a.name))?;
    let mut reader = std::io::BufReader::new(res.into_body().into_reader());
    let mut buf = vec![0u8; 1 << 18];
    let mut written = if appending { start } else { 0 };
    let mut last_t = Instant::now();
    let mut last_w = written;
    let mut rate = 0.0f64;
    loop {
        if PREP_GEN.load(Ordering::Relaxed) != epoch {
            return Ok(false); // cancelled: the file stays, the next run resumes it
        }
        let n = reader.read(&mut buf).map_err(|e| format!("{}: {e}", a.name))?;
        if n == 0 {
            break;
        }
        std::io::Write::write_all(&mut file, &buf[..n]).map_err(|e| format!("{}: {e}", a.name))?;
        written += n as u64;
        let now = Instant::now();
        if now.duration_since(last_t).as_millis() >= 400 {
            rate = (written - last_w) as f64 / now.duration_since(last_t).as_secs_f64().max(0.001);
            last_t = now;
            last_w = written;
            _ = h.dl_tick(a.name.to_string(), base_done + written, rate);
        }
    }
    std::io::Write::flush(&mut file).map_err(|e| format!("{}: {e}", a.name))?;
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    if size != a.bytes {
        return Err(format!("{}: {} bytes on disk, {} expected", a.name, size, a.bytes));
    }
    _ = h.dl_tick(a.name.to_string(), base_done + a.bytes, rate);
    Ok(true)
}

/// The whole plan, in order: skip what is already in place at its pinned
/// size, fetch what is missing (three attempts, resuming), and report the
/// freshly downloaded files for hashing. Cancelling leaves the partial
/// file: the next run picks up where this one stopped. Blocking.
fn run_plan(
    model_dir: &str,
    draft_dir: &str,
    epoch: u64,
    h: &aio::Handle<Chat>,
) -> Result<PlanDone, String> {
    let cfg = aio::ureq::Agent::config_builder()
        .timeout_global(None)
        .timeout_per_read(Some(Duration::from_secs(120)))
        .build();
    let agent = aio::capabilities::agent("qwen-fitq", cfg);
    let mut done_bytes = 0u64;
    let mut fresh: Vec<Fresh> = vec![];
    let mut fetching = false;
    for a in plan().iter() {
        if PREP_GEN.load(Ordering::Relaxed) != epoch {
            return Ok(PlanDone::Cancelled);
        }
        let dir = std::path::Path::new(if a.pack { model_dir } else { draft_dir });
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let path = dir.join(a.name);
        let existing = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        if existing == a.bytes {
            done_bytes += a.bytes;
            if fetching {
                _ = h.dl_tick(a.name.to_string(), done_bytes, 0.0);
            }
            continue;
        }
        if existing > a.bytes {
            let _ = std::fs::remove_file(&path); // larger than the pin: not this file
        }
        if !fetching {
            fetching = true;
            _ = h.prepare_fetching();
        }
        let mut err = String::new();
        let mut got_it = false;
        for attempt in 0..3 {
            if PREP_GEN.load(Ordering::Relaxed) != epoch {
                return Ok(PlanDone::Cancelled);
            }
            match fetch_one(&agent, a, &path, done_bytes, epoch, h) {
                Ok(true) => {
                    got_it = true;
                    break;
                }
                Ok(false) => return Ok(PlanDone::Cancelled),
                Err(e) => {
                    err = e;
                    if attempt < 2 {
                        std::thread::sleep(Duration::from_secs(2));
                    }
                }
            }
        }
        if !got_it {
            return Err(format!("{}: {err}", a.name));
        }
        done_bytes += a.bytes;
        if !a.sha.is_empty() {
            fresh.push((a.name.to_string(), path, a.sha.to_string()));
        }
    }
    Ok(PlanDone::Complete(fresh))
}

/// Hashes what this run downloaded, as it reads it back. A mismatch
/// removes the file: the retry downloads it again from nothing.
fn verify_fresh(fresh: &[Fresh]) -> Result<(), String> {
    for (name, path, sha) in fresh {
        let file = std::fs::File::open(path).map_err(|e| format!("{name}: {e}"))?;
        let mut reader = std::io::BufReader::with_capacity(1 << 20, file);
        let mut hasher = aio::sha256::Sha256::new();
        std::io::copy(&mut reader, &mut hasher).map_err(|e| format!("{name}: {e}"))?;
        let got = aio::sha256::hex(&hasher.finalize());
        if got != *sha {
            let _ = std::fs::remove_file(path);
            return Err(format!(
                "{name} failed its SHA-256 check — the file was removed; press Start to download it again"
            ));
        }
    }
    Ok(())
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
        let history = recent(&self.messages[..self.messages.len() - 1]).to_vec();
        let reasoning = self.reasoning.clone();
        let max_tokens = self.max_tokens;
        let epoch = STREAM_GEN.fetch_add(1, Ordering::Relaxed) + 1;
        cx.run(Effect::new("chat", move |h: Handle<Chat>| async move {
            let cfg = EngineCfg::resolve();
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
        let tps = tokens.saturating_mul(1000) / self.last_ms;
        push_speed(&mut self.speeds, tps);
    }

    /// The stream broke: what the window shows, the partial reply stays.
    pub fn chat_failed(&mut self, msg: String) {
        self.busy = false;
        self.error = Some(msg);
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
        self.model_ready = false;
        self.preparing = false;
        let _ = cx.after("boot-prepare", 400, "boot_prepare", ());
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

    /// The boot's ask, one beat after the window settles.
    pub fn boot_prepare(&mut self, cx: &Cx) {
        _ = self.refresh_gpus(cx);
        let _ = self.start_prepare(cx);
    }

    /// The GPUs, fresh from nvidia-smi: the picker's options.
    pub fn refresh_gpus(&mut self, cx: &Cx) -> aio::Result {
        cx.run(Effect::new("gpus", move |h: Handle<Chat>| async move {
            let list = aio::rt().spawn_blocking(query_gpus).await.unwrap_or_default();
            _ = h.gpus_found(list);
        }));
        Ok(())
    }

    /// What nvidia-smi said: the picker's options, and the pick kept when
    /// it still exists.
    pub fn gpus_found(&mut self, list: Vec<Gpu>) {
        if list.is_empty() {
            return;
        }
        self.gpus = list;
        if !self.gpus.iter().any(|g| g.index.to_string() == self.gpu) {
            self.gpu = self.gpus.first().map(|g| g.index.to_string()).unwrap_or_else(|| self.gpu.clone());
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
    /// — the 32K context is the hard bound above, and a floor keeps a stray
    /// zero from starving every reply. Garbage changes nothing.
    pub fn set_max_tokens(&mut self, value: String) {
        if let Ok(n) = value.trim().parse::<u32>() {
            self.max_tokens = n.clamp(256, 32768);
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
        cx.run(Effect::new("prepare", move |h: Handle<Chat>| async move {
            let cfg = EngineCfg::resolve();
            if !std::path::Path::new(&cfg.bin).is_file() {
                _ = h.prepare_failed(format!(
                    "engine binary not found at {} — build the pinned engine first (the recipe's README)",
                    cfg.bin
                ));
                return;
            }
            // A beat for a cancelled downloader to let go of its file.
            aio::time::sleep(Duration::from_millis(120)).await;
            let (model_dir, draft_dir) = (cfg.model.clone(), cfg.drafter.clone());
            let h_dl = h.clone();
            let planned =
                aio::rt().spawn_blocking(move || run_plan(&model_dir, &draft_dir, epoch, &h_dl)).await;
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
                let names = fresh.iter().map(|(n, _, _)| n.clone()).collect::<Vec<_>>().join(", ");
                _ = h.prepare_verifying(names);
                let hashed = aio::rt().spawn_blocking(move || verify_fresh(&fresh)).await;
                match hashed {
                    Ok(Ok(())) => {}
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
            let starting = Arc::new(AtomicBool::new(true));
            let h_log = h.clone();
            let quiet = starting.clone();
            // The bar's clock: wall-clock ms now — an effect has no `Cx`,
            // and the cell wants a time that means the same everywhere.
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_millis() as i64);
            _ = h.engine_starting(now);
            // The reply's answer quota (each request's max_tokens) is kept
            // aside: reasoning gets its own, larger room on top of it,
            // clamped by the window — a deep think can never starve the
            // answer to nothing, and a loop cannot run forever.
            let cmd = aio::process::Command::new(&cfg.bin)
                .args([
                    "serve",
                    cfg.model.as_str(),
                    "--backend",
                    "cuda",
                    "--drafter",
                    cfg.drafter.as_str(),
                    "--context",
                    "32768",
                    "--parallel",
                    "1",
                    "--kv-cache",
                    "fp8",
                    "--thinking-reserve",
                    "16384",
                    "--host",
                    cfg.host.as_str(),
                    "--port",
                    &cfg.port.to_string(),
                ])
                .env("TF_DFLASH2_SUFFIX", "1")
                .env("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
                .env("CUDA_VISIBLE_DEVICES", gpu.as_str())
                .on_line(move |l, _| {
                    if quiet.load(Ordering::Relaxed) {
                        _ = h_log.engine_line(l.to_string());
                    }
                });
            match cmd.spawn() {
                Ok(mut child) => {
                    // Up to 20 minutes: a 40 GB pack loads from disk into
                    // VRAM. An engine that dies early says why in its log
                    // lines (the window keeps the last ones), and Stop
                    // works at any moment — the wait is never a trap.
                    let url = format!("{}/health", cfg.base());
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
                        if let Ok(body) = aio::fetch(&url).await
                            && health_ok(&body) {
                                ready = true;
                                break;
                            }
                    }
                    starting.store(false, Ordering::Relaxed);
                    if let Some(why) = died {
                        _ = h.engine_exited(why);
                        return;
                    }
                    if !ready {
                        _ = h.engine_failed("no healthy server within 20 min — see the engine log".to_string());
                        return;
                    }
                    _ = h.engine_ready();
                    // Held from here on: the effect lives while the engine
                    // does. A stop (or the app's end) drops it, and its tree
                    // with it — never a process match.
                    match child.wait().await {
                        Ok(status) => _ = h.engine_exited(format!("engine exited: {status}")),
                        Err(e) => _ = h.engine_exited(format!("engine could not be waited on: {e}")),
                    }
                }
                Err(e) => {
                    starting.store(false, Ordering::Relaxed);
                    _ = h.engine_failed(format!("could not start the engine: {e}"));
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

    /// Stops the engine: the prepare effect's drop kills its whole tree.
    pub fn stop_engine(&mut self, cx: &Cx) {
        cx.abort("prepare");
        PREP_GEN.fetch_add(1, Ordering::Relaxed);
        if self.engine != STOPPED {
            self.engine = STOPPED.into();
            self.engine_log = vec![];
            self.load_phase = String::new();
            self.load_pct = 0;
        }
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
        self.model_ready = true;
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

    pub fn engine_ready(&mut self) {
        self.engine = READY.into();
        self.load_pct = 100;
    }

    pub fn engine_failed(&mut self, msg: String) {
        self.engine = FAILED.into();
        self.preparing = false;
        self.error = Some(msg);
    }

    pub fn engine_exited(&mut self, msg: String) {
        self.engine = STOPPED.into();
        self.preparing = false;
        self.error = Some(msg);
    }
}

aio::client!(Chat, chat);

/// The window: the engine's life and the GPUs on top, the speed of the
/// last replies, the plan's card while it prepares, the conversation,
/// the composer, and the endpoint any OpenAI client can use.
#[component]
pub fn App() -> View {
    use_live();
    let theme = aio::theme!();
    rsx! {
        style { {aio::use_css!(aio::ui::scheme(), &theme; "assets/style.css")} }
        main { class: "container",
            Header {}
            SpeedBar {}
            PrepareCard {}
            Conversation {}
            Composer {}
            ApiStrip {}
        }
    }
}

#[component]
fn Header() -> View {
    let engine = part(|c| &c.engine);
    let log = part(|c| &c.engine_log);
    let busy = part(|c| &c.busy);
    let dl = part(|c| &c.dl);
    let preparing = part(|c| &c.preparing);
    let logtext = memo(move || log.with(|l| l.join("\n")));
    // Each condition is a memo read inside its `if` hole, so the button
    // appears when the state changes after mount — not just at mount.
    let starting = memo(move || engine.with(|e| e == STARTING));
    let ready = memo(move || engine.with(|e| e == READY));
    let fetching = memo(move || dl.with(|d| d == DL_FETCHING || d == DL_VERIFYING));
    let show_start =
        memo(move || !starting.get() && !ready.get() && !fetching.get() && !preparing.with(|p| *p));
    rsx! {
        header { class: "top",
            div { class: "title-row",
                h1 { "Qwen FITQ" }
                span { class: "badge", "experimental" }
                span { class: "model-note", "Qwen4 35B-A3B · FITQ 4.00 bpw · DFlash2" }
                div { class: "top-actions",
                    GpuPicker {}
                    ReasoningPicker {}
                    MaxTokensPicker {}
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
                            onclick: move |_| _ = act!(stop_engine()), "Stop engine" }
                    }
                    if show_start.get() {
                        Button { "data-t": "start-engine", variant: Variant::Primary, size: Size::Sm,
                            disabled: busy.get(), onclick: move |_| _ = act!(start_prepare()), "Start" }
                    }
                }
            }
            LoadBar {}
            if !logtext.get().is_empty() {
                pre { class: "engine-log", "data-t": "engine-log", "{logtext}" }
            }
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
            section { class: "load", "data-t": "load",
                div { class: "load-head",
                    strong { "data-t": "load-phase", "{phase.get()}" }
                    span { class: "load-line", "data-t": "load-elapsed", "{elapsed.get()}" }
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
            div { class: "gpu-pick",
                Field { label: "GPU",
                    Select { "data-t": "gpu", "aria-label": "GPU", value: gpu.get(), disabled: locked.get(),
                        onchange: move |v| _ = act!(pick_gpu(v)), options: options.get() } }
                Button { "data-t": "gpus-refresh", "aria-label": "Refresh GPUs",
                    variant: Variant::Ghost, size: Size::Sm,
                    onclick: move |_| _ = act!(refresh_gpus()), "↻" }
            }
        }
    }
}

/// The picker's four choices: the template's efforts, in order.
fn reasoning_options() -> Vec<Opt> {
    [("off", "Off"), ("low", "Low"), ("high", "High"), ("xhigh", "XHigh")]
        .iter()
        .map(|(value, label)| Opt { label: (*label).into(), ..Opt::from(value.to_string()) })
        .collect()
}

/// The reasoning picker: how deeply the model thinks before answering.
/// Off is the recipe's default; a level trades answer time for depth.
#[component]
fn ReasoningPicker() -> View {
    let reasoning = part(|c| &c.reasoning);
    rsx! {
        div { class: "reason-pick",
            Field { label: "Reasoning",
                Select { "data-t": "reasoning", "aria-label": "Reasoning", value: reasoning.get(),
                    onchange: move |v| _ = act!(pick_reasoning(v)), options: reasoning_options() } } }
    }
}

/// The answer budget: max_tokens limits the reply's answer — the engine's
/// thinking reserve gives reasoning its own, larger room. Typed numbers
/// clamp into 256..=32768; the field shows what the next reply will use.
#[component]
fn MaxTokensPicker() -> View {
    let max_tokens = part(|c| &c.max_tokens);
    let text = memo(move || max_tokens.get().to_string());
    rsx! {
        div { class: "tokens-pick",
            Field { label: "Max tokens",
                Input { "data-t": "max-tokens", "aria-label": "Max tokens", r#type: "number",
                    "min": "256", "max": "32768",
                    value: Some(text.get()),
                    onchange: move |v| _ = act!(set_max_tokens(v)) } } }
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
    let big = memo(move || {
        let v = last.get();
        if v > 0 { v.to_string() } else { "—".into() }
    });
    let best = memo(move || speeds.with(|s| s.iter().copied().max().unwrap_or(0)));
    let avg = memo(move || speeds.with(|s| if s.is_empty() { 0 } else { s.iter().sum::<u64>() / s.len() as u64 }));
    let bars = memo(move || speeds.with(|s| chart_bars(s)));
    let count = memo(move || speeds.with(|s| s.len()));
    rsx! {
        section { class: "speedbar", "data-t": "speedbar",
            div { class: "speed-now",
                span { class: "speed-num", "data-t": "speed-num", "{big.get()}" }
                span { class: "speed-unit", "tok/s" }
            }
            div { class: "speed-side",
                div { class: "chart", "data-t": "chart",
                    for (i, (v, style)) in bars.get().into_iter().enumerate() {
                        div { key: "{i}", class: "bar", style: "{style}", title: "{v} tok/s" }
                    } }
                div { class: "speed-meta", "data-t": "speed-meta",
                    if count.get() == 0 {
                        "the speed of each reply shows here"
                    } else if busy.get() {
                        "generating… · best {best.get()} · avg {avg.get()}"
                    } else {
                        "best {best.get()} · avg {avg.get()} · last {tokens.get()} tokens in {ms.get()} ms · first token {ttft.get()} ms"
                    } }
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
            section { class: "prepare", "data-t": "prepare-checking",
                Spinner { label: "checking the model files…" } }
        }
        if fetching.get() {
            section { class: "prepare", "data-t": "prepare",
                div { class: "prepare-head",
                    strong { "Downloading {item.get()}" }
                    span { class: "prepare-line", "data-t": "prepare-line", "{line.get()}" }
                }
                Progress { value: Some(pct.get()), max: 100.0, show_value: false }
                Button { "data-t": "dl-cancel-card", variant: Variant::Ghost, size: Size::Sm,
                    onclick: move |_| _ = act!(cancel_download()), "Cancel" } }
        }
        if verifying.get() {
            section { class: "prepare", "data-t": "prepare-verify",
                div { class: "prepare-head",
                    strong { "Verifying {item.get()}" }
                    span { class: "prepare-line", "SHA-256 — under a minute" } }
                Progress { value: None, max: 100.0, show_value: false } }
        }
        if paused.get() {
            section { class: "prepare", "data-t": "prepare-paused",
                span { "Paused at {} — {}", human_bytes(got.get()), pct_text(pct.get()) }
                Button { "data-t": "dl-resume", variant: Variant::Primary, size: Size::Sm,
                    onclick: move |_| _ = act!(start_prepare()), "Resume" } }
        }
    }
}

fn pct_text(pct: f64) -> String {
    format!("{:.0}%", pct)
}

#[component]
fn Conversation() -> View {
    let messages = part(|c| &c.messages);
    let busy = part(|c| &c.busy);
    let error = part(|c| &c.error);
    let end = memo(move || messages.with(|m| match m.last() {
        Some(x) => format!("{}-{}-{}", m.len(), x.thinking.len(), x.text.len()),
        None => format!("{}-0-0", m.len()),
    }));
    rsx! {
        section { class: "chat", "data-t": "chat",
            if messages.with(|m| m.is_empty()) {
                EmptyState { title: "No conversation yet",
                    description: "The model prepares itself when you start the app — chat unlocks when the engine is ready." }
            }
            div { class: "messages",
                for (i, m) in messages.get().into_iter().enumerate() {
                    Bubble { key: "{i}", m: m }
                }
                div { class: "scroll-end", key: "{end}", "data-aio-reveal": "" }
            }
            if busy.get() {
                div { class: "streaming",
                    Spinner { label: "generating…" }
                    Button { "data-t": "stop", variant: Variant::Danger, size: Size::Sm,
                        onclick: move |_| _ = act!(stop()), "Stop" }
                }
            }
            if let Some(err) = error.get() {
                Alert { tone: Tone::Error, title: "Error", "data-t": "error", "{err}" }
            }
        }
    }
}

/// One turn: who said it, what it thought (when reasoning is on), and
/// what.
#[component]
fn Bubble(m: Message) -> View {
    let cls = if m.role == "user" { "msg user" } else { "msg assistant" };
    rsx! {
        div { class: "{cls}",
            span { class: "who", "{m.role}" }
            if !m.thinking.is_empty() {
                div { class: "thinking", "data-t": "thinking",
                    span { class: "think-tag", "thinking" }
                    div { class: "think-body", "{m.thinking}" } }
            }
            div { class: "text", "{m.text}" }
        }
    }
}

#[component]
fn Composer() -> View {
    let draft = part(|c| &c.draft);
    let busy = part(|c| &c.busy);
    let engine = part(|c| &c.engine);
    rsx! {
        footer { class: "composer",
            Textarea { "data-t": "draft", "aria-label": "Message", value: draft.get(), rows: 3,
                placeholder: "Write a message…",
                oninput: move |v| _ = act!(type_draft(v)) }
            Button { "data-t": "send", variant: Variant::Primary,
                disabled: busy.get() || draft.with(|d| d.trim().is_empty()) || engine.with(|e| e != READY),
                onclick: move |_| _ = act!(send()), "Send" }
            Button { "data-t": "clear", variant: Variant::Ghost,
                disabled: busy.get(), onclick: move |_| _ = act!(clear()), "New chat" }
        }
    }
}

#[component]
fn ApiStrip() -> View {
    let engine = part(|c| &c.engine);
    let url = memo(|| format!("{}/v1", EngineCfg::resolve().base()));
    let model_id = memo(|| EngineCfg::resolve().model_id.clone());
    rsx! {
        if engine.with(|e| e == READY) {
            footer { class: "api", "data-t": "api",
                span { class: "api-label", "OpenAI-compatible" }
                code { "data-t": "api-url", "{url.get()}" }
                code { "data-t": "api-model", "model {model_id.get()}" } }
        }
    }
}

/// The app in a browser (`ax dev --web`, `ax build --web`).
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn web() {
    let id = option_env!("AIORT_APP_ID").unwrap_or(env!("CARGO_PKG_NAME"));
    _ = SOURCE.set(aio::Source::Local(aio::Handle::saved(id)));
    aio::web::launch(App);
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

    /// The health probe reads both shapes the server answers with.
    #[test]
    fn the_health_probe_reads_both_shapes() {
        assert!(health_ok("{\"status\":\"ok\"}"));
        assert!(health_ok("{\"ok\": true, \"backend\": \"tensorfold\"}"));
        assert!(!health_ok("{\"status\":\"loading\"}"));
        assert!(!health_ok("not json"));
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
        assert!(model.pack);
        let drafter = plan.iter().find(|a| a.name == "drafter.fitq").unwrap();
        assert_eq!(drafter.bytes, 455_691_840);
        assert_eq!(drafter.sha, "47406efe770a3b00ac54301d9919763f670ae1b4f572ed1419ec26e3cd39e9b2");
        assert!(!drafter.pack);
        assert_eq!(plan.last().unwrap().name, "model.fitq", "the 40 GB comes last");
        assert!(plan[0].url().starts_with("https://huggingface.co/aktor-lab/"));
        assert!(plan[0].url().ends_with("/config.json"));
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
        let out = "0, NVIDIA RTX PRO 4000 Blackwell, 24576, 1024\n1, NVIDIA RTX PRO 4000 Blackwell, 24576, 20480\n";
        let gpus = parse_nvidia_smi(out);
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].index, 0);
        assert_eq!(gpus[1].name, "NVIDIA RTX PRO 4000 Blackwell");
        assert_eq!(gpus[1].used_mib, 20480);
        assert!(parse_nvidia_smi("garbage\n\n0, only, three").is_empty());
        assert_eq!(gpu_label(&gpus[0]), "GPU 0 · NVIDIA RTX PRO 4000 Blackwell · 23.0 GB free");
    }

    /// The download card's words: sizes, rate, ETA.
    #[test]
    fn the_download_words_read() {
        assert_eq!(human_bytes(999), "999 B");
        assert_eq!(human_bytes(13_305_274), "13.3 MB");
        assert_eq!(human_bytes(DL_TOTAL), "40.43 GB");
        assert_eq!(rate_text(8_400_000.0), "8.4 MB/s");
        assert_eq!(eta_text(20_000_000_000, 8_000_000.0), "~42 min");
        assert_eq!(eta_text(30_000_000_000, 8_000_000.0), "~1.0 h");
        assert_eq!(eta_text(1_000_000, 8_000_000.0), "under a minute");
        assert_eq!(eta_text(1_000_000, 0.0), "");
        let line = progress_line(20_000_000_000, 8_000_000.0);
        assert!(line.contains("20.00 GB of 40.43 GB"), "{line}");
        assert!(line.contains("8.0 MB/s"), "{line}");
        assert!(line.contains("left"), "{line}");
        assert_eq!(progress_line(1000, 0.0), "1000 B of 40.43 GB");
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
        h.prepare_verifying("model.fitq".into()).unwrap();
        assert_eq!(h.state().dl, DL_VERIFYING);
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
        assert!(h.state().model_ready);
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
        h.set_max_tokens("32000".into()).unwrap();
        assert_eq!(h.state().max_tokens, 32000);
        h.set_max_tokens("0".into()).unwrap();
        assert_eq!(h.state().max_tokens, 256, "a stray zero cannot starve a reply");
        h.set_max_tokens("999999".into()).unwrap();
        assert_eq!(h.state().max_tokens, 32768, "the window is the hard bound");
        h.set_max_tokens("lots".into()).unwrap();
        assert_eq!(h.state().max_tokens, 32768, "garbage changes nothing");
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
    fn the_gpu_pick_follows_the_machine() {
        let mut t = TestCells::new();
        let h = t.seeded::<Chat>(json!({}));
        let gpus = vec![
            Gpu { index: 0, name: "A".into(), total_mib: 24576, used_mib: 0 },
            Gpu { index: 1, name: "B".into(), total_mib: 24576, used_mib: 0 },
        ];
        h.gpus_found(gpus.clone()).unwrap();
        assert_eq!(h.state().gpu, "0");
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

    /// Boot cleans what cannot have survived: a state saved mid-reply or
    /// mid-engine does not wake the window into a dead engine. (The boot's
    /// prepare ask is a schedule; nothing here advances the clock, so no
    /// effect runs.)
    #[test]
    fn the_boot_wakes_into_a_quiet_window() {
        let mut t = TestCells::new();
        let h = t.seeded::<Chat>(json!({
            "engine": "ready", "busy": true, "error": "old failure", "draft": "keep me",
            "dl": "fetching", "dl_got": 999, "preparing": true, "model_ready": true
        }));
        assert_eq!(h.state().engine, STOPPED);
        assert!(!h.state().busy);
        assert_eq!(h.state().error, None);
        assert_eq!(h.state().draft, "keep me", "the talk stays");
        assert_eq!(h.state().dl, DL_IDLE);
        assert_eq!(h.state().dl_got, 0);
        assert!(!h.state().preparing);
        assert!(!h.state().model_ready, "the files are asked for again, not trusted");
    }

    /// The history window keeps the tail: a long talk never overflows it.
    #[test]
    fn the_history_window_keeps_the_tail() {
        let msgs: Vec<Message> = (0..50).map(|i| Message::user(format!("m{i}"))).collect();
        let tail = recent(&msgs);
        assert_eq!(tail.len(), HISTORY);
        assert_eq!(tail.first().unwrap().text, "m10");
        assert_eq!(tail.last().unwrap().text, "m49");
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
                    "gpu": "1"
                }))
            })
            .app(App);
        assert_eq!(ui.text("engine"), READY);
        assert_eq!(ui.text("stop"), "Stop", "the reply can be cut");
        ui.type_text("draft", "again");
        assert!(ui.disabled("send"), "busy: one request at a time");
        assert!(ui.disabled("clear"), "busy: the talk stays");
        assert_eq!(ui.text("speed-num"), "300", "the last reply's speed, big");
        assert_eq!(ui.count(".chart .bar"), 2, "one bar per reply");
        assert!(ui.text("speed-meta").contains("best 300"), "the history reads");
        assert_eq!(ui.value("gpu"), "1", "the picked GPU shows");
        assert_eq!(ui.value("reasoning"), "off", "the recipe's default shows");
        assert_eq!(ui.count(".msg .thinking"), 1, "what it thought shows beside the answer");
        assert!(ui.text("api-url").contains("/v1"), "the endpoint any client uses");
        assert!(ui.text("api-model").contains("Qwen4-35B-A3B-FITQ-4.00bpw"));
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
        assert!(head.contains("20.00 GB of 40.43 GB"), "{head}");
        assert!(head.contains("8.0 MB/s"), "{head}");
        assert!(ui.present("dl-cancel-card"), "it can be cut");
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
    }
}