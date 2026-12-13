// Starts the app and nothing more: the app is `lib.rs`, which `ax dev` hot-patches.
// A release build on Windows is a window app: no console opens with it.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]
use aio_shell::Start;

fn main() -> std::io::Result<()> {
    let cfg = aio::config!();
    let Start::Run(dirs) = aio_shell::start(&cfg, aio::app_version!())? else { return Ok(()) };
    _ = qwen_fitq::SOURCE.set(aio::Source::for_app(&cfg, &dirs)?);
    aio_shell::run(qwen_fitq::App, aio_shell::Window { width: 1024, height: 780, ..aio_shell::Window::of(&cfg) }, &dirs)
}
