//! What a result card needs in memory to show the result itself: decoded meshes, video frames,
//! audio waveforms, and the audio player.
use crate::og::store::GalleryItem;
use crate::og::viewers::mesh_view::Mesh;
use iced::widget::image::Handle;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const VIDEO_W: u32 = 480;
pub const VIDEO_H: u32 = 270;
pub const VIDEO_FPS: f32 = 12.0;

#[derive(Clone, Debug)]
pub enum Media {
    Mesh { mesh: Arc<Mesh>, still: Handle },
    /// `frames` holds only the first picture until the video is asked to play.
    Video { frames: Arc<Vec<Handle>>, complete: bool },
    Audio { peaks: Arc<Vec<f32>>, secs: f32 },
    Unavailable(String),
}

fn video(path: &Path, all: bool) -> Result<Media, String> {
    let exe = tokio::runtime::Handle::current().block_on(crate::og::ffmpeg::ensure(Default::default(), |_, _| {}))?;
    let mut cmd = Command::new(exe);
    let fit = format!(
        "fps={VIDEO_FPS},scale={VIDEO_W}:{VIDEO_H}:force_original_aspect_ratio=decrease,pad={VIDEO_W}:{VIDEO_H}:-1:-1:color=0x202023"
    );
    cmd.args(["-v", "error", "-i"]).arg(path).args(["-vf", &fit, "-frames:v", if all { "144" } else { "1" }]);
    cmd.args(["-f", "rawvideo", "-pix_fmt", "rgba", "-"]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let out = cmd.output().map_err(|e| e.to_string())?;
    let frames: Vec<Handle> = out
        .stdout
        .chunks_exact((VIDEO_W * VIDEO_H * 4) as usize)
        .map(|f| Handle::from_rgba(VIDEO_W, VIDEO_H, f.to_vec()))
        .collect();
    if frames.is_empty() {
        return Err("This video couldn't be decoded.".into());
    }
    Ok(Media::Video { frames: Arc::new(frames), complete: all })
}

fn audio(path: &Path) -> Result<Media, String> {
    use rodio::Source;
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let source = rodio::Decoder::new(std::io::BufReader::new(file)).map_err(|e| e.to_string())?;
    let (rate, channels) = (source.sample_rate(), source.channels().max(1));
    let samples: Vec<f32> = source.convert_samples::<f32>().collect();
    let secs = samples.len() as f32 / (rate as f32 * channels as f32);
    let size = (samples.len() / 120).max(1);
    let mut peaks: Vec<f32> = samples.chunks(size).map(|c| c.iter().fold(0.0f32, |m, s| m.max(s.abs()))).collect();
    let loudest = peaks.iter().copied().fold(0.0f32, f32::max).max(1e-4);
    peaks.iter_mut().for_each(|p| *p /= loudest);
    Ok(Media::Audio { peaks: Arc::new(peaks), secs })
}

/// Decode what `item` needs. `play` asks for every video frame rather than the poster.
pub fn load(item: &GalleryItem, play: bool) -> Media {
    let path = Path::new(&item.file_path);
    if !path.is_file() {
        return Media::Unavailable("The file is no longer there.".into());
    }
    let result = match item.kind.as_str() {
        "video" => video(path, play),
        "audio" => audio(path),
        "3d" => Mesh::load(path).map(|m| {
            let still = m.still(360);
            Media::Mesh { mesh: Arc::new(m), still }
        }),
        _ => Err("No preview.".into()),
    };
    result.unwrap_or_else(Media::Unavailable)
}

enum Order {
    Play(PathBuf, f32),
    Pause,
    Stop,
}

#[derive(Clone, Default)]
pub struct Playing {
    pub id: String,
    pub secs: f32,
    pub paused: bool,
    pub done: bool,
    pub error: Option<String>,
}

/// One sound at a time, on its own thread (the output device can't cross threads).
pub struct Player {
    orders: mpsc::Sender<(String, Order)>,
    state: Arc<Mutex<Playing>>,
}

impl Player {
    pub fn new() -> Self {
        let (orders, inbox) = mpsc::channel::<(String, Order)>();
        let state = Arc::new(Mutex::new(Playing::default()));
        let shared = state.clone();
        std::thread::spawn(move || {
            let mut out: Option<(rodio::OutputStream, rodio::OutputStreamHandle)> = None;
            let mut sink: Option<rodio::Sink> = None;
            loop {
                match inbox.recv_timeout(Duration::from_millis(60)) {
                    Ok((id, Order::Play(path, from))) => {
                        sink = None;
                        if out.is_none() {
                            out = rodio::OutputStream::try_default().ok();
                        }
                        let started = (|| -> Result<rodio::Sink, String> {
                            let (_, handle) = out.as_ref().ok_or("No audio output device.")?;
                            let s = rodio::Sink::try_new(handle).map_err(|e| e.to_string())?;
                            let file = std::fs::File::open(&path).map_err(|e| e.to_string())?;
                            s.append(rodio::Decoder::new(std::io::BufReader::new(file)).map_err(|e| e.to_string())?);
                            if from > 0.0 {
                                let _ = s.try_seek(Duration::from_secs_f32(from));
                            }
                            Ok(s)
                        })();
                        let mut p = shared.lock().unwrap();
                        *p = Playing { id, secs: from, ..Default::default() };
                        match started {
                            Ok(s) => sink = Some(s),
                            Err(e) => {
                                p.error = Some(e);
                                p.done = true;
                            }
                        }
                    }
                    Ok((id, Order::Pause)) => {
                        if let Some(s) = &sink {
                            let mut p = shared.lock().unwrap();
                            if p.id == id {
                                p.paused = !p.paused;
                                if p.paused { s.pause() } else { s.play() }
                            }
                        }
                    }
                    Ok((_, Order::Stop)) => {
                        sink = None;
                        *shared.lock().unwrap() = Playing::default();
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
                if let Some(s) = &sink {
                    let mut p = shared.lock().unwrap();
                    p.secs = s.get_pos().as_secs_f32();
                    if s.empty() {
                        p.done = true;
                        drop(p);
                        sink = None;
                    }
                }
            }
        });
        Self { orders, state }
    }

    pub fn now(&self) -> Playing {
        self.state.lock().unwrap().clone()
    }

    /// Play `item` from `from` seconds.
    pub fn play(&self, item: &GalleryItem, from: f32) {
        // shown at once, so the button doesn't lag behind the click
        *self.state.lock().unwrap() = Playing { id: item.id.clone(), secs: from, ..Default::default() };
        let _ = self.orders.send((item.id.clone(), Order::Play(PathBuf::from(&item.file_path), from)));
    }

    pub fn toggle(&self, item: &GalleryItem) {
        let now = self.now();
        if now.id == item.id && !now.done {
            let _ = self.orders.send((item.id.clone(), Order::Pause));
        } else {
            self.play(item, 0.0);
        }
    }

    pub fn stop(&self) {
        let _ = self.orders.send((String::new(), Order::Stop));
    }
}
