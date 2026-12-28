//! What the machine is doing while a reply is written.
use std::sync::{LazyLock, Mutex};

#[derive(Clone, Copy, Debug, Default)]
pub struct Usage {
    pub cpu: f32,
    pub ram_used: u64,
    pub ram_total: u64,
    /// (busy %, VRAM used bytes, VRAM total bytes), when the graphics driver reports it
    pub gpu: Option<(f32, u64, u64)>,
}

static SYS: LazyLock<Mutex<sysinfo::System>> = LazyLock::new(|| Mutex::new(sysinfo::System::new()));

fn gpu() -> Option<(f32, u64, u64)> {
    let mut c = std::process::Command::new("nvidia-smi");
    c.args(["--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000);
    }
    let out = c.output().ok().filter(|o| o.status.success())?;
    parse(&String::from_utf8_lossy(&out.stdout))
}

/// One line per card: the busiest card's load, and the memory of all of them together.
fn parse(csv: &str) -> Option<(f32, u64, u64)> {
    let mut found = None;
    for line in csv.lines() {
        let v: Vec<f64> = line.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        if v.len() != 3 {
            continue;
        }
        let (busy, used, total) = found.unwrap_or((0.0f32, 0u64, 0u64));
        found = Some((busy.max(v[0] as f32), used + v[1] as u64 * 1_048_576, total + v[2] as u64 * 1_048_576));
    }
    found
}

pub async fn sample() -> Usage {
    tokio::task::spawn_blocking(|| {
        let (cpu, ram_used, ram_total) = {
            let mut s = SYS.lock().unwrap();
            s.refresh_cpu_usage();
            s.refresh_memory();
            (s.global_cpu_usage(), s.used_memory(), s.total_memory())
        };
        // asking the driver means starting a program, so every other sample reuses the last answer
        static GPU: Mutex<(u32, Option<(f32, u64, u64)>)> = Mutex::new((0, None));
        let mut g = GPU.lock().unwrap();
        if g.0.is_multiple_of(2) {
            g.1 = gpu();
        }
        g.0 = g.0.wrapping_add(1);
        Usage { cpu, ram_used, ram_total, gpu: g.1 }
    })
    .await
    .unwrap_or_default()
}
