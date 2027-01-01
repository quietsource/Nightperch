//! Hardware inspection: GPU adapters, exact total VRAM, live free VRAM (so we share politely
//! with Nightperch), CUDA version, system RAM, and free disk space.
use std::path::PathBuf;

#[derive(Clone, Debug, Default)]
pub struct Gpu {
    pub name: String,
    pub vendor: String,
    pub vram_mb: u64,
    pub free_vram_mb: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Hardware {
    pub gpus: Vec<Gpu>,
    pub cuda: Option<f32>,
    pub driver: String,
    pub ram_mb: u64,
}

impl Hardware {
    pub fn primary_gpu(&self) -> Option<&Gpu> {
        self.gpus.iter().max_by_key(|g| g.vram_mb)
    }

    pub fn summary(&self) -> String {
        let Some(g) = self.primary_gpu() else {
            return format!("CPU only · {} GB RAM", self.ram_mb / 1024);
        };
        let total = (g.vram_mb as f64 / 1024.0).round() as u64;
        if g.free_vram_mb > 0 {
            let free = g.free_vram_mb as f64 / 1024.0;
            format!("{} · {free:.1}/{total} GB free", g.name)
        } else {
            format!("{} · {total} GB VRAM", g.name)
        }
    }
}

#[cfg(windows)]
fn hidden_cmd(mut c: std::process::Command) -> std::process::Command {
    use std::os::windows::process::CommandExt;
    c.creation_flags(0x08000000);
    c
}

#[cfg(not(windows))]
fn hidden_cmd(c: std::process::Command) -> std::process::Command {
    c
}

fn nvidia_smi() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        let sys = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".into());
        [
            PathBuf::from(&sys).join("System32\\nvidia-smi.exe"),
            PathBuf::from("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe"),
        ]
        .into_iter()
        .find(|p| p.exists())
    }
    #[cfg(not(windows))]
    {
        ["/usr/bin/nvidia-smi", "/usr/local/nvidia/bin/nvidia-smi"]
            .into_iter()
            .map(PathBuf::from)
            .find(|p| p.exists())
    }
}

pub fn probe_free_vram_mb() -> Option<(u64, u64)> {
    let smi = nvidia_smi()?;
    let out = hidden_cmd(std::process::Command::new(smi))
        .args(["--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().next()?;
    let (free, total) = line.split_once(',')?;
    Some((free.trim().parse().ok()?, total.trim().parse().ok()?))
}

pub fn detect() -> Hardware {
    let mut hw = Hardware::default();
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    hw.ram_mb = sys.total_memory() / (1024 * 1024);

    #[cfg(windows)]
    {
        let ps = hidden_cmd(std::process::Command::new("powershell"))
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Get-CimInstance Win32_VideoController | ForEach-Object { \"$($_.Name)|$($_.AdapterRAM)\" }; \"--REG--\"; Get-ItemProperty 'HKLM:\\SYSTEM\\ControlSet001\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0*' -ErrorAction SilentlyContinue | Where-Object { $_.DriverDesc } | ForEach-Object { \"$($_.DriverDesc)|$($_.'HardwareInformation.qwMemorySize')\" }",
            ])
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
            .unwrap_or_default();
        let (cim, reg) = ps.split_once("--REG--").unwrap_or((&ps, ""));
        let reg_mem = |name: &str| {
            reg.lines()
                .filter_map(|l| {
                    let (n, m) = l.split_once('|')?;
                    (n.trim() == name).then(|| m.trim().parse::<u64>().ok()).flatten()
                })
                .max()
                .unwrap_or(0)
        };
        for l in cim.lines() {
            let Some((name, ram)) = l.split_once('|') else { continue };
            let name = name.trim().to_string();
            let low = name.to_lowercase();
            if name.is_empty()
                || ["microsoft basic", "virtual", "parsec", "remote", "displaylink", "citrix", "meta"]
                    .iter()
                    .any(|b| low.contains(b))
            {
                continue;
            }
            let vendor = if low.contains("nvidia") || low.contains("geforce") || low.contains("rtx") {
                "nvidia"
            } else if low.contains("amd") || low.contains("radeon") {
                "amd"
            } else if low.contains("intel") {
                "intel"
            } else {
                "other"
            };
            let bytes = reg_mem(&name).max(ram.trim().parse::<u64>().unwrap_or(0));
            hw.gpus.push(Gpu { name, vendor: vendor.into(), vram_mb: bytes / (1024 * 1024), free_vram_mb: 0 });
        }
    }

    if let Some(smi) = nvidia_smi() {
        if let Ok(o) = hidden_cmd(std::process::Command::new(&smi)).output() {
            let t = String::from_utf8_lossy(&o.stdout);
            hw.cuda = regex::Regex::new(r"CUDA (?:UMD )?Version:\s*(\d+\.\d+)")
                .unwrap()
                .captures(&t)
                .and_then(|c| c[1].parse().ok());
            hw.driver = regex::Regex::new(r"(?:Driver|KMD) Version:\s*([\d.]+)")
                .unwrap()
                .captures(&t)
                .map(|c| c[1].to_string())
                .unwrap_or_default();
        }
        if let Ok(o) = hidden_cmd(std::process::Command::new(&smi))
            .args(["--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"])
            .output()
        {
            for l in String::from_utf8_lossy(&o.stdout).lines() {
                let mut parts = l.split(',').map(str::trim);
                if let (Some(n), Some(t), Some(f)) = (parts.next(), parts.next(), parts.next()) {
                    let (total, free) = (t.parse::<u64>().unwrap_or(0), f.parse::<u64>().unwrap_or(0));
                    if let Some(g) = hw
                        .gpus
                        .iter_mut()
                        .find(|g| g.vendor == "nvidia" && (g.name == n || n.contains(&g.name) || g.name.contains(n)))
                    {
                        g.vram_mb = total;
                        g.free_vram_mb = free;
                    } else {
                        hw.gpus.push(Gpu { name: n.into(), vendor: "nvidia".into(), vram_mb: total, free_vram_mb: free });
                    }
                }
            }
        }
    }

    hw
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_formats_gpu_and_free_vram() {
        let hw = Hardware {
            gpus: vec![Gpu { name: "Test RTX".into(), vendor: "nvidia".into(), vram_mb: 16384, free_vram_mb: 14336 }],
            ram_mb: 32768,
            ..Default::default()
        };
        assert!(hw.summary().contains("Test RTX") && hw.summary().contains("14.0/16 GB free"));
    }
}
