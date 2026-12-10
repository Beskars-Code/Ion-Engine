//! Auto-starts and manages a local lazy `ion serve` child process for `ion-ui`
//! when no server is already listening at the configured URL.

use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

/// Owns an auto-launched local `ion serve` child and guarantees cleanup on exit
/// (via both `Drop` and a Windows Job Object with `KILL_ON_JOB_CLOSE`).
pub struct ManagedServer {
    child: Option<Child>,
    #[cfg(windows)]
    job_handle: isize,
}

impl ManagedServer {
    /// Checks whether a server is already reachable at `url`. If not (and
    /// `no_autostart` is false), spawns sibling `ion serve --lazy` bound to the
    /// local address in `url`.
    ///
    /// Returns `(managed_server, optional_startup_error)`.
    pub fn ensure(
        url: &str,
        models_dir: Option<&str>,
        active: Option<&str>,
        no_autostart: bool,
    ) -> (Option<Self>, Option<String>) {
        let Some(addr) = parse_local_listen_addr(url) else {
            return (None, None);
        };
        if is_port_listening(addr) || no_autostart {
            return (None, None);
        }
        let Some(dir) = resolve_models_dir(models_dir) else {
            return (
                None,
                Some(
                    "No models directory found. Pass `--models-dir <path>` or start `ion serve` manually."
                        .to_owned(),
                ),
            );
        };
        let ion_bin = resolve_ion_binary();
        let mut cmd = Command::new(&ion_bin);
        cmd.args([
            "serve",
            "--models-dir",
            &dir.to_string_lossy(),
            "--listen",
            &addr.to_string(),
        ]);
        if let Some(model_id) = active {
            cmd.args(["--active", model_id]);
        } else {
            cmd.arg("--lazy");
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt as _;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        match cmd.spawn() {
            Ok(child) => {
                #[cfg(windows)]
                let job_handle = bind_child_to_kill_job(&child);
                (
                    Some(Self {
                        child: Some(child),
                        #[cfg(windows)]
                        job_handle,
                    }),
                    None,
                )
            }
            Err(e) => (
                None,
                Some(format!(
                    "Failed to auto-start `{}`: {e}",
                    ion_bin.display()
                )),
            ),
        }
    }

    pub fn shutdown(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        #[cfg(windows)]
        if self.job_handle != 0 {
            unsafe {
                win_job::CloseHandle(self.job_handle);
            }
            self.job_handle = 0;
        }
    }
}

impl Drop for ManagedServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn parse_local_listen_addr(url: &str) -> Option<SocketAddr> {
    let host_port = url
        .trim_end_matches('/')
        .strip_prefix("http://")?
        .split('/')
        .next()?;
    let normalized = if let Some(rest) = host_port.strip_prefix("localhost:") {
        format!("127.0.0.1:{rest}")
    } else if host_port == "localhost" {
        "127.0.0.1:80".to_owned()
    } else if host_port.contains(':') {
        host_port.to_owned()
    } else {
        format!("{host_port}:80")
    };
    let addr: SocketAddr = normalized.parse().ok()?;
    addr.ip().is_loopback().then_some(addr)
}

fn is_port_listening(addr: SocketAddr) -> bool {
    TcpStream::connect_timeout(&addr, Duration::from_millis(150)).is_ok()
}

fn resolve_models_dir(explicit: Option<&str>) -> Option<PathBuf> {
    if let Some(raw) = explicit {
        let p = PathBuf::from(raw);
        if p.is_dir() {
            return Some(p);
        }
    }
    let candidates = [
        PathBuf::from("Z:/models"),
        PathBuf::from("models"),
    ];
    for c in candidates {
        if c.is_dir() {
            return Some(c);
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        let p = Path::new(&home).join("models");
        if p.is_dir() {
            return Some(p);
        }
    }
    None
}

fn resolve_ion_binary() -> PathBuf {
    let name = if cfg!(windows) { "ion.exe" } else { "ion" };
    if let Ok(exe) = std::env::current_exe() {
        let sibling = exe.with_file_name(name);
        if sibling.is_file() {
            return sibling;
        }
    }
    PathBuf::from(name)
}

#[cfg(windows)]
fn bind_child_to_kill_job(child: &Child) -> isize {
    use std::os::windows::io::AsRawHandle as _;

    unsafe {
        let job = win_job::CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job == 0 {
            return 0;
        }
        let mut info = win_job::JobObjectExtendedLimitInformation::default();
        info.basic_limit_information.limit_flags = win_job::JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok = win_job::SetInformationJobObject(
            job,
            win_job::JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
            (&raw const info).cast(),
            std::mem::size_of::<win_job::JobObjectExtendedLimitInformation>() as u32,
        );
        if ok == 0 {
            win_job::CloseHandle(job);
            return 0;
        }
        let assigned = win_job::AssignProcessToJobObject(job, child.as_raw_handle() as isize);
        if assigned == 0 {
            win_job::CloseHandle(job);
            return 0;
        }
        job
    }
}

#[cfg(windows)]
mod win_job {
    use std::ffi::c_void;

    pub const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    pub const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    #[derive(Default)]
    pub struct JobObjectBasicLimitInformation {
        pub per_process_user_time_limit: i64,
        pub per_job_user_time_limit: i64,
        pub limit_flags: u32,
        pub minimum_working_set_size: usize,
        pub maximum_working_set_size: usize,
        pub active_process_limit: u32,
        pub affinity: usize,
        pub priority_class: u32,
        pub scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    pub struct IoCounters {
        pub read_operation_count: u64,
        pub write_operation_count: u64,
        pub other_operation_count: u64,
        pub read_transfer_count: u64,
        pub write_transfer_count: u64,
        pub other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    pub struct JobObjectExtendedLimitInformation {
        pub basic_limit_information: JobObjectBasicLimitInformation,
        pub io_info: IoCounters,
        pub process_memory_limit: usize,
        pub job_memory_limit: usize,
        pub peak_process_memory_used: usize,
        pub peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn CreateJobObjectW(security_attrs: *const c_void, name: *const u16) -> isize;
        pub fn SetInformationJobObject(
            job: isize,
            info_class: u32,
            info: *const c_void,
            info_len: u32,
        ) -> i32;
        pub fn AssignProcessToJobObject(job: isize, process: isize) -> i32;
        pub fn CloseHandle(handle: isize) -> i32;
    }
}
