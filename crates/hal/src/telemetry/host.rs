//! Host CPU and memory counters read from the operating system.

use crate::device::host_memory;

/// One reading of the host counters; a counter the OS cannot report is `None`.
///
/// Both CPU figures are on a 0..100 scale of whole-machine capacity and need a
/// previous sample to compare against, so they are `None` on the first one.
#[derive(Clone, Debug)]
pub struct HostSample {
    pub logical_cpus: usize,
    pub cpu_pct: Option<f64>,
    pub process_cpu_pct: Option<f64>,
    pub ram_total_bytes: Option<u64>,
    pub ram_available_bytes: Option<u64>,
    pub process_rss_bytes: Option<u64>,
}

/// Cumulative CPU time in one OS unit, summed over every logical CPU.
#[derive(Clone, Copy)]
struct CpuCounters {
    busy: u64,
    total: u64,
    process: Option<u64>,
}

pub(super) struct HostMonitor {
    previous: Option<CpuCounters>,
}

impl HostMonitor {
    pub(super) fn new() -> Self {
        Self { previous: None }
    }

    pub(super) fn sample(&mut self) -> HostSample {
        let current = imp::cpu_counters();
        let previous = std::mem::replace(&mut self.previous, current);
        let (cpu_pct, process_cpu_pct) = cpu_usage(previous, current);
        let memory = host_memory();
        HostSample {
            logical_cpus: std::thread::available_parallelism().map_or(1, usize::from),
            cpu_pct,
            process_cpu_pct,
            ram_total_bytes: memory.as_ref().map(|m| m.total_bytes),
            ram_available_bytes: memory.as_ref().and_then(|m| m.available_bytes),
            process_rss_bytes: imp::process_rss_bytes(),
        }
    }
}

fn cpu_usage(
    previous: Option<CpuCounters>,
    current: Option<CpuCounters>,
) -> (Option<f64>, Option<f64>) {
    let (Some(previous), Some(current)) = (previous, current) else {
        return (None, None);
    };
    let total = current.total.saturating_sub(previous.total);
    if total == 0 {
        return (None, None);
    }
    let share = |now: u64, before: u64| {
        (now.saturating_sub(before) as f64 / total as f64 * 100.0).min(100.0)
    };
    let process = current
        .process
        .zip(previous.process)
        .map(|(now, before)| share(now, before));
    (Some(share(current.busy, previous.busy)), process)
}

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;

    use super::CpuCounters;

    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    impl FileTime {
        fn ticks(&self) -> u64 {
            u64::from(self.high) << 32 | u64::from(self.low)
        }
    }

    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        size: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32", kind = "raw-dylib")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetSystemTimes(idle: *mut FileTime, kernel: *mut FileTime, user: *mut FileTime) -> i32;
        fn GetProcessTimes(
            process: *mut c_void,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn K32GetProcessMemoryInfo(
            process: *mut c_void,
            counters: *mut ProcessMemoryCounters,
            size: u32,
        ) -> i32;
    }

    pub fn cpu_counters() -> Option<CpuCounters> {
        let (mut idle, mut kernel, mut user) = Default::default();
        // SAFETY: the three out-pointers are valid FILETIME locals.
        if unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) } == 0 {
            return None;
        }
        let total = kernel.ticks() + user.ticks();
        Some(CpuCounters {
            busy: total.saturating_sub(idle.ticks()),
            total,
            process: process_ticks(),
        })
    }

    fn process_ticks() -> Option<u64> {
        let (mut creation, mut exit, mut kernel, mut user) = Default::default();
        // SAFETY: the pseudo-handle is always valid; the out-pointers are FILETIME locals.
        let ok = unsafe {
            GetProcessTimes(
                GetCurrentProcess(),
                &mut creation,
                &mut exit,
                &mut kernel,
                &mut user,
            )
        };
        (ok != 0).then(|| kernel.ticks() + user.ticks())
    }

    pub fn process_rss_bytes() -> Option<u64> {
        let size = size_of::<ProcessMemoryCounters>() as u32;
        let mut counters = ProcessMemoryCounters {
            size,
            ..Default::default()
        };
        // SAFETY: the pseudo-handle is always valid; `counters` has the size passed.
        let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) };
        (ok != 0).then_some(counters.working_set_size as u64)
    }
}

#[cfg(not(windows))]
mod imp {
    use std::ffi::{c_int, c_long};
    use std::fs;

    use super::CpuCounters;

    const SC_PAGESIZE: c_int = 30;

    unsafe extern "C" {
        fn sysconf(name: c_int) -> c_long;
    }

    pub fn cpu_counters() -> Option<CpuCounters> {
        let stat = fs::read_to_string("/proc/stat").ok()?;
        let fields: Vec<u64> = stat
            .lines()
            .next()?
            .split_whitespace()
            .skip(1)
            .take(8)
            .map_while(|field| field.parse().ok())
            .collect();
        let [_, _, _, idle, io_wait, ..] = fields[..] else {
            return None;
        };
        let total: u64 = fields.iter().sum();
        Some(CpuCounters {
            busy: total.saturating_sub(idle + io_wait),
            total,
            process: process_ticks(),
        })
    }

    fn process_ticks() -> Option<u64> {
        let stat = fs::read_to_string("/proc/self/stat").ok()?;
        let (_, after_name) = stat.rsplit_once(')')?;
        let mut fields = after_name.split_whitespace().skip(11);
        let user: u64 = fields.next()?.parse().ok()?;
        let system: u64 = fields.next()?.parse().ok()?;
        Some(user + system)
    }

    pub fn process_rss_bytes() -> Option<u64> {
        let statm = fs::read_to_string("/proc/self/statm").ok()?;
        let pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
        // SAFETY: `sysconf` only reads a system constant.
        let page_size = unsafe { sysconf(SC_PAGESIZE) };
        Some(pages * u64::try_from(page_size).ok()?)
    }
}
