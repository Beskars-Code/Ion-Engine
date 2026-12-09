//! Physical host RAM, which bounds how much a discrete GPU can offload.

/// Total physical memory in bytes, or `None` if the OS query fails.
pub fn host_memory_bytes() -> Option<u64> {
    imp::host_memory_bytes()
}

#[cfg(windows)]
mod imp {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }

    #[link(name = "kernel32", kind = "raw-dylib")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }

    pub fn host_memory_bytes() -> Option<u64> {
        // SAFETY: zeroed MEMORYSTATUSEX with `length` set, as the API requires.
        unsafe {
            let mut status: MemoryStatusEx = std::mem::zeroed();
            status.length = size_of::<MemoryStatusEx>() as u32;
            (GlobalMemoryStatusEx(&mut status) != 0).then_some(status.total_phys)
        }
    }
}

#[cfg(not(windows))]
mod imp {
    pub fn host_memory_bytes() -> Option<u64> {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        let line = meminfo.lines().find(|line| line.starts_with("MemTotal:"))?;
        let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
        Some(kib * 1024)
    }
}
