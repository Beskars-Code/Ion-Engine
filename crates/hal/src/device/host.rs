pub(crate) struct HostMemory {
    pub total_bytes: u64,
    pub available_bytes: Option<u64>,
}

pub fn host_memory_bytes() -> Option<u64> {
    host_memory().map(|memory| memory.total_bytes)
}

pub fn available_host_memory_bytes() -> Option<u64> {
    host_memory()?.available_bytes
}

pub(crate) fn host_memory() -> Option<HostMemory> {
    imp::host_memory()
}

pub fn release_resident_pages() {
    imp::release_resident_pages();
}

#[cfg(windows)]
pub fn prefetch_readonly_rows(rows: &[&[u8]]) {
    imp::prefetch_readonly_rows(rows);
}

#[cfg(windows)]
mod imp {
    use std::{ffi::c_void, mem::MaybeUninit};

    use super::HostMemory;

    const MAX_PREFETCH_RANGES: usize = 256;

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

    #[repr(C)]
    struct SystemInfo {
        processor: u32,
        page_size: u32,
        minimum_address: *mut c_void,
        maximum_address: *mut c_void,
        active_processor_mask: usize,
        processors: u32,
        processor_type: u32,
        allocation_granularity: u32,
        processor_level: u16,
        processor_revision: u16,
    }

    #[repr(C)]
    struct MemoryRange {
        address: *const c_void,
        length: usize,
    }

    #[link(name = "kernel32", kind = "raw-dylib")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetSystemInfo(buffer: *mut SystemInfo);
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
        fn SetProcessWorkingSetSize(process: *mut c_void, minimum: usize, maximum: usize) -> i32;
        fn PrefetchVirtualMemory(
            process: *mut c_void,
            count: usize,
            ranges: *const MemoryRange,
            flags: u32,
        ) -> i32;
    }

    pub fn host_memory() -> Option<HostMemory> {
        unsafe {
            let mut status: MemoryStatusEx = std::mem::zeroed();
            status.length = size_of::<MemoryStatusEx>() as u32;
            (GlobalMemoryStatusEx(&mut status) != 0).then_some(HostMemory {
                total_bytes: status.total_phys,
                available_bytes: Some(status.avail_phys),
            })
        }
    }

    pub fn release_resident_pages() {
        unsafe {
            SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX);
        }
    }

    pub fn prefetch_readonly_rows(rows: &[&[u8]]) {
        let mut ranges: Vec<_> = rows
            .iter()
            .filter(|row| !row.is_empty())
            .map(|row| MemoryRange {
                address: row.as_ptr().cast(),
                length: row.len(),
            })
            .collect();
        if ranges.is_empty() {
            return;
        }

        let mut info = MaybeUninit::<SystemInfo>::uninit();
        let page_size = unsafe {
            GetSystemInfo(info.as_mut_ptr());
            info.assume_init().page_size as usize
        };

        ranges.sort_unstable_by_key(|range| range.address as usize);
        let mut through_page = None;
        ranges.retain(|range| {
            let last_page = (range.address as usize + range.length - 1) / page_size;
            if through_page.is_some_and(|page| last_page <= page) {
                return false;
            }
            through_page = Some(last_page);
            true
        });

        for batch in ranges.chunks(MAX_PREFETCH_RANGES) {
            let success = unsafe {
                PrefetchVirtualMemory(GetCurrentProcess(), batch.len(), batch.as_ptr(), 0)
            };
            if success == 0 {
                return;
            }
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use super::HostMemory;

    pub fn host_memory() -> Option<HostMemory> {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        Some(HostMemory {
            total_bytes: field_bytes(&meminfo, "MemTotal:")?,
            available_bytes: field_bytes(&meminfo, "MemAvailable:"),
        })
    }

    pub fn release_resident_pages() {}

    fn field_bytes(meminfo: &str, key: &str) -> Option<u64> {
        let line = meminfo.lines().find(|line| line.starts_with(key))?;
        let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
        Some(kib * 1024)
    }
}
