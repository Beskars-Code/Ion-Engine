use std::ffi::{CStr, c_void};
use std::ptr::NonNull;

pub(super) struct Library(NonNull<c_void>);

unsafe impl Send for Library {}

impl Library {
    pub(super) fn open(name: &str) -> Option<Self> {
        imp::open(name).map(Self)
    }

    pub(super) unsafe fn function<F: Copy>(&self, name: &CStr) -> Option<F> {
        const { assert!(size_of::<F>() == size_of::<NonNull<c_void>>()) };
        let symbol = imp::symbol(self.0, name)?;
        Some(unsafe { std::mem::transmute_copy(&symbol) })
    }
}

#[cfg(windows)]
mod imp {
    use std::ffi::{CStr, c_char, c_void};
    use std::ptr::NonNull;

    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x800;

    #[link(name = "kernel32", kind = "raw-dylib")]
    unsafe extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    pub fn open(name: &str) -> Option<NonNull<c_void>> {
        let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
        NonNull::new(unsafe {
            LoadLibraryExW(
                wide.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        })
    }

    pub fn symbol(library: NonNull<c_void>, name: &CStr) -> Option<NonNull<c_void>> {
        NonNull::new(unsafe { GetProcAddress(library.as_ptr(), name.as_ptr()) })
    }
}

#[cfg(not(windows))]
mod imp {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::ptr::NonNull;

    const RTLD_NOW: c_int = 2;

    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    pub fn open(name: &str) -> Option<NonNull<c_void>> {
        let name = CString::new(name).ok()?;
        NonNull::new(unsafe { dlopen(name.as_ptr(), RTLD_NOW) })
    }

    pub fn symbol(library: NonNull<c_void>, name: &CStr) -> Option<NonNull<c_void>> {
        NonNull::new(unsafe { dlsym(library.as_ptr(), name.as_ptr()) })
    }
}
