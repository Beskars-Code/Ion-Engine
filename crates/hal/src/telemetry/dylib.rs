//! Runtime loading of optional vendor libraries, so a missing one is a normal state.

use std::ffi::{CStr, c_void};
use std::ptr::NonNull;

/// A dynamically loaded library that stays loaded for the life of the process.
pub(super) struct Library(NonNull<c_void>);

// SAFETY: the handle is an opaque process-wide module reference and symbol lookup is thread-safe.
unsafe impl Send for Library {}

impl Library {
    /// Loads `name` from the system library locations, or `None` if it is absent.
    pub(super) fn open(name: &str) -> Option<Self> {
        imp::open(name).map(Self)
    }

    /// Resolves `name` as a function pointer of type `F`, or `None` if it is not exported.
    ///
    /// # Safety
    /// `F` must be the `extern "C"` function pointer type of the exported symbol.
    pub(super) unsafe fn function<F: Copy>(&self, name: &CStr) -> Option<F> {
        const { assert!(size_of::<F>() == size_of::<NonNull<c_void>>()) };
        let symbol = imp::symbol(self.0, name)?;
        // SAFETY: `F` is a pointer-sized function pointer per the caller's contract and
        // `symbol` is the non-null address of that function.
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
        // SAFETY: `wide` is NUL-terminated and outlives the call; the file handle must be null.
        NonNull::new(unsafe {
            LoadLibraryExW(
                wide.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        })
    }

    pub fn symbol(library: NonNull<c_void>, name: &CStr) -> Option<NonNull<c_void>> {
        // SAFETY: `library` is a loaded module and `name` is NUL-terminated.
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
        // SAFETY: `name` is NUL-terminated and outlives the call.
        NonNull::new(unsafe { dlopen(name.as_ptr(), RTLD_NOW) })
    }

    pub fn symbol(library: NonNull<c_void>, name: &CStr) -> Option<NonNull<c_void>> {
        // SAFETY: `library` came from `dlopen` and `name` is NUL-terminated.
        NonNull::new(unsafe { dlsym(library.as_ptr(), name.as_ptr()) })
    }
}
