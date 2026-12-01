//! Read-only memory map of a file, using the OS directly (no crates): the model's weights stay on disk and the OS
//! pages them in when used, so opening a 40 GB model is instant and doesn't need 40 GB of free RAM.

use std::fs::File;
use std::io;
use std::ops::Deref;

pub struct Mmap {
    ptr: *const u8,
    len: usize,
}

// The mapping is read-only and lives until drop.
unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Deref for Mmap {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

#[cfg(unix)]
mod sys {
    use std::ffi::c_void;
    extern "C" {
        pub fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> i32;
    }
    pub const PROT_READ: i32 = 1;
    pub const MAP_PRIVATE: i32 = 2;
}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;
    pub type Handle = *mut c_void;
    #[link(name = "kernel32")]
    extern "system" {
        pub fn CreateFileMappingW(file: Handle, attrs: *mut c_void, protect: u32, max_hi: u32, max_lo: u32, name: *const u16) -> Handle;
        pub fn MapViewOfFile(map: Handle, access: u32, off_hi: u32, off_lo: u32, bytes: usize) -> *mut c_void;
        pub fn UnmapViewOfFile(addr: *const c_void) -> i32;
        pub fn CloseHandle(h: Handle) -> i32;
    }
    pub const PAGE_READONLY: u32 = 0x02;
    pub const FILE_MAP_READ: u32 = 0x04;
}

impl Mmap {
    pub fn open(file: &File) -> io::Result<Mmap> {
        let len = file.metadata()?.len();
        let len = usize::try_from(len).map_err(|_| io::Error::new(io::ErrorKind::Other, "file too large for this machine"))?;
        if len == 0 {
            return Ok(Mmap { ptr: std::ptr::null(), len: 0 });
        }
        Self::map(file, len)
    }

    #[cfg(unix)]
    fn map(file: &File, len: usize) -> io::Result<Mmap> {
        use std::os::unix::io::AsRawFd;
        let p = unsafe { sys::mmap(std::ptr::null_mut(), len, sys::PROT_READ, sys::MAP_PRIVATE, file.as_raw_fd(), 0) };
        if p as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(Mmap { ptr: p as *const u8, len })
    }

    #[cfg(windows)]
    fn map(file: &File, len: usize) -> io::Result<Mmap> {
        use std::os::windows::io::AsRawHandle;
        unsafe {
            let m = sys::CreateFileMappingW(file.as_raw_handle() as sys::Handle, std::ptr::null_mut(), sys::PAGE_READONLY, 0, 0, std::ptr::null());
            if m.is_null() {
                return Err(io::Error::last_os_error());
            }
            let p = sys::MapViewOfFile(m, sys::FILE_MAP_READ, 0, 0, 0);
            let err = io::Error::last_os_error();
            // the view keeps the mapping alive
            sys::CloseHandle(m);
            if p.is_null() {
                return Err(err);
            }
            Ok(Mmap { ptr: p as *const u8, len })
        }
    }

    #[cfg(not(any(unix, windows)))]
    fn map(_file: &File, _len: usize) -> io::Result<Mmap> {
        Err(io::Error::new(io::ErrorKind::Unsupported, "memory mapping is not available on this system"))
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        if self.len == 0 {
            return;
        }
        #[cfg(unix)]
        unsafe {
            sys::munmap(self.ptr as *mut _, self.len);
        }
        #[cfg(windows)]
        unsafe {
            sys::UnmapViewOfFile(self.ptr as *const _);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn maps_a_file() {
        let p = std::env::temp_dir().join(format!("tessera-mmap-{}.bin", std::process::id()));
        std::fs::write(&p, b"hello tessera").unwrap();
        {
            let f = std::fs::File::open(&p).unwrap();
            let m = super::Mmap::open(&f).unwrap();
            assert_eq!(&m[..], b"hello tessera");
        }
        std::fs::remove_file(&p).unwrap();
    }
}
