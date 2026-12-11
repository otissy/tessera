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
        let len = usize::try_from(len).map_err(|_| io::Error::other("file too large for this machine"))?;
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

    /// Touch one byte of every page in [start, end), on all threads, so later reads find the pages mapped: the
    /// first read of a mapped page is a page fault (microseconds on Windows even when the file is cached), and a
    /// mixture-of-experts model meets thousands of new expert pages per token.
    pub fn prefault(&self, start: usize, end: usize) {
        const PAGE: usize = 4096;
        const CHUNK: usize = 32 << 20;
        let end = end.min(self.len);
        if start >= end {
            return;
        }
        let base = self.ptr as usize;
        // own short-lived threads: the shared pool may not exist yet, and starting it here would fix its size
        let n = (end - start).div_ceil(CHUNK);
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|sc| {
            for _ in 0..tessera_cpu::pool::default_threads().min(n) {
                sc.spawn(|| loop {
                    let t = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if t >= n {
                        break;
                    }
                    let (a, b) = (start + t * CHUNK, (start + (t + 1) * CHUNK).min(end));
                    let mut acc = 0u8;
                    let mut o = a;
                    while o < b {
                        // SAFETY: o is inside the mapping
                        acc ^= unsafe { std::ptr::read_volatile((base + o) as *const u8) };
                        o = (o / PAGE + 1) * PAGE;
                    }
                    std::hint::black_box(acc);
                });
            }
        });
    }
}

/// One or more mapped files seen as one range of bytes: file i starts where file i - 1 ends (split models,
/// `x-00001-of-00002.gguf`). A slice never crosses two files: every tensor lives in one.
pub struct Maps {
    /// (first byte in the combined range, mapping)
    parts: Vec<(usize, Mmap)>,
    len: usize,
}

impl Maps {
    pub fn new(maps: Vec<Mmap>) -> Maps {
        let mut parts = Vec::with_capacity(maps.len());
        let mut len = 0;
        for m in maps {
            let n = m.len;
            parts.push((len, m));
            len += n;
        }
        Maps { parts, len }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// Bytes start..start+n, if they lie inside one file.
    pub fn get(&self, start: usize, n: usize) -> Option<&[u8]> {
        let i = self.parts.partition_point(|(b, _)| *b <= start).checked_sub(1)?;
        let (base, m) = &self.parts[i];
        let off = start - base;
        m.get(off..off.checked_add(n)?)
    }

    /// Bytes start..start+n (checked when the model was loaded).
    pub fn bytes(&self, start: usize, n: usize) -> &[u8] {
        self.get(start, n).expect("weights inside one file")
    }

    /// `Mmap::prefault` over the combined range.
    pub fn prefault(&self, start: usize, end: usize) {
        for (base, m) in &self.parts {
            let (a, b) = (start.max(*base), end.min(base + m.len));
            if a < b {
                m.prefault(a - base, b - base);
            }
        }
    }
}

/// Physical memory free for use (including the OS file cache), if the OS says.
pub fn available_ram() -> Option<u64> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            length: u32,
            load: u32,
            total_phys: u64,
            avail_phys: u64,
            rest: [u64; 5],
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalMemoryStatusEx(s: *mut MemoryStatusEx) -> i32;
        }
        let mut s = MemoryStatusEx { length: std::mem::size_of::<MemoryStatusEx>() as u32, load: 0, total_phys: 0, avail_phys: 0, rest: [0; 5] };
        // SAFETY: length set as the API requires
        (unsafe { GlobalMemoryStatusEx(&mut s) } != 0).then_some(s.avail_phys)
    }
    #[cfg(target_os = "linux")]
    {
        let info = std::fs::read_to_string("/proc/meminfo").ok()?;
        let line = info.lines().find(|l| l.starts_with("MemAvailable:"))?;
        line.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kb| kb * 1024)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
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

    #[test]
    fn joins_files() {
        let dir = std::env::temp_dir();
        let (a, b) = (dir.join(format!("tessera-maps-a-{}.bin", std::process::id())), dir.join(format!("tessera-maps-b-{}.bin", std::process::id())));
        std::fs::write(&a, b"hello ").unwrap();
        std::fs::write(&b, b"tessera").unwrap();
        {
            let ms = [&a, &b].map(|p| super::Mmap::open(&std::fs::File::open(p).unwrap()).unwrap());
            let m = super::Maps::new(ms.into());
            assert_eq!(m.len(), 13);
            assert_eq!(m.get(0, 5), Some(&b"hello"[..]));
            assert_eq!(m.get(6, 7), Some(&b"tessera"[..]));
            assert_eq!(m.get(8, 2), Some(&b"ss"[..]));
            // across the two files, or past the end
            assert_eq!(m.get(4, 4), None);
            assert_eq!(m.get(10, 4), None);
        }
        std::fs::remove_file(&a).unwrap();
        std::fs::remove_file(&b).unwrap();
    }
}
