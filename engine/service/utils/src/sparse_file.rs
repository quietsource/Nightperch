use std::fs::File;
use std::io;

/// Extend a header-only file without allocating its unwritten model payload.
pub fn set_sparse_len(file: &File, length: u64) -> io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        use std::ptr::{null, null_mut};
        use windows_sys::Win32::System::{IO::DeviceIoControl, Ioctl::FSCTL_SET_SPARSE};

        let mut returned = 0;
        // A null input marks the file sparse. The borrowed file and output remain
        // alive for this synchronous operation; no overlapped I/O is requested.
        if unsafe {
            DeviceIoControl(
                file.as_raw_handle(),
                FSCTL_SET_SPARSE,
                null(),
                0,
                null_mut(),
                0,
                &mut returned,
                null_mut(),
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
    }
    file.set_len(length)
}
