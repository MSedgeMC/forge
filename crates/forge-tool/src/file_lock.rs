//! A lock on a file, released when its holder lets go of it.

use std::fs::File;
use std::io;
use std::ops::{Deref, DerefMut};

/// A file locked for this process alone, unlocked when this is dropped.
///
/// Unlocked, not left to the close: the lock belongs to the open file, and
/// a child forked by any thread shares that file until its `exec` closes
/// the descriptor. Closing ours alone leaves the lock held until then, and
/// whoever waits for it waits for that child too.
#[derive(Debug)]
pub struct LockedFile(File);

impl LockedFile {
    /// Waits for the exclusive lock on `file`.
    pub fn exclusive(file: File) -> io::Result<LockedFile> {
        file.lock()?;
        Ok(LockedFile(file))
    }
}

impl Deref for LockedFile {
    type Target = File;

    fn deref(&self) -> &File {
        &self.0
    }
}

impl DerefMut for LockedFile {
    fn deref_mut(&mut self) -> &mut File {
        &mut self.0
    }
}

impl Drop for LockedFile {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;

    /// The lock is free as soon as its holder is dropped, whoever else
    /// still has the open file: a child forked meanwhile has it until its
    /// `exec`, as the clone has it here.
    #[test]
    fn a_dropped_lock_is_free_while_its_open_file_is_shared() {
        let dir = PrivateDir::new("file-lock").unwrap();
        let path = dir.path().join("lock");
        let open = || File::options().read(true).write(true).create(true).truncate(false).open(&path).unwrap();
        let held = LockedFile::exclusive(open()).unwrap();
        let forked = held.try_clone().unwrap();
        let other = open();
        assert!(other.try_lock().is_err());
        drop(held);
        other.try_lock().expect("the lock outlived its holder");
        drop(forked);
    }
}
