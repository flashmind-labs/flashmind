//! The process group a command leaves behind when its shell exits.
//!
//! Every command runs under `setsid`, so a process the shell started in the
//! background stays in the group named by the shell's pid. A [`ProcessGroup`]
//! owns that group: it reports when the last member exits and kills the
//! members when dropped. Only Linux and macOS can follow a group; elsewhere
//! no group is ever captured.

#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(crate) use imp::ProcessGroup;

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(crate) enum ProcessGroup {}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
impl ProcessGroup {
    pub(crate) fn capture(_pid: u32) -> Option<Self> {
        None
    }

    pub(crate) fn release(self) {
        match self {}
    }

    pub(crate) async fn exited(&mut self) {
        match *self {}
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod imp {
    use std::io;

    use tokio::io::Interest;
    use tokio::io::unix::AsyncFd;

    /// Members of a process group that outlived the shell which started it.
    /// Dropping the group kills them; [`Self::release`] leaves them running.
    pub(crate) struct ProcessGroup {
        pgid: libc::pid_t,
        /// The group may still have members to kill.
        armed: bool,
    }

    impl ProcessGroup {
        /// The group of the shell with `pid`, which has just been reaped, or
        /// `None` when no process remains in it.
        pub(crate) fn capture(pid: u32) -> Option<Self> {
            let pgid = libc::pid_t::try_from(pid).ok()?;
            // SAFETY: Signal zero only checks that the group can be signalled.
            // The reaped shell's pid cannot name another group while members
            // remain, and an empty group is detected below.
            let result = unsafe { libc::kill(-pgid, 0) };
            if result == -1 && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
                return None;
            }
            // Zombies keep the group signalable but are not running.
            match members(pgid) {
                Ok(members) if members.is_empty() => None,
                _ => Some(Self { pgid, armed: true }),
            }
        }

        /// Forget the group without killing it.
        pub(crate) fn release(mut self) {
            self.armed = false;
        }

        /// Wait until the group has no running member. Returns early, with the
        /// group left running, when its members cannot be watched.
        pub(crate) async fn exited(&mut self) {
            loop {
                let pids = match members(self.pgid) {
                    Ok(pids) => pids,
                    Err(error) => {
                        tracing::warn!(%error, "failed to list command process group");
                        self.armed = false;
                        return;
                    }
                };
                if pids.is_empty() {
                    self.armed = false;
                    return;
                }
                match watch(self.pgid, pids).await {
                    Watch::Changed => {}
                    Watch::Unwatchable => {
                        // Left running rather than killed for being unwatchable.
                        self.armed = false;
                        return;
                    }
                }
            }
        }
    }

    impl Drop for ProcessGroup {
        fn drop(&mut self) {
            if !self.armed {
                return;
            }
            #[cfg(target_os = "linux")]
            {
                // Freeze the group so it cannot fork while its tree is read.
                // SAFETY: The negated pgid addresses only the group created by setsid.
                unsafe { libc::kill(-self.pgid, libc::SIGSTOP) };
                match members(self.pgid) {
                    Ok(pids) => crate::bash::kill_tree(&pids),
                    Err(error) => {
                        tracing::warn!(%error, "failed to list command process group");
                    }
                }
            }
            // SAFETY: The negated pgid addresses only the group created by setsid.
            let result = unsafe { libc::kill(-self.pgid, libc::SIGKILL) };
            if result == -1 {
                let error = io::Error::last_os_error();
                if error.raw_os_error() != Some(libc::ESRCH) {
                    tracing::warn!(%error, "failed to kill command process group");
                }
            }
        }
    }

    enum Watch {
        /// A member exited, or all had gone already: list the group again.
        Changed,
        /// No member could be watched, for a reason other than exiting.
        Unwatchable,
    }

    #[cfg(target_os = "linux")]
    fn members(pgid: libc::pid_t) -> io::Result<Vec<libc::pid_t>> {
        let mut pids = Vec::new();
        for entry in std::fs::read_dir("/proc")? {
            let Ok(entry) = entry else { continue };
            let Some(pid) = entry
                .file_name()
                .to_str()
                .and_then(|name| name.parse::<libc::pid_t>().ok())
            else {
                continue;
            };
            // A process may exit between listing and reading.
            let Ok(stat) = std::fs::read_to_string(entry.path().join("stat")) else {
                continue;
            };
            if let Some((state, _, group)) = crate::bash::parse_stat(&stat)
                && state != 'Z'
                && group == pgid
            {
                pids.push(pid);
            }
        }
        Ok(pids)
    }

    #[cfg(target_os = "linux")]
    async fn watch(pgid: libc::pid_t, pids: Vec<libc::pid_t>) -> Watch {
        use crate::bash::{ProcessHandle, process_disappeared};

        let mut watched = Vec::new();
        let mut failed = false;
        for pid in pids {
            let process = match ProcessHandle::open(pid) {
                Ok(process) => process,
                Err(error) if process_disappeared(&error) => continue,
                Err(error) => {
                    tracing::warn!(%error, "failed to watch command process");
                    failed = true;
                    continue;
                }
            };
            // The pinned directory is this process whatever its pid becomes,
            // so a reused pid is told apart from the member.
            match process.pgrp() {
                Ok(group) if group == pgid => {}
                Ok(_) => continue,
                Err(error) if process_disappeared(&error) => continue,
                Err(error) => {
                    tracing::warn!(%error, "failed to inspect command process");
                    failed = true;
                    continue;
                }
            }
            // SAFETY: The handle owns the pidfd and keeps it open until the
            // AsyncFd drops it; nothing else closes or replaces it.
            match unsafe { AsyncFd::register_with_interest(process, Interest::READABLE) } {
                Ok(descriptor) => watched.push(descriptor),
                Err(error) => {
                    tracing::warn!(%error, "failed to watch command process");
                    failed = true;
                }
            }
        }
        if watched.is_empty() {
            return if failed {
                Watch::Unwatchable
            } else {
                Watch::Changed
            };
        }
        // A pidfd becomes readable when its process exits.
        let readable = watched
            .iter()
            .map(|descriptor| Box::pin(descriptor.readable()));
        let (ready, ..) = futures_util::future::select_all(readable).await;
        match ready {
            Ok(_) => Watch::Changed,
            Err(error) => {
                tracing::warn!(%error, "failed to wait for command process");
                Watch::Unwatchable
            }
        }
    }

    #[cfg(target_os = "macos")]
    fn members(pgid: libc::pid_t) -> io::Result<Vec<libc::pid_t>> {
        const PID_SIZE: usize = std::mem::size_of::<libc::pid_t>();
        // Unlike proc_listpids, it counts pids, not bytes.
        // SAFETY: A null buffer of size zero asks for the number of pids.
        let size = listed(|| unsafe { libc::proc_listpgrppids(pgid, std::ptr::null_mut(), 0) })?;
        // Room for members that start between the two calls.
        let mut pids = vec![0 as libc::pid_t; size + 16];
        let bytes = libc::c_int::try_from(pids.len() * PID_SIZE).map_err(io::Error::other)?;
        // SAFETY: The buffer holds `bytes` bytes of writable pid_t values.
        let written =
            listed(|| unsafe { libc::proc_listpgrppids(pgid, pids.as_mut_ptr().cast(), bytes) })?;
        pids.truncate(written);
        pids.retain(|&pid| pid > 0 && !is_zombie(pid));
        Ok(pids)
    }

    /// The pid count a `proc_listpgrppids` call returned. It returns zero
    /// both for an empty group and on error, so errno tells them apart.
    #[cfg(target_os = "macos")]
    fn listed(call: impl FnOnce() -> libc::c_int) -> io::Result<usize> {
        // SAFETY: __error returns this thread's errno location.
        unsafe { *libc::__error() = 0 };
        let count = call();
        let error = io::Error::last_os_error();
        match count {
            0 if !matches!(error.raw_os_error(), Some(0 | libc::ESRCH)) => Err(error),
            count => usize::try_from(count).map_err(|_| error),
        }
    }

    /// Whether `pid` is a zombie, or gone. A nonzero argument makes XNU look
    /// zombies up too; with zero they fail as if gone.
    #[cfg(target_os = "macos")]
    fn is_zombie(pid: libc::pid_t) -> bool {
        // SAFETY: proc_bsdinfo is plain integers and bytes, valid when zeroed.
        let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
        let size = std::mem::size_of::<libc::proc_bsdinfo>();
        // SAFETY: The buffer is one proc_bsdinfo of the stated size.
        let written = unsafe {
            libc::proc_pidinfo(
                pid,
                libc::PROC_PIDTBSDINFO,
                1,
                std::ptr::from_mut(&mut info).cast(),
                size as libc::c_int,
            )
        };
        written <= 0 || info.pbi_status == libc::SZOMB
    }

    #[cfg(target_os = "macos")]
    async fn watch(pgid: libc::pid_t, pids: Vec<libc::pid_t>) -> Watch {
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

        // SAFETY: kqueue takes no arguments.
        let queue = unsafe { libc::kqueue() };
        if queue == -1 {
            tracing::warn!(error = %io::Error::last_os_error(), "failed to create kqueue");
            return Watch::Unwatchable;
        }
        // SAFETY: The descriptor is fresh and owned here exactly once.
        let queue = unsafe { OwnedFd::from_raw_fd(queue) };
        let mut registered = 0;
        let mut failed = false;
        for pid in pids {
            let change = libc::kevent {
                ident: pid as libc::uintptr_t,
                filter: libc::EVFILT_PROC,
                flags: libc::EV_ADD | libc::EV_ONESHOT,
                fflags: libc::NOTE_EXIT,
                data: 0,
                udata: std::ptr::null_mut(),
            };
            // SAFETY: One valid change is submitted and no events are requested.
            let result = unsafe {
                libc::kevent(
                    queue.as_raw_fd(),
                    &change,
                    1,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                )
            };
            if result == -1 {
                let error = io::Error::last_os_error();
                // The member exited before it could be registered.
                if error.raw_os_error() != Some(libc::ESRCH) {
                    tracing::warn!(%error, "failed to watch command process");
                    failed = true;
                }
                continue;
            }
            // SAFETY: getpgid only reads process state.
            if unsafe { libc::getpgid(pid) } == pgid {
                registered += 1;
            }
        }
        if registered == 0 {
            return if failed {
                Watch::Unwatchable
            } else {
                Watch::Changed
            };
        }
        // The queue is readable while an exit event is pending.
        // SAFETY: The OwnedFd keeps the kqueue open until the AsyncFd drops it.
        let queue = match unsafe { AsyncFd::register_with_interest(queue, Interest::READABLE) } {
            Ok(queue) => queue,
            Err(error) => {
                tracing::warn!(%error, "failed to watch command processes");
                return Watch::Unwatchable;
            }
        };
        match queue.readable().await {
            Ok(_) => Watch::Changed,
            Err(error) => {
                tracing::warn!(%error, "failed to wait for command process");
                Watch::Unwatchable
            }
        }
    }
}
