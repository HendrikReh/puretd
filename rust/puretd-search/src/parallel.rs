//! Apple Silicon thread-pool scheduling (`QOS_CLASS_USER_INITIATED`),
//! cancellation (`CancelToken`), and progressive depth updates.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use rayon::ThreadPool;

/// Cooperative cancellation handle shared between caller/UI and search workers.
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    flag: Arc<AtomicBool>,
}

impl CancelToken {
    pub fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Request cancellation of any in-flight search or rollout.
    #[inline]
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
    }

    /// Check whether cancellation has been requested.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }

    /// Reset the token for reuse.
    #[inline]
    pub fn reset(&self) {
        self.flag.store(false, Ordering::Release);
    }
}

#[cfg(target_os = "macos")]
fn sysctl_usize(name: &std::ffi::CStr) -> Option<usize> {
    let mut val: libc::c_int = 0;
    let mut size: libc::size_t = std::mem::size_of::<libc::c_int>();
    // SAFETY: `name` is a valid NUL-terminated C string, `val` is a valid
    // writable `c_int` buffer of length `size`, and no new value is written.
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&mut val as *mut libc::c_int).cast::<libc::c_void>(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && val > 0 {
        Some(val as usize)
    } else {
        None
    }
}

#[inline]
fn fallback_parallelism() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Detect the default Apple Silicon performance-core count (`hw.perflevel0.physicalcpu`),
/// falling back to `std::thread::available_parallelism()`.
pub fn default_pcore_threads() -> usize {
    #[cfg(target_os = "macos")]
    {
        if let Some(n) = sysctl_usize(c"hw.perflevel0.physicalcpu") {
            return n;
        }
    }
    fallback_parallelism()
}

/// Detect the total physical core count (`10P + 4E = 14` on M4 Pro) for rollouts.
pub fn default_all_core_threads() -> usize {
    #[cfg(target_os = "macos")]
    {
        if let Some(n) = sysctl_usize(c"hw.physicalcpu") {
            return n;
        }
    }
    fallback_parallelism()
}

/// Apply `QOS_CLASS_USER_INITIATED` to the current thread on macOS (no-op elsewhere).
pub fn set_current_thread_qos_user_initiated() {
    #[cfg(target_os = "macos")]
    {
        const QOS_CLASS_USER_INITIATED: libc::c_uint = 0x19;
        extern "C" {
            fn pthread_set_qos_class_self_np(
                qos_class: libc::c_uint,
                relative_priority: libc::c_int,
            ) -> libc::c_int;
        }
        // SAFETY: `pthread_set_qos_class_self_np` operates only on the calling thread
        // with a valid Darwin QoS class (`QOS_CLASS_USER_INITIATED = 0x19`) and priority `0`.
        unsafe {
            let _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
        }
    }
}

/// Build a dedicated `rayon::ThreadPool` configured with `QOS_CLASS_USER_INITIATED`
/// on every worker thread.
pub fn build_pcore_pool(threads: usize) -> Result<ThreadPool, rayon::ThreadPoolBuildError> {
    let n = threads.max(1);
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .thread_name(|i| format!("puretd-worker-{i}"))
        .start_handler(|_| set_current_thread_qos_user_initiated())
        .build()
}

/// Build a dedicated `rayon::ThreadPool` sized for all physical cores (e.g. 10P + 4E = 14
/// on Apple Silicon M4 Pro) without restricting workers to P-cores only.
///
/// Passing `threads == 0` defaults to [`default_all_core_threads()`].
pub fn build_all_core_pool(threads: usize) -> Result<ThreadPool, rayon::ThreadPoolBuildError> {
    let n = if threads == 0 {
        default_all_core_threads().max(1)
    } else {
        threads
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .thread_name(|i| format!("puretd-rollout-{i}"))
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    #[test]
    fn detect_core_counts() {
        let pcores = default_pcore_threads();
        let all_cores = default_all_core_threads();
        println!("Detected Apple Silicon cores: P-cores={pcores}, all_physical={all_cores}");
        assert!(pcores >= 1);
        assert!(all_cores >= pcores);
    }

    #[test]
    fn cancel_token_basic_and_cross_thread() {
        let token = CancelToken::new();
        let cloned = token.clone();
        assert!(!token.is_cancelled());
        assert!(!cloned.is_cancelled());

        token.cancel();
        assert!(token.is_cancelled());
        assert!(cloned.is_cancelled());

        token.reset();
        assert!(!token.is_cancelled());
        assert!(!cloned.is_cancelled());

        let worker_tok = token.clone();
        let handle = std::thread::spawn(move || {
            while !worker_tok.is_cancelled() {
                std::thread::yield_now();
            }
            true
        });
        token.cancel();
        assert!(handle.join().expect("cancel worker panicked"));
    }

    #[test]
    fn build_pcore_pool_runs_parallel_work_and_sets_qos() {
        let pool = build_pcore_pool(10).expect("failed to build 10-thread pcore pool");
        assert_eq!(pool.current_num_threads(), 10);

        let sum: u64 = pool.install(|| (1u64..=10_000).into_par_iter().map(|x| x * x).sum());
        let expected: u64 = (1u64..=10_000).map(|x| x * x).sum();
        assert_eq!(sum, expected);

        #[cfg(target_os = "macos")]
        {
            const QOS_CLASS_USER_INITIATED: libc::c_uint = 0x19;
            extern "C" {
                fn pthread_get_qos_class_np(
                    thread: libc::pthread_t,
                    qos_class: *mut libc::c_uint,
                    relative_priority: *mut libc::c_int,
                ) -> libc::c_int;
            }
            let qos_values: Vec<libc::c_uint> = pool.install(|| {
                (0..64)
                    .into_par_iter()
                    .map(|_| {
                        let mut qos: libc::c_uint = 0;
                        let mut rel: libc::c_int = 0;
                        let rc = unsafe {
                            pthread_get_qos_class_np(libc::pthread_self(), &mut qos, &mut rel)
                        };
                        assert_eq!(rc, 0, "pthread_get_qos_class_np failed");
                        qos
                    })
                    .collect()
            });
            assert!(
                qos_values.iter().all(|&q| q == QOS_CLASS_USER_INITIATED),
                "expected all workers to run at QOS_CLASS_USER_INITIATED (0x19), got {qos_values:?}"
            );
        }

        // Zero threads clamps cleanly to 1.
        let single = build_pcore_pool(0).expect("failed to build 1-thread pool");
        assert_eq!(single.current_num_threads(), 1);
        let v = single.install(|| [1u32, 2, 3, 4].into_par_iter().sum::<u32>());
        assert_eq!(v, 10);
    }

    #[test]
    fn build_all_core_pool_uses_all_physical_cores() {
        let all_default = build_all_core_pool(0).expect("failed to build default all-core pool");
        assert_eq!(
            all_default.current_num_threads(),
            default_all_core_threads().max(1)
        );
        let sum: u64 = all_default.install(|| (1u64..=10_000).into_par_iter().map(|x| x * x).sum());
        let expected: u64 = (1u64..=10_000).map(|x| x * x).sum();
        assert_eq!(sum, expected);

        let explicit = build_all_core_pool(4).expect("failed to build 4-thread rollout pool");
        assert_eq!(explicit.current_num_threads(), 4);
    }
}
