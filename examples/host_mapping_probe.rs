//! Opt-in hardware probe for spikes S2 and S3 of
//! `explore-component-kernel-ir-and-device-routing`: what the node's driver and
//! container let the Device do with host memory, measured before anything is
//! built on it.
//!
//! Nothing here runs under `cargo test` or in the Provider's CI; run it by hand
//! with `cargo run --release --example host_mapping_probe`. It prints each step
//! with the driver's own error name and carries on after a failed one, so a
//! partial answer is still an answer. On a host with no CUDA driver it prints a
//! line and returns.
//!
//! # What it answers
//!
//! * **S3** (a file-backed mapping the Device can read): can `cuMemHostRegister`
//!   take a read-only `mmap` of a file, with which flags; what does registering
//!   it do to the container's memory accounting (`file`, `file_mapped`,
//!   `unevictable`, `memory.current`, `memory.events`) and to the page cache;
//!   how fast does the Device read it, against an ordinary copy from the same
//!   pages. The tier that pinned 12 GiB starved the page cache under a 24 GiB
//!   container (round 32); this says whether a registered mapping does the same.
//! * **S2** (a Device-side program that waits for the host): the round trip of a
//!   host flag read by a spinning kernel, the same through
//!   `cuStreamWaitValue32`, and whether a stream-captured segment holding a
//!   `cuStreamWaitValue32` on a host-registered flag waits for the host and then
//!   completes.
//!
//! # What it does not answer
//!
//! One run on one node. The file is synthetic (written by this probe, evicted
//! from the page cache before it is mapped), not the export; a kernel waiting on
//! a flag is a latency figure, not a decode step.

#[cfg(not(target_os = "linux"))]
fn main() {
    println!("host_mapping_probe: Linux only");
}

#[cfg(target_os = "linux")]
fn main() {
    probe::run();
}

#[cfg(target_os = "linux")]
mod probe {
    use std::ffi::{CStr, c_char, c_int, c_void};
    use std::fs::{self, File};
    use std::io::Write;
    use std::os::fd::AsRawFd;
    use std::path::{Path, PathBuf};
    use std::ptr;
    use std::sync::Arc;
    use std::sync::atomic::{Ordering, fence};
    use std::time::{Duration, Instant};

    use cudarc::driver::{CudaContext, CudaStream, LaunchConfig, PushKernelArg, sys};
    use cudarc::nvrtc::compile_ptx;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) -> c_int;
    }
    const PROT_READ: c_int = 1;
    const MAP_SHARED: c_int = 1;
    const POSIX_FADV_DONTNEED: c_int = 4;

    const MIB: usize = 1 << 20;
    const GIB: usize = 1 << 30;

    /// The words the host and the Device share, one cache line apart.
    const WORD: usize = 16;
    const REQ: usize = 0;
    const ACK: usize = WORD;
    const MARK_A: usize = 2 * WORD;
    const MARK_B: usize = 3 * WORD;
    const ERR: usize = 4 * WORD;
    const REQ2: usize = 5 * WORD;
    const ACK2: usize = 6 * WORD;
    const GATE: usize = 7 * WORD;

    const KERNELS: &str = r#"
extern "C" __global__ void spin_pingpong(volatile unsigned int* req, volatile unsigned int* ack,
                                         volatile unsigned int* err, unsigned int n, long long budget) {
    long long t0 = clock64();
    for (unsigned int i = 1; i <= n; ++i) {
        while (req[0] < i) {
            if (clock64() - t0 > budget) { err[0] = 0xdead; return; }
        }
        __threadfence_system();
        ack[0] = i;
        __threadfence_system();
        t0 = clock64();
    }
}
extern "C" __global__ void write_word(volatile unsigned int* p, unsigned int v) {
    p[0] = v;
    __threadfence_system();
}
extern "C" __global__ void read_sum(const ulonglong2* p, unsigned long long n16, unsigned long long* out) {
    unsigned long long acc = 0;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += stride) {
        ulonglong2 v = p[i];
        acc += v.x ^ v.y;
    }
    atomicAdd(out, acc);
}
"#;

    fn name_of(res: sys::CUresult) -> String {
        let mut p: *const c_char = ptr::null();
        // SAFETY: the driver writes a pointer to a static string, or leaves it null.
        unsafe {
            let _ = sys::cuGetErrorName(res, &mut p);
        }
        if p.is_null() {
            format!("{res:?}")
        } else {
            // SAFETY: non-null, NUL-terminated and static, per the driver's contract.
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        }
    }

    fn ok(label: &str, res: sys::CUresult) -> bool {
        if res == sys::CUresult::CUDA_SUCCESS {
            println!("  ok    {label}");
            true
        } else {
            println!("  FAIL  {label}: {}", name_of(res));
            false
        }
    }

    fn median(values: &mut [f64]) -> f64 {
        if values.is_empty() {
            return f64::NAN;
        }
        values.sort_by(|a, b| a.total_cmp(b));
        values[values.len() / 2]
    }

    fn quantile(values: &mut [f64], q: f64) -> f64 {
        if values.is_empty() {
            return f64::NAN;
        }
        values.sort_by(|a, b| a.total_cmp(b));
        let at = ((values.len() - 1) as f64 * q).round() as usize;
        values[at]
    }

    fn summarize(label: &str, micros: &mut [f64]) {
        println!(
            "RESULT {label}: n={} median {:.1} us, p90 {:.1} us, p99 {:.1} us, max {:.1} us",
            micros.len(),
            median(micros),
            quantile(micros, 0.90),
            quantile(micros, 0.99),
            quantile(micros, 1.0),
        );
    }

    /// The container's memory accounting, the lines that told round 32's story.
    fn memory_snapshot(tag: &str) {
        println!("  -- memory [{tag}]");
        let cgroup = Path::new("/sys/fs/cgroup");
        for file in ["memory.current", "memory.max", "memory.events"] {
            match fs::read_to_string(cgroup.join(file)) {
                Ok(text) => println!(
                    "     {file}: {}",
                    text.split_whitespace().collect::<Vec<_>>().join(" ")
                ),
                Err(e) => println!("     {file}: unavailable ({e})"),
            }
        }
        if let Ok(stat) = fs::read_to_string(cgroup.join("memory.stat")) {
            let wanted = [
                "anon",
                "file",
                "file_mapped",
                "file_dirty",
                "unevictable",
                "shmem",
                "active_file",
                "inactive_file",
            ];
            let line: Vec<String> = stat
                .lines()
                .filter_map(|l| {
                    let mut it = l.split_whitespace();
                    let (k, v) = (it.next()?, it.next()?);
                    wanted
                        .contains(&k)
                        .then(|| format!("{k}={}MiB", v.parse::<u64>().unwrap_or(0) / MIB as u64))
                })
                .collect();
            println!("     memory.stat: {}", line.join(" "));
        }
        if let Ok(info) = fs::read_to_string("/proc/meminfo") {
            let line: Vec<String> = info
                .lines()
                .filter(|l| {
                    ["MemFree:", "Cached:", "Mlocked:", "Unevictable:", "Mapped:"]
                        .iter()
                        .any(|k| l.starts_with(k))
                })
                .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
                .collect();
            println!("     /proc/meminfo: {}", line.join(" | "));
        }
    }

    struct Mapping {
        ptr: *mut c_void,
        len: usize,
    }

    impl Drop for Mapping {
        fn drop(&mut self) {
            // SAFETY: the mapping was returned by `mmap` with this length.
            unsafe {
                munmap(self.ptr, self.len);
            }
        }
    }

    /// A file of `len` bytes of non-trivial data, written, synced and evicted from the page cache.
    fn make_file(dir: &Path, len: usize) -> Option<(PathBuf, File)> {
        let path = dir.join("magnetar-host-mapping-probe.bin");
        let mut file = match File::create(&path) {
            Ok(f) => f,
            Err(e) => {
                println!("  FAIL  create {}: {e}", path.display());
                return None;
            }
        };
        let mut chunk = vec![0u8; 8 * MIB];
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        for (i, b) in chunk.iter_mut().enumerate() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *b = (x >> ((i % 8) * 8)) as u8;
        }
        let start = Instant::now();
        let mut written = 0;
        while written < len {
            let n = chunk.len().min(len - written);
            if let Err(e) = file.write_all(&chunk[..n]) {
                println!("  FAIL  write {}: {e}", path.display());
                return None;
            }
            written += n;
        }
        let _ = file.sync_all();
        // SAFETY: a valid descriptor and a valid advice value.
        let advised = unsafe { posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) };
        println!(
            "  ok    wrote {} MiB to {} in {:.1} s, posix_fadvise(DONTNEED) = {advised}",
            len / MIB,
            path.display(),
            start.elapsed().as_secs_f64()
        );
        let reopened = File::open(&path).ok()?;
        Some((path, reopened))
    }

    fn map_read_only(file: &File, len: usize) -> Option<Mapping> {
        // SAFETY: a read-only shared mapping of a file at least `len` bytes long.
        let p = unsafe {
            mmap(
                ptr::null_mut(),
                len,
                PROT_READ,
                MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if p as usize == usize::MAX {
            println!(
                "  FAIL  mmap of {} MiB: {}",
                len / MIB,
                std::io::Error::last_os_error()
            );
            None
        } else {
            Some(Mapping { ptr: p, len })
        }
    }

    fn print_attributes(dev: sys::CUdevice) {
        use sys::CUdevice_attribute as A;
        let list: &[(&str, A)] = &[
            (
                "COMPUTE_CAPABILITY_MAJOR",
                A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            ),
            (
                "COMPUTE_CAPABILITY_MINOR",
                A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            ),
            (
                "UNIFIED_ADDRESSING",
                A::CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING,
            ),
            (
                "CAN_MAP_HOST_MEMORY",
                A::CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY,
            ),
            (
                "HOST_REGISTER_SUPPORTED",
                A::CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED,
            ),
            (
                "READ_ONLY_HOST_REGISTER_SUPPORTED",
                A::CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED,
            ),
            (
                "CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM",
                A::CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM,
            ),
            (
                "PAGEABLE_MEMORY_ACCESS",
                A::CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,
            ),
            (
                "PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES",
                A::CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,
            ),
            (
                "DIRECT_MANAGED_MEM_ACCESS_FROM_HOST",
                A::CU_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST,
            ),
            (
                "HOST_NATIVE_ATOMIC_SUPPORTED",
                A::CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED,
            ),
            (
                "CAN_USE_STREAM_MEM_OPS_V1",
                A::CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1,
            ),
            (
                "CAN_USE_64_BIT_STREAM_MEM_OPS",
                A::CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS,
            ),
            (
                "GPU_DIRECT_RDMA_SUPPORTED",
                A::CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED,
            ),
            (
                "ASYNC_ENGINE_COUNT",
                A::CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT,
            ),
            (
                "MULTIPROCESSOR_COUNT",
                A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            ),
            ("PCI_BUS_ID", A::CU_DEVICE_ATTRIBUTE_PCI_BUS_ID),
            ("PCI_DEVICE_ID", A::CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID),
        ];
        for (name, attribute) in list {
            let mut value: c_int = -1;
            // SAFETY: a valid out pointer and device.
            let res = unsafe { sys::cuDeviceGetAttribute(&mut value, *attribute, dev) };
            if res == sys::CUresult::CUDA_SUCCESS {
                println!("     {name} = {value}");
            } else {
                println!("     {name}: {}", name_of(res));
            }
        }
    }

    fn attribute(dev: sys::CUdevice, attribute: sys::CUdevice_attribute) -> i32 {
        let mut value: c_int = 0;
        // SAFETY: a valid out pointer and device.
        let res = unsafe { sys::cuDeviceGetAttribute(&mut value, attribute, dev) };
        if res == sys::CUresult::CUDA_SUCCESS {
            value
        } else {
            -1
        }
    }

    /// The Device's side of the measurements: the context, a stream of its own (the legacy
    /// default stream cannot be captured) and the three kernels.
    struct Rig {
        ctx: Arc<CudaContext>,
        stream: Arc<CudaStream>,
        spin: cudarc::driver::CudaFunction,
        write: cudarc::driver::CudaFunction,
        read_sum: cudarc::driver::CudaFunction,
        sm_count: u32,
    }

    fn rig(ordinal: usize, dev: sys::CUdevice, ptx: &cudarc::nvrtc::Ptx) -> Option<Rig> {
        let ctx = match CudaContext::new(ordinal) {
            Ok(c) => c,
            Err(e) => {
                println!("  FAIL  context for device {ordinal}: {e}");
                return None;
            }
        };
        let module = match ctx.load_module(ptx.clone()) {
            Ok(m) => m,
            Err(e) => {
                println!("  FAIL  load module: {e}");
                return None;
            }
        };
        let load = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| println!("  FAIL  load {name}: {e}"))
                .ok()
        };
        let spin = load("spin_pingpong")?;
        let write = load("write_word")?;
        let read_sum = load("read_sum")?;
        let stream = match ctx.new_stream() {
            Ok(s) => s,
            Err(e) => {
                println!("  FAIL  new stream: {e}");
                return None;
            }
        };
        let sm_count = attribute(
            dev,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        )
        .max(1) as u32;
        Some(Rig {
            ctx,
            stream,
            spin,
            write,
            read_sum,
            sm_count,
        })
    }

    fn one_thread() -> LaunchConfig {
        LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    /// Reads `bytes` once from `ptr` (a Device-visible address) with a kernel, `repeats` times.
    fn read_with_kernel(rig: &Rig, ptr: u64, bytes: usize, repeats: usize) -> Vec<f64> {
        let mut out: sys::CUdeviceptr = 0;
        // SAFETY: a valid out pointer; the context is current on this thread.
        if !ok("cuMemAlloc (kernel result word)", unsafe {
            sys::cuMemAlloc_v2(&mut out, 8)
        }) {
            return Vec::new();
        }
        let n16 = (bytes / 16) as u64;
        let cfg = LaunchConfig {
            grid_dim: (rig.sm_count * 8, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut gbps = Vec::new();
        for _ in 0..repeats {
            let start = Instant::now();
            let mut b = rig.stream.launch_builder(&rig.read_sum);
            b.arg(&ptr).arg(&n16).arg(&out);
            // SAFETY: the pointer covers `bytes` readable bytes for the whole launch.
            let launched = unsafe { b.launch(cfg) };
            let synced = rig.stream.synchronize();
            let secs = start.elapsed().as_secs_f64();
            match (launched, synced) {
                (Ok(_), Ok(())) => gbps.push(bytes as f64 / secs / 1e9),
                (l, s) => {
                    println!(
                        "  FAIL  zero-copy kernel read: launch {:?}, sync {:?}",
                        l.err(),
                        s.err()
                    );
                    break;
                }
            }
        }
        // SAFETY: allocated above.
        unsafe {
            let _ = sys::cuMemFree_v2(out);
        }
        gbps
    }

    /// An ordinary host-to-Device copy of `bytes` from `src`, `repeats` times, in GB/s.
    fn copy_from(rig: &Rig, src: *const c_void, bytes: usize, repeats: usize) -> Vec<f64> {
        let mut dst: sys::CUdeviceptr = 0;
        // SAFETY: a valid out pointer; the context is current on this thread.
        if !ok("cuMemAlloc (copy target)", unsafe {
            sys::cuMemAlloc_v2(&mut dst, bytes)
        }) {
            return Vec::new();
        }
        let mut gbps = Vec::new();
        for _ in 0..repeats {
            let start = Instant::now();
            // SAFETY: `src` covers `bytes` readable bytes and `dst` was allocated with that size.
            let res = unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src, bytes, rig.stream.cu_stream()) };
            if res != sys::CUresult::CUDA_SUCCESS {
                println!("  FAIL  cuMemcpyHtoDAsync: {}", name_of(res));
                break;
            }
            if rig.stream.synchronize().is_err() {
                break;
            }
            gbps.push(bytes as f64 / start.elapsed().as_secs_f64() / 1e9);
        }
        // SAFETY: allocated above.
        unsafe {
            let _ = sys::cuMemFree_v2(dst);
        }
        gbps
    }

    fn fmt_list(values: &[f64]) -> String {
        values
            .iter()
            .map(|v| format!("{v:.2}"))
            .collect::<Vec<_>>()
            .join(" / ")
    }

    /// The size of one expert matrix as the arena copies it (a gate, up or down matrix is about 0.47 MB).
    const PIECE: usize = 480 * 1024;
    const PIECES: usize = 1500;

    fn piece_offsets(span: usize) -> Vec<usize> {
        let slots = ((span - PIECE) / 4096) as u64;
        let mut x: u64 = 0x2545_F491_4F6C_DD1D;
        (0..PIECES)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x % slots) as usize * 4096
            })
            .collect()
    }

    fn piece_line(label: &str, micros: &mut [f64]) {
        let med = median(micros);
        println!(
            "RESULT {label}: median {med:.1} us a piece = {:.2} GB/s, p90 {:.1} us, max {:.1} us",
            PIECE as f64 / med / 1e3,
            quantile(micros, 0.90),
            quantile(micros, 1.0),
        );
    }

    /// Touches one byte of every page, so that the pieces below are read from the page cache.
    fn warm(mapping: &Mapping) -> u64 {
        let mut sum = 0u64;
        let base = mapping.ptr.cast::<u8>();
        let mut at = 0;
        while at < mapping.len {
            // SAFETY: inside the read-only mapping.
            sum += u64::from(unsafe { ptr::read_volatile(base.add(at)) });
            at += 4096;
        }
        sum
    }

    /// Moves expert-matrix-sized pieces from random places of a mapped file to the Device, the ways a miss
    /// could travel: one copy at a time, eight in flight, through a pinned staging buffer the CPU fills
    /// (what the arena does today), and read in place by a kernel.
    fn piece_costs(
        rig: &Rig,
        ordinal: usize,
        mapping: &Mapping,
        state: &str,
        device_ptr: Option<u64>,
    ) {
        let offsets = piece_offsets(mapping.len);
        let base = mapping.ptr.cast::<u8>();
        let stream = rig.stream.cu_stream();
        let mut dst: sys::CUdeviceptr = 0;
        // SAFETY: a valid out pointer; the context is current on this thread.
        if !ok("cuMemAlloc (piece targets)", unsafe {
            sys::cuMemAlloc_v2(&mut dst, 8 * PIECE)
        }) {
            return;
        }
        let copy = |off: usize, slot: usize| -> bool {
            // SAFETY: the piece lies inside the mapping and the target holds eight pieces.
            let res = unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    dst + (slot * PIECE) as u64,
                    base.add(off).cast(),
                    PIECE,
                    stream,
                )
            };
            res == sys::CUresult::CUDA_SUCCESS
        };

        let mut micros = Vec::with_capacity(PIECES);
        for &off in &offsets {
            let start = Instant::now();
            if !copy(off, 0) || rig.stream.synchronize().is_err() {
                println!("  FAIL  a piece copy ({state})");
                break;
            }
            micros.push(start.elapsed().as_secs_f64() * 1e6);
        }
        piece_line(
            &format!(
                "device {ordinal} {state}, {} KiB pieces, HtoD one at a time",
                PIECE / 1024
            ),
            &mut micros,
        );

        let start = Instant::now();
        let mut done = 0;
        let mut failed = false;
        for group in offsets.chunks(8) {
            let mut submitted = 0;
            for (slot, &off) in group.iter().enumerate() {
                if !copy(off, slot) {
                    println!("  FAIL  a pipelined piece copy ({state})");
                    failed = true;
                    break;
                }
                submitted += 1;
            }
            if rig.stream.synchronize().is_err() {
                println!("  FAIL  synchronize after a pipelined group ({state})");
                failed = true;
            }
            if failed {
                break;
            }
            done += submitted;
        }
        if failed {
            println!(
                "  FAIL  device {ordinal} {state}, {} KiB pieces, HtoD eight in flight: no rate, a copy was refused or did not finish",
                PIECE / 1024
            );
        } else {
            let per_piece = start.elapsed().as_secs_f64() * 1e6 / done.max(1) as f64;
            println!(
                "RESULT device {ordinal} {state}, {} KiB pieces, HtoD eight in flight: {per_piece:.1} us a piece = {:.2} GB/s",
                PIECE / 1024,
                PIECE as f64 / per_piece / 1e3
            );
        }

        let mut stage: *mut c_void = ptr::null_mut();
        // SAFETY: a valid out pointer; the context is current on this thread.
        let staged =
            unsafe { sys::cuMemHostAlloc(&mut stage, PIECE, sys::CU_MEMHOSTALLOC_PORTABLE) };
        if ok("cuMemHostAlloc (staging piece)", staged) {
            let mut micros = Vec::with_capacity(PIECES);
            for &off in &offsets {
                let start = Instant::now();
                // SAFETY: the piece lies inside the mapping; the staging buffer holds one piece.
                unsafe { ptr::copy_nonoverlapping(base.add(off), stage.cast::<u8>(), PIECE) };
                // SAFETY: the staging buffer is pinned and the target holds the piece.
                let res = unsafe { sys::cuMemcpyHtoDAsync_v2(dst, stage, PIECE, stream) };
                if res != sys::CUresult::CUDA_SUCCESS || rig.stream.synchronize().is_err() {
                    println!("  FAIL  a staged piece copy ({state})");
                    break;
                }
                micros.push(start.elapsed().as_secs_f64() * 1e6);
            }
            piece_line(
                &format!(
                    "device {ordinal} {state}, {} KiB pieces, CPU copy to pinned staging then HtoD",
                    PIECE / 1024
                ),
                &mut micros,
            );
            // SAFETY: allocated above, nothing is in flight.
            unsafe {
                let _ = sys::cuMemFreeHost(stage);
            }
        }

        if let Some(device_ptr) = device_ptr {
            let mut out: sys::CUdeviceptr = 0;
            // SAFETY: a valid out pointer.
            if ok("cuMemAlloc (kernel result word)", unsafe {
                sys::cuMemAlloc_v2(&mut out, 8)
            }) {
                let n16 = (PIECE / 16) as u64;
                let cfg = LaunchConfig {
                    grid_dim: (rig.sm_count * 4, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut micros = Vec::with_capacity(PIECES);
                for &off in &offsets {
                    let piece = device_ptr + off as u64;
                    let start = Instant::now();
                    let mut b = rig.stream.launch_builder(&rig.read_sum);
                    b.arg(&piece).arg(&n16).arg(&out);
                    // SAFETY: the piece lies inside the registered mapping.
                    if unsafe { b.launch(cfg) }.is_err() || rig.stream.synchronize().is_err() {
                        println!("  FAIL  a zero-copy piece read ({state})");
                        break;
                    }
                    micros.push(start.elapsed().as_secs_f64() * 1e6);
                }
                piece_line(
                    &format!(
                        "device {ordinal} {state}, {} KiB pieces, read in place by a kernel",
                        PIECE / 1024
                    ),
                    &mut micros,
                );
                // SAFETY: allocated above, nothing is in flight.
                unsafe {
                    let _ = sys::cuMemFree_v2(out);
                }
            }
        }
        // SAFETY: allocated above, nothing is in flight.
        unsafe {
            let _ = sys::cuMemFree_v2(dst);
        }
    }

    /// S3: register read-only file mappings and measure what they cost and how fast the Device reads them.
    fn file_mapping(rig: &Rig, ordinal: usize, dir: &Path, file_bytes: usize) {
        println!("== S3 on device {ordinal}: a file-backed mapping");
        let Some((path, file)) = make_file(dir, file_bytes) else {
            return;
        };
        let Some(mapping) = map_read_only(&file, file_bytes) else {
            let _ = fs::remove_file(&path);
            return;
        };
        memory_snapshot("file written and evicted, mapped, not touched");

        let combos: [(&str, u32); 4] = [
            (
                "READ_ONLY|DEVICEMAP",
                sys::CU_MEMHOSTREGISTER_READ_ONLY | sys::CU_MEMHOSTREGISTER_DEVICEMAP,
            ),
            ("READ_ONLY", sys::CU_MEMHOSTREGISTER_READ_ONLY),
            ("DEVICEMAP", sys::CU_MEMHOSTREGISTER_DEVICEMAP),
            ("none", 0),
        ];

        println!("  -- which flags the driver accepts, 64 MiB");
        let probe_len = (64 * MIB).min(file_bytes);
        for (label, flags) in combos {
            // SAFETY: the range lies inside the mapping.
            let res = unsafe { sys::cuMemHostRegister_v2(mapping.ptr, probe_len, flags) };
            if ok(&format!("cuMemHostRegister 64 MiB, flags {label}"), res) {
                // SAFETY: registered just above.
                let un = unsafe { sys::cuMemHostUnregister(mapping.ptr) };
                ok("cuMemHostUnregister", un);
            }
        }

        for len in [GIB.min(file_bytes), file_bytes] {
            if len == 0 {
                continue;
            }
            println!("  -- {} MiB", len / MIB);
            // Before registering: an ordinary copy from the pageable mapping, cold then warm.
            let chunk = (256 * MIB).min(len);
            let pageable = copy_from(rig, mapping.ptr, chunk, 3);
            println!(
                "RESULT device {ordinal} pageable HtoD from the mapping, {} MiB x3 (GB/s, first read cold): {}",
                chunk / MIB,
                fmt_list(&pageable)
            );

            if len == file_bytes {
                println!(
                    "  -- the page cache is warmed (sum {}), then the pieces from the pageable mapping",
                    warm(&mapping)
                );
                piece_costs(rig, ordinal, &mapping, "pageable mapping", None);
            }
            let mut registered_with = None;
            for (label, flags) in combos {
                memory_snapshot(&format!("before register {label}, {} MiB", len / MIB));
                let start = Instant::now();
                // SAFETY: the range lies inside the mapping.
                let res = unsafe { sys::cuMemHostRegister_v2(mapping.ptr, len, flags) };
                let secs = start.elapsed().as_secs_f64();
                if ok(
                    &format!(
                        "cuMemHostRegister {} MiB, flags {label}: {secs:.2} s",
                        len / MIB
                    ),
                    res,
                ) {
                    registered_with = Some((label, flags));
                    break;
                }
            }
            let Some((label, flags)) = registered_with else {
                println!(
                    "RESULT device {ordinal} {} MiB: no flag combination registers the mapping",
                    len / MIB
                );
                continue;
            };
            memory_snapshot(&format!("registered {label}, {} MiB", len / MIB));

            let mut dptr: sys::CUdeviceptr = 0;
            // SAFETY: a valid out pointer and a registered range.
            let got = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dptr, mapping.ptr, 0) };
            let mapped = flags & sys::CU_MEMHOSTREGISTER_DEVICEMAP != 0;
            if ok(
                &format!(
                    "cuMemHostGetDevicePointer: {dptr:#x} (host {:#x})",
                    mapping.ptr as usize
                ),
                got,
            ) && mapped
            {
                let zero_copy = read_with_kernel(rig, dptr, len.min(GIB), 3);
                println!(
                    "RESULT device {ordinal} zero-copy kernel read of the registered mapping, {} MiB x3 (GB/s): {}",
                    len.min(GIB) / MIB,
                    fmt_list(&zero_copy)
                );
            }
            if len == file_bytes {
                piece_costs(
                    rig,
                    ordinal,
                    &mapping,
                    "registered mapping",
                    mapped.then_some(dptr),
                );
            }
            let registered = copy_from(rig, mapping.ptr, chunk, 3);
            println!(
                "RESULT device {ordinal} registered HtoD from the mapping, {} MiB x3 (GB/s): {}",
                chunk / MIB,
                fmt_list(&registered)
            );

            // SAFETY: registered above.
            let un = unsafe { sys::cuMemHostUnregister(mapping.ptr) };
            ok("cuMemHostUnregister", un);
            memory_snapshot(&format!("unregistered, {} MiB", len / MIB));
        }
        drop(mapping);
        drop(file);
        let _ = fs::remove_file(&path);
        memory_snapshot("file unmapped and removed");
    }

    struct Flags {
        host: *mut c_void,
        device: sys::CUdeviceptr,
    }

    impl Flags {
        fn allocate() -> Option<Flags> {
            let mut host: *mut c_void = ptr::null_mut();
            // SAFETY: a valid out pointer; the context is current on this thread.
            let res = unsafe {
                sys::cuMemHostAlloc(
                    &mut host,
                    4096,
                    sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE,
                )
            };
            if !ok(
                "cuMemHostAlloc 4096, DEVICEMAP|PORTABLE (the flag words)",
                res,
            ) {
                return None;
            }
            // SAFETY: the allocation is 4096 bytes.
            unsafe { ptr::write_bytes(host.cast::<u8>(), 0, 4096) };
            let mut device: sys::CUdeviceptr = 0;
            // SAFETY: a valid out pointer and a mapped allocation.
            let res = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut device, host, 0) };
            if !ok("cuMemHostGetDevicePointer (the flag words)", res) {
                return None;
            }
            Some(Flags { host, device })
        }

        fn word(&self, at: usize) -> *mut u32 {
            // SAFETY: every index used is inside the 4096-byte allocation.
            unsafe { self.host.cast::<u32>().add(at) }
        }

        fn read(&self, at: usize) -> u32 {
            // SAFETY: as above; volatile because the Device writes it.
            unsafe { ptr::read_volatile(self.word(at)) }
        }

        fn write(&self, at: usize, value: u32) {
            // SAFETY: as above; volatile because the Device reads it.
            unsafe { ptr::write_volatile(self.word(at), value) };
            fence(Ordering::SeqCst);
        }

        fn addr(&self, at: usize) -> u64 {
            self.device + (at * 4) as u64
        }

        fn wait_for(&self, at: usize, value: u32, limit: Duration) -> Option<Duration> {
            let start = Instant::now();
            while self.read(at) < value {
                if start.elapsed() > limit {
                    return None;
                }
                std::hint::spin_loop();
            }
            Some(start.elapsed())
        }
    }

    impl Drop for Flags {
        fn drop(&mut self) {
            // SAFETY: allocated by `cuMemHostAlloc`.
            unsafe {
                let _ = sys::cuMemFreeHost(self.host);
            }
        }
    }

    /// S2: a Device program that waits on the host.
    fn host_flags(rig: &Rig, dev: sys::CUdevice, ordinal: usize) {
        println!("== S2 on device {ordinal}: waiting on the host");
        let Some(flags) = Flags::allocate() else {
            return;
        };
        let stream = rig.stream.cu_stream();

        // 1. A kernel that spins on a mapped host flag and answers in another.
        {
            let rounds: u32 = 2000;
            let budget: i64 = 4_000_000_000;
            let (req, ack, err) = (flags.addr(REQ), flags.addr(ACK), flags.addr(ERR));
            let mut b = rig.stream.launch_builder(&rig.spin);
            b.arg(&req).arg(&ack).arg(&err).arg(&rounds).arg(&budget);
            // SAFETY: the three addresses are in the mapped flag page, which outlives the launch.
            if let Err(e) = unsafe { b.launch(one_thread()) } {
                println!("  FAIL  launch the spinning kernel: {e}");
            } else {
                let mut micros = Vec::with_capacity(rounds as usize);
                let mut stuck = false;
                for i in 1..=rounds {
                    let start = Instant::now();
                    flags.write(REQ, i);
                    if flags.wait_for(ACK, i, Duration::from_secs(2)).is_none() {
                        println!(
                            "  FAIL  the spinning kernel did not answer round {i} within 2 s (err word {:#x})",
                            flags.read(ERR)
                        );
                        stuck = true;
                        break;
                    }
                    micros.push(start.elapsed().as_secs_f64() * 1e6);
                }
                if stuck {
                    flags.write(REQ, u32::MAX);
                }
                match rig.stream.synchronize() {
                    Ok(()) => summarize(
                        &format!("device {ordinal} host flag -> spinning kernel -> host flag"),
                        &mut micros,
                    ),
                    Err(e) => println!("  FAIL  synchronize after the spinning kernel: {e}"),
                }
            }
        }

        // 2. The same through stream memory operations: a wait on the flag, then a kernel writing the answer.
        let mem_ops = attribute(
            dev,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1,
        )
        .max(attribute(
            dev,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS,
        ));
        if mem_ops != 1 {
            println!("  skip  stream memory operations: the device reports {mem_ops}");
        } else {
            let rounds: u32 = 500;
            let ack2 = flags.addr(ACK2);
            let mut queued = true;
            for i in 1..=rounds {
                // SAFETY: the flag address is in the mapped page.
                let res = unsafe {
                    sys::cuStreamWaitValue32_v2(
                        stream,
                        flags.addr(REQ2),
                        i,
                        sys::CUstreamWaitValue_flags::CU_STREAM_WAIT_VALUE_GEQ as u32,
                    )
                };
                if res != sys::CUresult::CUDA_SUCCESS {
                    ok(&format!("cuStreamWaitValue32 (round {i})"), res);
                    queued = false;
                    break;
                }
                let mut b = rig.stream.launch_builder(&rig.write);
                b.arg(&ack2).arg(&i);
                // SAFETY: the address is in the mapped page.
                if let Err(e) = unsafe { b.launch(one_thread()) } {
                    println!("  FAIL  launch the answering kernel (round {i}): {e}");
                    queued = false;
                    break;
                }
            }
            if queued {
                let mut micros = Vec::with_capacity(rounds as usize);
                let mut stuck = false;
                for i in 1..=rounds {
                    let start = Instant::now();
                    flags.write(REQ2, i);
                    if flags.wait_for(ACK2, i, Duration::from_secs(2)).is_none() {
                        println!("  FAIL  the stream did not answer round {i} within 2 s");
                        stuck = true;
                        break;
                    }
                    micros.push(start.elapsed().as_secs_f64() * 1e6);
                }
                if stuck {
                    // The waits are signed cyclic `>=` comparisons: the last round value
                    // releases every queued target, while `u32::MAX` would release none.
                    flags.write(REQ2, rounds);
                }
                match rig.stream.synchronize() {
                    Ok(()) => summarize(
                        &format!(
                            "device {ordinal} host flag -> cuStreamWaitValue32 -> kernel -> host flag"
                        ),
                        &mut micros,
                    ),
                    Err(e) => println!("  FAIL  synchronize after the memory operations: {e}"),
                }
            } else {
                flags.write(REQ2, rounds);
                let _ = rig.stream.synchronize();
            }
        }

        // 3. A captured segment holding a wait on the host flag.
        if mem_ops != 1 {
            return;
        }
        println!(
            "  -- capture [kernel, cuStreamWaitValue32 on a host flag, kernel], then launch it as a graph"
        );
        flags.write(MARK_A, 0);
        flags.write(MARK_B, 0);
        flags.write(GATE, 0);
        let (mark_a, mark_b) = (flags.addr(MARK_A), flags.addr(MARK_B));
        let one: u32 = 1;
        // SAFETY: the stream is this thread's own and idle.
        let begun = unsafe {
            sys::cuStreamBeginCapture_v2(
                stream,
                sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
        };
        if !ok("cuStreamBeginCapture", begun) {
            return;
        }
        let mut captured = true;
        let mut b = rig.stream.launch_builder(&rig.write);
        b.arg(&mark_a).arg(&one);
        // SAFETY: the address is in the mapped page.
        if let Err(e) = unsafe { b.launch(one_thread()) } {
            println!("  FAIL  capture the first kernel: {e}");
            captured = false;
        }
        if captured {
            // SAFETY: the flag address is in the mapped page.
            let res = unsafe {
                sys::cuStreamWaitValue32_v2(
                    stream,
                    flags.addr(GATE),
                    1,
                    sys::CUstreamWaitValue_flags::CU_STREAM_WAIT_VALUE_GEQ as u32,
                )
            };
            captured = ok("capture cuStreamWaitValue32 on the host flag", res);
        }
        if captured {
            let mut b = rig.stream.launch_builder(&rig.write);
            b.arg(&mark_b).arg(&one);
            // SAFETY: the address is in the mapped page.
            if let Err(e) = unsafe { b.launch(one_thread()) } {
                println!("  FAIL  capture the second kernel: {e}");
                captured = false;
            }
        }
        let mut graph: sys::CUgraph = ptr::null_mut();
        // SAFETY: ends the capture begun above; a valid out pointer.
        let ended = unsafe { sys::cuStreamEndCapture(stream, &mut graph) };
        if !ok("cuStreamEndCapture", ended) || !captured || graph.is_null() {
            println!("RESULT device {ordinal} capture of a wait on a host flag: not captured");
            return;
        }
        let mut exec: sys::CUgraphExec = ptr::null_mut();
        // SAFETY: a valid out pointer and the graph just captured.
        if !ok("cuGraphInstantiateWithFlags", unsafe {
            sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0)
        }) {
            println!(
                "RESULT device {ordinal} capture of a wait on a host flag: captured, not instantiable"
            );
            // SAFETY: the graph is ours.
            unsafe {
                let _ = sys::cuGraphDestroy(graph);
            }
            return;
        }
        // SAFETY: the executable graph and the stream are ours.
        let launched = unsafe { sys::cuGraphLaunch(exec, stream) };
        if ok("cuGraphLaunch", launched) {
            std::thread::sleep(Duration::from_millis(100));
            let (a, b_before) = (flags.read(MARK_A), flags.read(MARK_B));
            // SAFETY: the stream is ours.
            let pending = unsafe { sys::cuStreamQuery(stream) };
            println!(
                "  after 100 ms with the flag unset: first kernel wrote {a}, second kernel wrote {b_before}, stream query {}",
                name_of(pending)
            );
            let waited = a == 1 && b_before == 0 && pending == sys::CUresult::CUDA_ERROR_NOT_READY;

            let released = Instant::now();
            flags.write(GATE, 1);
            let mut done = false;
            while released.elapsed() < Duration::from_secs(5) {
                // SAFETY: the stream is ours.
                if unsafe { sys::cuStreamQuery(stream) } == sys::CUresult::CUDA_SUCCESS {
                    done = true;
                    break;
                }
                std::hint::spin_loop();
            }
            let b_after = flags.read(MARK_B);
            println!(
                "RESULT device {ordinal} captured wait on a host flag: waited for the host = {waited}, completed after the flag = {done} in {:.0} us, second kernel wrote {b_after}",
                released.elapsed().as_secs_f64() * 1e6
            );
            if !done {
                println!(
                    "  the graph did not finish; the process leaves without waiting for the stream"
                );
                std::process::exit(0);
            }
        }
        // SAFETY: both are ours and the stream is idle.
        unsafe {
            let _ = sys::cuGraphExecDestroy(exec);
            let _ = sys::cuGraphDestroy(graph);
        }
    }

    pub fn run() {
        let result = std::panic::catch_unwind(|| {
            // SAFETY: `cuInit` takes no pointers.
            let init = unsafe { sys::cuInit(0) };
            if init != sys::CUresult::CUDA_SUCCESS {
                println!(
                    "host_mapping_probe: no CUDA driver or device ({}), nothing to probe",
                    name_of(init)
                );
                return;
            }
            main_probe();
        });
        if result.is_err() {
            println!(
                "host_mapping_probe: the CUDA driver library could not be loaded, nothing to probe"
            );
        }
    }

    fn main_probe() {
        let mut version: c_int = 0;
        // SAFETY: a valid out pointer.
        let _ = unsafe { sys::cuDriverGetVersion(&mut version) };
        let mut count: c_int = 0;
        // SAFETY: a valid out pointer.
        let _ = unsafe { sys::cuDeviceGetCount(&mut count) };
        println!("== driver version {version}, {count} device(s)");
        memory_snapshot("at start");

        let ptx = match compile_ptx(KERNELS) {
            Ok(p) => p,
            Err(e) => {
                println!("  FAIL  NVRTC: {e}");
                return;
            }
        };
        let dir =
            std::env::var_os("MAGNETAR_PROBE_DIR").map_or_else(std::env::temp_dir, PathBuf::from);
        let file_bytes = std::env::var("MAGNETAR_PROBE_FILE_MIB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(3072)
            * MIB;
        let only = std::env::var("MAGNETAR_PROBE_ONLY").unwrap_or_default();

        for ordinal in 0..count.max(0) as usize {
            let mut dev: sys::CUdevice = 0;
            // SAFETY: a valid out pointer and ordinal.
            if !ok(&format!("cuDeviceGet {ordinal}"), unsafe {
                sys::cuDeviceGet(&mut dev, ordinal as c_int)
            }) {
                continue;
            }
            let mut name = [0 as c_char; 128];
            // SAFETY: the buffer is 128 bytes.
            let _ = unsafe { sys::cuDeviceGetName(name.as_mut_ptr(), 128, dev) };
            // SAFETY: NUL-terminated by the driver.
            let name = unsafe { CStr::from_ptr(name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            println!("== device {ordinal}: {name}");
            print_attributes(dev);
            let Some(rig) = rig(ordinal, dev, &ptx) else {
                continue;
            };
            if let Err(e) = rig.ctx.bind_to_thread() {
                println!("  FAIL  bind the context: {e}");
                continue;
            }
            if only.is_empty() || only == "s3" {
                file_mapping(&rig, ordinal, &dir, file_bytes);
            }
            if only.is_empty() || only == "s2" {
                host_flags(&rig, dev, ordinal);
            }
        }
        memory_snapshot("at the end");
    }
}
