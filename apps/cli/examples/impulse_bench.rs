//! Experiment 042: std-only release benchmark, with allocation counting in a separate pass.
//! `cargo run -p syntheris-cli --release --example impulse_bench > impulse-042.csv`
use impulse::{Impulse, evaluate, parse_expression};
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;
use strong_force::{
    Capability, CapabilityRegistry, GluonExecutor, Request, RequestId, dispatch, dispatch_observed,
};
use syntheris_cli::session::Session;

static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static REALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
struct CountingAllocator;
// SAFETY: Every allocation operation is delegated to System with its original
// arguments and result; atomics only observe requests and do not allocate.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) {
            REALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}
#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

const SAMPLES: usize = 101;
const BATCH: usize = 4096;
const ALLOCATION_ITERATIONS: usize = 32768;

fn benchmark<T>(name: &str, mut f: impl FnMut(usize) -> T) {
    for i in 0..BATCH {
        black_box(f(black_box(i)));
    }
    let mut times = Vec::with_capacity(SAMPLES);
    // Allocation tracking is OFF here. Each sample is an entire batch.
    for sample in 0..SAMPLES {
        let start = Instant::now();
        for i in 0..BATCH {
            black_box(f(black_box(i + sample * BATCH)));
        }
        times.push(start.elapsed().as_nanos() as f64 / BATCH as f64);
    }
    times.sort_by(f64::total_cmp);
    let median = times[SAMPLES / 2];
    let p95 = times[(SAMPLES * 95).div_ceil(100) - 1];
    ALLOCS.store(0, Ordering::Relaxed);
    REALLOCS.store(0, Ordering::Relaxed);
    BYTES.store(0, Ordering::Relaxed);
    TRACK.store(true, Ordering::Relaxed);
    for i in 0..ALLOCATION_ITERATIONS {
        black_box(f(black_box(i)));
    }
    TRACK.store(false, Ordering::Relaxed);
    println!(
        "{name},{median:.3},{p95:.3},{},{},{},{SAMPLES},{BATCH},{ALLOCATION_ITERATIONS}",
        ALLOCS.load(Ordering::Relaxed),
        REALLOCS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed)
    );
}

fn main() {
    let texts = ["256*128", "12--30", "84/2", "-6*-7"];
    let parsed = texts.map(|s| parse_expression(s).unwrap());
    let failures = ["12+", "42/0", "5/2", "9223372036854775807+1"];
    let impulse = Impulse;
    let mut registry = CapabilityRegistry::new();
    registry.register(&impulse).unwrap();
    let executors: [&dyn GluonExecutor<&str, i64>; 1] = [&impulse];
    let request = |i: usize, payload| Request {
        id: RequestId(i as u64 + 1),
        capability: Capability::Arithmetic,
        payload,
    };
    for (i, expected) in [32768_i64, 42, 42, 42].into_iter().enumerate() {
        assert_eq!(evaluate(parsed[i]), Ok(expected));
        let r = request(i, texts[i]);
        let a = impulse.execute(&r);
        assert_eq!(a, strong_force::ExecutionOutcome::Resolved(expected));
        assert_eq!(dispatch(&registry, &executors, &r).unwrap().outcome, a);
        assert_eq!(
            dispatch_observed(&registry, &executors, &r, |_| {})
                .unwrap()
                .outcome,
            a
        );
    }
    // The loop baseline is descriptive only: do not subtract it automatically.
    println!(
        "case,median_ns_per_op,p95_batch_mean_ns_per_op,alloc_calls,realloc_calls,requested_bytes,samples,batch,allocation_iterations"
    );
    benchmark("loop_baseline", |i| i & 3);
    benchmark("parse", |i| parse_expression(black_box(texts[i & 3])));
    benchmark("evaluate", |i| evaluate(black_box(parsed[i & 3])));
    benchmark("impulse", |i| {
        impulse.execute(black_box(&request(i, texts[i & 3])))
    });
    benchmark("dispatch", |i| {
        dispatch(
            black_box(&registry),
            black_box(&executors),
            black_box(&request(i, texts[i & 3])),
        )
    });
    benchmark("dispatch_observed", |i| {
        dispatch_observed(
            black_box(&registry),
            black_box(&executors),
            black_box(&request(i, texts[i & 3])),
            |event| {
                black_box(event);
            },
        )
    });
    benchmark("impulse_failure", |i| {
        impulse.execute(black_box(&request(i, failures[i & 3])))
    });
    benchmark("dispatch_failure_cases", |i| {
        dispatch(
            black_box(&registry),
            black_box(&executors),
            black_box(&request(i, failures[i & 3])),
        )
    });
    let mut session = Session::new().unwrap();
    benchmark("session", |i| session.handle_line(black_box(texts[i & 3])));
    session.handle_line("/trace on");
    benchmark("session_traced", |i| {
        session.handle_line(black_box(texts[i & 3]))
    });
}
