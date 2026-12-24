//! Distributes work over threads. All of it also runs where threads cannot
//! be started, only slower.

use std::ops::Range;
use std::sync::Mutex;

/// Runs `work` on up to `threads` threads at once, one of them the caller's.
pub(crate) fn run(threads: usize, work: impl Fn() + Sync) {
    std::thread::scope(|scope| {
        for _ in 1..threads {
            if std::thread::Builder::new().spawn_scoped(scope, &work).is_err() {
                break;
            }
        }
        work();
    });
}

/// Fills an image of `row_len` samples per row. `fill` gets a range of rows
/// and the samples that belong to them.
pub(crate) fn rows<T: Send>(
    threads: usize,
    out: &mut [T],
    row_len: usize,
    fill: impl Fn(Range<usize>, &mut [T]) + Sync,
) {
    /// Less than this is not worth a thread.
    const MIN_SAMPLES: usize = 1 << 17;
    let Some(count) = out.len().checked_div(row_len) else { return };
    let bands = threads.min(out.len() / MIN_SAMPLES).max(1);
    if bands == 1 {
        return fill(0..count, out);
    }
    // More bands than threads, in case other programs slow some of them down.
    let height = count.div_ceil(bands * 4);
    let queue = Mutex::new(out.chunks_mut(height * row_len).enumerate());
    run(bands, || loop {
        let next = queue.lock().ok().and_then(|mut queue| queue.next());
        let Some((i, band)) = next else { break };
        let first = i * height;
        fill(first..first + band.len() / row_len, band);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_is_filled_once() {
        for threads in [1, 2, 7] {
            for (width, height) in [(0, 5), (3, 1), (1000, 777)] {
                let mut out = vec![0usize; width * height];
                rows(threads, &mut out, width, |rows, band| {
                    assert_eq!(band.len(), rows.len() * width);
                    for (y, row) in rows.zip(band.chunks_exact_mut(width)) {
                        row.iter_mut().for_each(|v| *v += y + 1);
                    }
                });
                assert!(out.iter().enumerate().all(|(i, &v)| v == i / width + 1));
            }
        }
    }
}
