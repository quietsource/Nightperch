//! Reductions in a defined order.
//!
//! Sums accumulate in [`LANES`] independent lanes, element `i` into lane
//! `i % LANES` in index order, and combine the lanes by a fixed tree. The
//! order depends only on the element count, never on the tier, so every tier
//! produces the same bits; the loops vectorize to the tier's registers.

/// Lanes of every defined-order sum.
pub const LANES: usize = 8;

/// The lanes of one sum combined in the fixed tree
/// `((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7))`.
#[inline(always)]
pub fn combine(lanes: [f32; LANES]) -> f32 {
    ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6]))
        + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7]))
}

/// `sum(values)`.
#[inline(always)]
pub fn sum(values: &[f32]) -> f32 {
    let mut lanes = [0.0f32; LANES];
    let chunks = values.chunks_exact(LANES);
    let tail = chunks.remainder();
    for chunk in chunks {
        for lane in 0..LANES {
            lanes[lane] += chunk[lane];
        }
    }
    for (lane, value) in tail.iter().enumerate() {
        lanes[lane] += value;
    }
    combine(lanes)
}

/// `sum(values[i]^2)`, each square fused into its lane.
#[inline(always)]
pub fn sum_squares(values: &[f32]) -> f32 {
    let mut lanes = [0.0f32; LANES];
    let chunks = values.chunks_exact(LANES);
    let tail = chunks.remainder();
    for chunk in chunks {
        for lane in 0..LANES {
            lanes[lane] = chunk[lane].mul_add(chunk[lane], lanes[lane]);
        }
    }
    for (lane, value) in tail.iter().enumerate() {
        lanes[lane] = value.mul_add(*value, lanes[lane]);
    }
    combine(lanes)
}

/// `sum(a[i] * b[i])` over the common length, each product fused into its
/// lane.
#[inline(always)]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let length = a.len().min(b.len());
    let (a, b) = (&a[..length], &b[..length]);
    let mut lanes = [0.0f32; LANES];
    let full = length / LANES * LANES;
    for (a, b) in a[..full]
        .chunks_exact(LANES)
        .zip(b[..full].chunks_exact(LANES))
    {
        for lane in 0..LANES {
            lanes[lane] = a[lane].mul_add(b[lane], lanes[lane]);
        }
    }
    for (lane, (a, b)) in a[full..].iter().zip(&b[full..]).enumerate() {
        lanes[lane] = a.mul_add(*b, lanes[lane]);
    }
    combine(lanes)
}

#[inline(always)]
fn max_lanes(lanes: &[f32; LANES]) -> f32 {
    let m0 = lanes[0].max(lanes[4]);
    let m1 = lanes[1].max(lanes[5]);
    let m2 = lanes[2].max(lanes[6]);
    let m3 = lanes[3].max(lanes[7]);
    m0.max(m2).max(m1.max(m3))
}

/// The largest value; NaN propagates.
#[inline(always)]
pub fn max(values: &[f32]) -> f32 {
    let mut lanes = [f32::NEG_INFINITY; LANES];
    let mut nan = [false; LANES];
    let chunks = values.chunks_exact(LANES);
    let tail = chunks.remainder();
    for chunk in chunks {
        for lane in 0..LANES {
            let value = chunk[lane];
            lanes[lane] = lanes[lane].max(value);
            nan[lane] |= value.is_nan();
        }
    }
    for (lane, &value) in tail.iter().enumerate() {
        lanes[lane] = lanes[lane].max(value);
        nan[lane] |= value.is_nan();
    }
    if nan.iter().any(|&has_nan| has_nan) {
        f32::NAN
    } else {
        max_lanes(&lanes)
    }
}

/// The index of the largest value, the lowest index among ties; NaN is
/// never selected unless every value is NaN.
#[inline(always)]
pub fn argmax(values: &[f32]) -> usize {
    let Some(&first) = values.first() else {
        return 0;
    };
    let mut best = 0;
    let mut best_val = first;
    let chunks = values.chunks_exact(LANES);
    let tail = chunks.remainder();
    let tail_offset = values.len() - tail.len();
    for (chunk_idx, chunk) in chunks.enumerate() {
        let chunk: &[f32; LANES] = chunk.try_into().unwrap();
        let chunk_max = max_lanes(chunk);
        if chunk_max > best_val || (best_val.is_nan() && !chunk_max.is_nan()) {
            let base = chunk_idx * LANES;
            for (lane, &value) in chunk.iter().enumerate() {
                if value > best_val || (best_val.is_nan() && !value.is_nan()) {
                    best = base + lane;
                    best_val = value;
                }
            }
        }
    }
    for (offset, &value) in tail.iter().enumerate() {
        if value > best_val || (best_val.is_nan() && !value.is_nan()) {
            best = tail_offset + offset;
            best_val = value;
        }
    }
    best
}
