//! Inverse transforms (H.265 8.6.4).

/// First column of the even/odd basis: entry `i` is the coefficient for the
/// angle `i * pi / 64`. All DCT matrix entries follow from it by symmetry.
#[rustfmt::skip]
const COS: [i16; 33] = [
    64, 90, 90, 90, 89, 88, 87, 85, 83, 82, 80, 78, 75, 73, 70, 67, 64,
    61, 57, 54, 50, 46, 43, 38, 36, 31, 25, 22, 18, 13, 9, 4, 0,
];

/// The 32x32 matrix. Row `k` of a smaller size N is row `k * 32 / N` of it.
static DCT: [[i16; 32]; 32] = {
    let mut m = [[0; 32]; 32];
    let mut k = 0;
    while k < 32 {
        let mut n = 0;
        while n < 32 {
            let angle = (2 * n + 1) * k % 128;
            let angle = if angle > 64 { 128 - angle } else { angle };
            m[k][n] = if angle > 32 { -COS[64 - angle] } else { COS[angle] };
            n += 1;
        }
        k += 1;
    }
    m
};

/// A factor for each of eight samples. The compiler uses the fast products of
/// 16-bit numbers only if it loads both factors next to each other.
type Factor = [i16; 8];

/// `DCT` by sample, then row.
static FACTORS: [[Factor; 32]; 32] = {
    let mut m = [[[0; 8]; 32]; 32];
    let mut i = 0;
    while i < 32 * 32 * 8 {
        let (n, k) = (i / 256, i / 8 % 32);
        m[n][k][i % 8] = DCT[k][n];
        i += 1;
    }
    m
};

/// Sums up four rows with a factor each, eight samples at a time.
#[inline(always)]
fn add_products(sum: &mut [i32], rows: [&[i16]; 4], f: [&Factor; 4]) {
    let [a, b, c, d] = rows.map(|row| row.chunks_exact(8));
    for ((((sum, a), b), c), d) in sum.chunks_exact_mut(8).zip(a).zip(b).zip(c).zip(d) {
        for i in 0..8 {
            let ab = a[i] as i32 * f[0][i] as i32 + b[i] as i32 * f[1][i] as i32;
            let cd = c[i] as i32 * f[2][i] as i32 + d[i] as i32 * f[3][i] as i32;
            sum[i] += ab + cd;
        }
    }
}

/// Inverse DCT of `N` values, 8 or more, for the first `width` columns at
/// once, a multiple of 8, by splitting off the odd rows. `used` is the number of leading rows that may
/// be nonzero. `out` must be zero.
#[inline(always)]
fn idct<const N: usize>(src: &[[i16; N]; N], out: &mut [[i32; N]; N], width: usize, used: usize) {
    let s = N / 4;
    for (n, out) in out[..4].iter_mut().enumerate() {
        let rows = [&src[0], &src[s], &src[2 * s], &src[3 * s]].map(|row| &row[..]);
        add_products(&mut out[..width], rows, [0, 8, 16, 24].map(|k| &FACTORS[n][k]));
    }
    let mut half = 4;
    while half < N {
        // Rows of `src` and of the matrix that belong to index 1 at this size.
        let input_step = N / (2 * half);
        let row_step = 16 / half;
        // The mirrored half is written from the far end inwards, so the even
        // part of each pair is still there when it is needed.
        let (even, mirrored) = out.split_at_mut(half);
        for (n, (even, mirrored)) in
            even.iter_mut().zip(mirrored[..half].iter_mut().rev()).enumerate()
        {
            let mut odd = [0; N];
            let odd = &mut odd[..width];
            for k in (1..2 * half).step_by(8).take_while(|k| k * input_step < used) {
                let k = [k, k + 2, k + 4, k + 6];
                let factors = k.map(|k| &FACTORS[n][k * row_step]);
                add_products(odd, k.map(|k| &src[k * input_step][..]), factors);
            }
            for ((e, m), &o) in even.iter_mut().zip(mirrored).zip(&*odd) {
                (*e, *m) = (*e + o, *e - o);
            }
        }
        half *= 2;
    }
}

/// A 4x4 matrix by sample, then row, with each factor repeated.
type Matrix4 = [[[i16; 4]; 4]; 4];

const fn matrix4(m: [[i16; 4]; 4]) -> Matrix4 {
    let mut out = [[[0; 4]; 4]; 4];
    let mut i = 0;
    while i < 64 {
        out[i / 16][i / 4 % 4][i % 4] = m[i / 16][i / 4 % 4];
        i += 1;
    }
    out
}

static DCT_4: Matrix4 =
    matrix4([[64, 83, 64, 36], [64, 36, -64, -83], [64, -36, -64, 83], [64, -83, 64, -36]]);
static DST_4: Matrix4 =
    matrix4([[29, 74, 84, 55], [55, 74, -29, -84], [74, 0, -74, 74], [84, -74, 55, -29]]);

#[inline(always)]
fn transform4(src: &[[i16; 4]; 4], out: &mut [[i32; 4]; 4], matrix: &Matrix4) {
    let times = |k: usize, i: usize, f: &[[i16; 4]; 4]| src[k][i] as i32 * f[k][i] as i32;
    for (out, f) in out.iter_mut().zip(matrix) {
        for (i, d) in out.iter_mut().enumerate() {
            *d = times(0, i, f) + times(1, i, f) + (times(2, i, f) + times(3, i, f));
        }
    }
}

/// Transforms columns, then rows. `columns` and `rows` bound the area that
/// holds nonzero coefficients. Results that do not fit into 16 bits saturate;
/// they are far outside the range of samples.
#[inline(always)]
fn inverse_2d<const N: usize>(
    coeffs: &mut [i16],
    bit_depth: u32,
    columns: usize,
    rows: usize,
    transform: impl Fn(&[[i16; N]; N], &mut [[i32; N]; N], usize, usize),
) {
    let mut input = [[0i16; N]; N];
    for (d, s) in input.iter_mut().zip(coeffs.chunks_exact(N)).take(rows) {
        d.copy_from_slice(s);
    }
    // Whole vectors are faster than an exact width.
    let width = columns.next_multiple_of(8).min(N);
    let mut output = [[0; N]; N];
    transform(&input, &mut output, width, rows);
    let mut middle = [[0i16; N]; N];
    transpose(&output, &mut middle, 7, width);
    let mut output = [[0; N]; N];
    transform(&middle, &mut output, N, columns);
    let mut result = [[0i16; N]; N];
    transpose(&output, &mut result, 20 - bit_depth, N);
    for (d, s) in coeffs.chunks_exact_mut(N).zip(&result) {
        d.copy_from_slice(s);
    }
}

/// Swaps rows and columns of the first `width` columns, divides by a power of
/// two and saturates.
#[inline(always)]
fn transpose<const N: usize>(
    from: &[[i32; N]; N],
    to: &mut [[i16; N]; N],
    shift: u32,
    width: usize,
) {
    let round = 1 << (shift - 1);
    let mut row = [0i16; N];
    for (y, from) in from.iter().enumerate() {
        for (d, &v) in row.iter_mut().zip(from) {
            *d = ((v + round) >> shift).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        }
        for (to, &v) in to[..width].iter_mut().zip(&row) {
            to[y] = v;
        }
    }
}

/// Replaces the scaled coefficients of a block by its residual.
pub(crate) fn inverse_dct(
    coeffs: &mut [i16],
    log2_size: u32,
    bit_depth: u32,
    columns: usize,
    rows: usize,
) {
    if columns == 1 && rows == 1 {
        let shift = 20 - bit_depth;
        let first = (coeffs[0] as i32 * 64 + 64) >> 7;
        let v = (first * 64 + (1 << (shift - 1))) >> shift;
        coeffs[..1 << (2 * log2_size)].fill(v as i16);
        return;
    }
    match log2_size {
        2 => inverse_2d::<4>(coeffs, bit_depth, 4, 4, |s, out, _, _| transform4(s, out, &DCT_4)),
        3 => inverse_2d::<8>(coeffs, bit_depth, columns, rows, idct),
        4 => inverse_2d::<16>(coeffs, bit_depth, columns, rows, idct),
        _ => inverse_2d::<32>(coeffs, bit_depth, columns, rows, idct),
    }
}

/// The 4x4 sine transform used for intra luma blocks.
pub(crate) fn inverse_dst(coeffs: &mut [i16], bit_depth: u32) {
    inverse_2d::<4>(coeffs, bit_depth, 4, 4, |s, out, _, _| transform4(s, out, &DST_4));
}

/// Scaling for 4x4 blocks whose transform is skipped (8.6.4.2).
pub(crate) fn transform_skip(coeffs: &mut [i16], bit_depth: u32) {
    let shift = 20 - bit_depth;
    for c in &mut coeffs[..16] {
        *c = ((((*c as i32) << 7) + (1 << (shift - 1))) >> shift) as i16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check<const N: usize>() {
        let src: [[i16; N]; N] = std::array::from_fn(|i| {
            std::array::from_fn(|l| ((i * N + l) as i32 * 7919 % 2001 - 1000) as i16)
        });
        let mut fast = [[0; N]; N];
        if N == 4 {
            let src = std::array::from_fn(|i| std::array::from_fn(|l| src[i][l]));
            let mut out = [[0; 4]; 4];
            transform4(&src, &mut out, &DCT_4);
            fast.iter_mut().zip(out).for_each(|(d, s)| d.copy_from_slice(&s));
        } else {
            idct(&src, &mut fast, N, N);
        }
        for n in 0..N {
            for l in 0..N {
                let products = (0..N).map(|k| src[k][l] as i32 * DCT[k * 32 / N][n] as i32);
                assert_eq!(fast[n][l], products.sum::<i32>(), "size {N}, sample {n}");
            }
        }
    }

    #[test]
    fn butterflies_match_the_matrix() {
        check::<4>();
        check::<8>();
        check::<16>();
        check::<32>();
    }

    #[test]
    fn dc_shortcut_matches() {
        for log2 in 2..=5 {
            for dc in [-32768, -77, -1, 0, 1, 63, 1234, 32767] {
                let mut a = vec![0; 1 << (2 * log2)];
                a[0] = dc;
                let mut b = a.clone();
                inverse_dct(&mut a, log2, 8, 1, 1);
                inverse_dct(&mut b, log2, 8, 2, 2);
                assert_eq!(a, b);
            }
        }
    }
}
