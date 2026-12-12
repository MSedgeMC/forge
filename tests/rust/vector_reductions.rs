// Reductions the loop vectorizer keeps in vector accumulators, at every
// length from 0 to 130 and three alignments, so that the loop of four
// vectors, the loop of one vector after it and the scalar rest all run:
// sums of narrow elements in wider accumulators (every pair of an element
// type and a wider sum, signed and unsigned, as an iterator fold, a counted
// loop and a subtraction), same-width sums, minima and maxima, and loops
// that read two elements a trip under an `i + 1 < N` test.

use std::hint::black_box;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Pseudo-random values with the extremes of every lane width among them.
fn values(n: usize) -> Vec<u64> {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    (0..n)
        .map(|i| {
            let x = rng.next();
            match i % 13 {
                3 => u64::MAX,
                5 => 0x8000_0000_8000_8080,
                8 => 0,
                11 => 0x7fff_ffff_7fff_7f7f,
                _ => x,
            }
        })
        .collect()
}

fn mix(h: &mut u64, x: u64) {
    *h = (*h ^ x).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(23);
}

macro_rules! widening {
    ($name:ident, $from:ty, $to:ty) => {
        mod $name {
            #[inline(never)]
            pub fn sum(v: &[$from]) -> $to {
                v.iter().map(|&x| x as $to).sum()
            }
            #[inline(never)]
            pub fn fold(v: &[$from], init: $to) -> $to {
                v.iter().fold(init, |acc, &x| acc.wrapping_add(x as $to))
            }
            #[inline(never)]
            pub fn counted(v: &[$from], init: $to) -> $to {
                let mut acc = init;
                for i in 0..v.len() {
                    acc = acc.wrapping_add(v[i] as $to);
                }
                acc
            }
            #[inline(never)]
            pub fn minus(v: &[$from], init: $to) -> $to {
                let mut acc = init;
                for &x in v {
                    acc = acc.wrapping_sub(x as $to);
                }
                acc
            }
        }
        {
            let all: Vec<$from> = values(140).iter().map(|&x| x as $from).collect();
            // No overflow in `sum`: the checked build panics on it.
            let small: Vec<$from> = all.iter().map(|&x| x & 0x3f).collect();
            let mut h = 0u64;
            for skip in [0usize, 1, 3] {
                for n in 0..=130usize {
                    let (v, s) = (black_box(&all[skip..skip + n]), black_box(&small[skip..skip + n]));
                    for init in [0 as $to, <$to>::MAX - 77, <$to>::MIN] {
                        mix(&mut h, $name::fold(v, black_box(init)) as u64);
                        mix(&mut h, $name::counted(v, black_box(init)) as u64);
                        mix(&mut h, $name::minus(v, black_box(init)) as u64);
                    }
                    mix(&mut h, $name::sum(s) as u64);
                }
            }
            println!("{} {:016x} {}", stringify!($name), h, $name::fold(&all[..130], 1) as i128);
        }
    };
}

macro_rules! same_width {
    ($name:ident, $ty:ty) => {
        mod $name {
            #[inline(never)]
            pub fn sum(v: &[$ty]) -> $ty {
                v.iter().fold(0, |acc, &x| acc.wrapping_add(x))
            }
            #[inline(never)]
            pub fn counted(v: &[$ty]) -> $ty {
                let mut acc: $ty = 7;
                for i in 0..v.len() {
                    acc = acc.wrapping_add(v[i]);
                }
                acc
            }
            #[inline(never)]
            pub fn max(v: &[$ty]) -> Option<$ty> {
                v.iter().copied().max()
            }
            #[inline(never)]
            pub fn min(v: &[$ty]) -> Option<$ty> {
                v.iter().copied().min()
            }
            /// Three reductions of one load.
            #[inline(never)]
            pub fn three(v: &[$ty]) -> ($ty, $ty, $ty) {
                let (mut s, mut lo, mut hi) = (0 as $ty, <$ty>::MAX, <$ty>::MIN);
                for &x in v {
                    s = s.wrapping_add(x);
                    lo = lo.min(x);
                    hi = hi.max(x);
                }
                (s, lo, hi)
            }
            /// Too many accumulators for four vectors of each.
            #[inline(never)]
            pub fn five(v: &[$ty]) -> [$ty; 5] {
                let mut r = [0 as $ty, 1, <$ty>::MAX, <$ty>::MIN, 0];
                for &x in v {
                    r[0] = r[0].wrapping_add(x);
                    r[1] = r[1].wrapping_sub(x);
                    r[2] = r[2].min(x);
                    r[3] = r[3].max(x);
                    r[4] ^= x;
                }
                r
            }
        }
        {
            let all: Vec<$ty> = values(140).iter().map(|&x| x as $ty).collect();
            let mut h = 0u64;
            for skip in [0usize, 1, 3] {
                for n in 0..=130usize {
                    let v = black_box(&all[skip..skip + n]);
                    mix(&mut h, $name::sum(v) as u64);
                    mix(&mut h, $name::counted(v) as u64);
                    mix(&mut h, $name::max(v).map_or(0x55, |x| x as u64));
                    mix(&mut h, $name::min(v).map_or(0xaa, |x| x as u64));
                    let (s, lo, hi) = $name::three(v);
                    mix(&mut h, s as u64 ^ (lo as u64).rotate_left(21) ^ (hi as u64).rotate_left(42));
                    for x in $name::five(v) {
                        mix(&mut h, x as u64);
                    }
                }
            }
            println!("{} {:016x}", stringify!($name), h);
        }
    };
}

/// `while i + 1 < N`: two elements a trip, bounds-checked.
macro_rules! pairs {
    ($name:ident, $n:expr) => {{
        #[inline(never)]
        fn $name(acc: &mut [u64; $n], input: &[u32; $n], key: &[u32; $n]) {
            let mut i = 0usize;
            while i.wrapping_add(1) < $n {
                let (a, b) = ((input[i] ^ key[i]) as u64, (input[i.wrapping_add(1)] ^ key[i.wrapping_add(1)]) as u64);
                acc[i] = acc[i].wrapping_add(a.wrapping_mul(b));
                acc[i.wrapping_add(1)] = acc[i.wrapping_add(1)].wrapping_add(a ^ b.rotate_left(13));
                i = i.wrapping_add(2);
            }
        }
        let v = values(64);
        let mut acc = [0u64; $n];
        let mut h = 0u64;
        for round in 0..8 {
            let input: [u32; $n] = std::array::from_fn(|i| v[round * 3 + i] as u32);
            let key: [u32; $n] = std::array::from_fn(|i| (v[40 - round + i] >> 32) as u32);
            $name(black_box(&mut acc), black_box(&input), black_box(&key));
            for &x in &acc {
                mix(&mut h, x);
            }
        }
        println!("{} {:016x}", stringify!($name), h);
    }};
}

fn main() {
    widening!(u8_u16, u8, u16);
    widening!(u8_i16, u8, i16);
    widening!(u8_u32, u8, u32);
    widening!(u8_i32, u8, i32);
    widening!(u8_u64, u8, u64);
    widening!(u8_i64, u8, i64);
    widening!(i8_u16, i8, u16);
    widening!(i8_i16, i8, i16);
    widening!(i8_u32, i8, u32);
    widening!(i8_i32, i8, i32);
    widening!(i8_u64, i8, u64);
    widening!(i8_i64, i8, i64);
    widening!(u16_u32, u16, u32);
    widening!(u16_i32, u16, i32);
    widening!(u16_u64, u16, u64);
    widening!(u16_i64, u16, i64);
    widening!(i16_u32, i16, u32);
    widening!(i16_i32, i16, i32);
    widening!(i16_u64, i16, u64);
    widening!(i16_i64, i16, i64);
    widening!(u32_u64, u32, u64);
    widening!(u32_i64, u32, i64);
    widening!(i32_u64, i32, u64);
    widening!(i32_i64, i32, i64);
    same_width!(same_u8, u8);
    same_width!(same_i8, i8);
    same_width!(same_u16, u16);
    same_width!(same_i16, i16);
    same_width!(same_u32, u32);
    same_width!(same_i32, i32);
    same_width!(same_u64, u64);
    same_width!(same_i64, i64);
    pairs!(pairs_1, 1);
    pairs!(pairs_2, 2);
    pairs!(pairs_4, 4);
    pairs!(pairs_5, 5);
    pairs!(pairs_8, 8);
    pairs!(pairs_15, 15);
}
