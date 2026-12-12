// AArch64 NEON long multiplies and pairwise long adds: `vmull`, `vmull_high`,
// `vmlal`, `vmlal_high`, `vmlsl`, `vpaddlq` and `vpadalq` at every element
// width, signed and unsigned, over inputs with the extremes of each lane, and
// the stripe loop of XXH3 that is made of them.

#[cfg(target_arch = "aarch64")]
mod neon_long {
    use std::arch::aarch64::*;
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

    fn mix(h: &mut u64, x: u64) {
        *h = (*h ^ x).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(23);
    }

    macro_rules! long_ops {
        ($name:ident, $n:ty, $w:ty, $lanes:expr, $load:ident, $loadw:ident, $store:ident, $low:ident, $high:ident,
         $mull:ident, $mull_high:ident, $mlal:ident, $mlal_high:ident, $mlsl:ident, $paddl:ident, $padal:ident) => {
            #[inline(never)]
            fn $name(a: &[$n; $lanes], b: &[$n; $lanes], acc: &[$w; $lanes / 2], h: &mut u64) {
                unsafe {
                    let (va, vb, vacc) = ($load(a.as_ptr()), $load(b.as_ptr()), $loadw(acc.as_ptr()));
                    let mut out = [[0 as $w; $lanes / 2]; 10];
                    $store(out[0].as_mut_ptr(), $mull($low(va), $low(vb)));
                    $store(out[1].as_mut_ptr(), $mull_high(va, vb));
                    $store(out[2].as_mut_ptr(), $mlal(vacc, $low(va), $low(vb)));
                    $store(out[3].as_mut_ptr(), $mlal_high(vacc, va, vb));
                    $store(out[4].as_mut_ptr(), $mlsl(vacc, $high(va), $low(vb)));
                    $store(out[5].as_mut_ptr(), $paddl(va));
                    $store(out[6].as_mut_ptr(), $padal(vacc, vb));
                    // Halves of different operands, and one operand twice.
                    $store(out[7].as_mut_ptr(), $mlal($mlal_high(vacc, vb, va), $high(va), $low(vb)));
                    $store(out[8].as_mut_ptr(), $mull($low(va), $low(va)));
                    // The accumulator is an operand too.
                    $store(out[9].as_mut_ptr(), $padal($paddl(va), va));
                    for row in out {
                        for x in row {
                            mix(h, x as u64);
                        }
                    }
                }
            }
            {
                let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ $lanes);
                let mut h = 0u64;
                let edges: [$n; 4] = [0, <$n>::MAX, <$n>::MIN, 1];
                for round in 0..64usize {
                    let a: [$n; $lanes] = std::array::from_fn(|i| if round < 16 { edges[(round + i) % 4] } else { rng.next() as $n });
                    let b: [$n; $lanes] = std::array::from_fn(|i| if round < 16 { edges[(round / 4 + i / 2) % 4] } else { rng.next() as $n });
                    let acc: [$w; $lanes / 2] = std::array::from_fn(|i| if round % 5 == 0 { <$w>::MAX - i as $w } else { rng.next() as $w });
                    $name(black_box(&a), black_box(&b), black_box(&acc), &mut h);
                }
                println!("{} {:016x}", stringify!($name), h);
            }
        };
    }

    #[repr(align(64))]
    struct Acc([u64; 8]);

    type Stripe = [[u8; 16]; 4];

    #[inline(always)]
    fn accumulate(acc: &mut Acc, input: &Stripe, secret: &Stripe) {
        unsafe {
            let mut i = 0usize;
            let xacc = acc.0.as_mut_ptr() as *mut uint64x2_t;
            while i.wrapping_add(1) < 4 {
                let data_1 = vreinterpretq_u64_u8(vld1q_u8(input[i].as_ptr()));
                let data_2 = vreinterpretq_u64_u8(vld1q_u8(input[i.wrapping_add(1)].as_ptr()));
                let key_1 = veorq_u64(data_1, vreinterpretq_u64_u8(vld1q_u8(secret[i].as_ptr())));
                let key_2 = veorq_u64(data_2, vreinterpretq_u64_u8(vld1q_u8(secret[i.wrapping_add(1)].as_ptr())));
                let halves = vuzpq_u32(vreinterpretq_u32_u64(key_1), vreinterpretq_u32_u64(key_2));
                let sum_1 = vmlal_u32(vextq_u64(data_1, data_1, 1), vget_low_u32(halves.0), vget_low_u32(halves.1));
                let sum_2 = vmlal_high_u32(vextq_u64(data_2, data_2, 1), halves.0, halves.1);
                xacc.add(i).write(vaddq_u64(*xacc.add(i), sum_1));
                xacc.add(i.wrapping_add(1)).write(vaddq_u64(*xacc.add(i.wrapping_add(1)), sum_2));
                i = i.wrapping_add(2);
            }
        }
    }

    #[inline(never)]
    fn scramble(acc: &mut Acc, secret: &[u8]) {
        assert!(secret.len() >= 64);
        unsafe {
            let xacc = acc.0.as_mut_ptr() as *mut uint64x2_t;
            let prime = vdup_n_u32(0x9e37_79b1);
            for i in 0..4 {
                let v = *xacc.add(i);
                let x = veorq_u64(veorq_u64(v, vshrq_n_u64(v, 47)), vreinterpretq_u64_u8(vld1q_u8(secret.as_ptr().add(16 * i))));
                let hi = vmulq_u32(vreinterpretq_u32_u64(vshrq_n_u64(x, 32)), vdupq_n_u32(0x9e37_79b1));
                xacc.add(i).write(vmlal_u32(vshlq_n_u64(vreinterpretq_u64_u32(hi), 32), vmovn_u64(x), prime));
            }
        }
    }

    #[inline(never)]
    fn stripes(acc: &mut Acc, input: &[u8], secret: &[u8], n: usize) {
        for i in 0..n {
            unsafe {
                accumulate(acc, &*(input.as_ptr().add(i * 64) as *const Stripe), &*(secret.as_ptr().add(i * 8) as *const Stripe));
            }
        }
    }

    pub fn run() {
        long_ops!(long_u8, u8, u16, 16, vld1q_u8, vld1q_u16, vst1q_u16, vget_low_u8, vget_high_u8, vmull_u8, vmull_high_u8, vmlal_u8, vmlal_high_u8, vmlsl_u8, vpaddlq_u8, vpadalq_u8);
        long_ops!(long_s8, i8, i16, 16, vld1q_s8, vld1q_s16, vst1q_s16, vget_low_s8, vget_high_s8, vmull_s8, vmull_high_s8, vmlal_s8, vmlal_high_s8, vmlsl_s8, vpaddlq_s8, vpadalq_s8);
        long_ops!(long_u16, u16, u32, 8, vld1q_u16, vld1q_u32, vst1q_u32, vget_low_u16, vget_high_u16, vmull_u16, vmull_high_u16, vmlal_u16, vmlal_high_u16, vmlsl_u16, vpaddlq_u16, vpadalq_u16);
        long_ops!(long_s16, i16, i32, 8, vld1q_s16, vld1q_s32, vst1q_s32, vget_low_s16, vget_high_s16, vmull_s16, vmull_high_s16, vmlal_s16, vmlal_high_s16, vmlsl_s16, vpaddlq_s16, vpadalq_s16);
        long_ops!(long_u32, u32, u64, 4, vld1q_u32, vld1q_u64, vst1q_u64, vget_low_u32, vget_high_u32, vmull_u32, vmull_high_u32, vmlal_u32, vmlal_high_u32, vmlsl_u32, vpaddlq_u32, vpadalq_u32);
        long_ops!(long_s32, i32, i64, 4, vld1q_s32, vld1q_s64, vst1q_s64, vget_low_s32, vget_high_s32, vmull_s32, vmull_high_s32, vmlal_s32, vmlal_high_s32, vmlsl_s32, vpaddlq_s32, vpadalq_s32);

        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let input: Vec<u8> = (0..40 * 64).map(|i| if i % 97 < 8 { 0xff } else { rng.next() as u8 }).collect();
        let secret: Vec<u8> = (0..40 * 8 + 64).map(|_| rng.next() as u8).collect();
        let mut acc = Acc([0x3c6e_f372_fe94_f82b, 0xa54f_f53a_5f1d_36f1, 0x510e_527f_ade6_82d1, 0x9b05_688c_2b3e_6c1f, 1, u64::MAX, 0, 1 << 63]);
        let mut h = 0u64;
        for n in 0..=40usize {
            stripes(black_box(&mut acc), black_box(&input), black_box(&secret), n);
            scramble(black_box(&mut acc), black_box(&secret[n * 8..n * 8 + 64]));
            for &x in &acc.0 {
                mix(&mut h, x);
            }
        }
        println!("xxh3_stripes {:016x} {:016x}", h, acc.0[3]);
    }
}

fn main() {
    #[cfg(target_arch = "aarch64")]
    neon_long::run();
    println!("done");
}
