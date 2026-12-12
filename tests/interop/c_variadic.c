#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>

long long rust_sum_ints(int n, ...);
double rust_sum_doubles(int n, ...);
double rust_pairs(int n, ...);
long long rust_after_six(long long a, long long b, long long c, long long d, long long e, long long f, int n, ...);
long long rust_vsum(int n, va_list ap);
int rust_format(char *buf, size_t len, const char *fmt, ...);

long long c_sum_ints(int n, ...) {
    va_list ap;
    va_start(ap, n);
    long long sum = 0;
    for (int i = 0; i < n; i++) sum += va_arg(ap, long long);
    va_end(ap);
    return sum;
}

/* `n` (long long, double) pairs. */
double c_pairs(int n, ...) {
    va_list ap;
    va_start(ap, n);
    double sum = 0;
    for (int i = 0; i < n; i++) {
        sum += (double)va_arg(ap, long long);
        sum += va_arg(ap, double);
    }
    va_end(ap);
    return sum;
}

/* A C `va_list` read by Rust. */
long long c_forward(int n, ...) {
    va_list ap;
    va_start(ap, n);
    long long sum = rust_vsum(n, ap);
    va_end(ap);
    return sum;
}

/* A Rust `VaList` read by C. */
long long c_vsum(int n, va_list ap) {
    long long sum = 0;
    for (int i = 0; i < n; i++) sum += va_arg(ap, long long);
    return sum;
}

int c_vformat(char *buf, size_t len, const char *fmt, va_list ap) {
    return vsnprintf(buf, len, fmt, ap);
}

/* Rust variadic definitions called by C: arguments in registers only, then
   past the six integer and eight vector registers. */
long long c_calls_rust(void) {
    char buf[64];
    long long sum = rust_sum_ints(0);
    sum += rust_sum_ints(3, 1LL, 2LL, 3LL);
    sum += rust_sum_ints(9, 1LL, 2LL, 3LL, 4LL, 5LL, 6LL, 7LL, 8LL, 9LL);
    sum += (long long)rust_sum_doubles(2, 0.5, 1.5);
    sum += (long long)rust_sum_doubles(11, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0);
    sum += (long long)rust_pairs(7, 1LL, 0.5, 2LL, 0.5, 3LL, 0.5, 4LL, 0.5, 5LL, 0.5, 6LL, 0.5, 7LL, 0.5);
    sum += rust_after_six(1, 2, 3, 4, 5, 6, 3, 100LL, 200LL, 300LL);
    sum += rust_format(buf, sizeof buf, "%d %s %.2f %lld", 7, "seven", 7.25, 7000000000LL);
    for (const char *p = buf; *p; p++) sum += *p;
    return sum;
}

#if defined(__x86_64__)
/* The other calling convention of the architecture, with its own list. */
__attribute__((ms_abi)) long long c_ms_sum(int n, ...) {
    __builtin_ms_va_list ap;
    __builtin_ms_va_start(ap, n);
    long long sum = 0;
    for (int i = 0; i < n; i++) sum += __builtin_va_arg(ap, long long);
    sum += (long long)__builtin_va_arg(ap, double);
    __builtin_ms_va_end(ap);
    return sum;
}

/* (The System V list is the `va_list` of every target this runs on.) */
__attribute__((sysv_abi)) long long c_sysv_sum(int n, ...) {
    va_list ap;
    va_start(ap, n);
    long long sum = 0;
    for (int i = 0; i < n; i++) sum += va_arg(ap, long long);
    sum += (long long)va_arg(ap, double);
    va_end(ap);
    return sum;
}
#endif
