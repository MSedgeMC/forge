// Recursive Fibonacci: call-heavy recursion (prologue/epilogue, argument and
// return-value moves, a value kept live across the first call).
fn fib(n: u64) -> u64 {
    if n < 2 { n } else { fib(n - 1) + fib(n - 2) }
}
fn main() {
    let n: u64 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(40);
    println!("{}", fib(n));
}
