//! Exercise Rust-specific tree-sitter nodes for the astrolabe analyzer.

use std::collections::HashMap;
use std::fmt::{self, Display};
use std::num::ParseIntError;

const MAX: usize = 1 << 10;
static LOGO: &str = "astrolabe";

mod helpers {
    pub(crate) fn hidden() {}

    pub fn shadowing() -> String {
        let x = "first";
        let x = x.len(); // shadow with new type
        let y = {
            let x = x + 1; // nested scope
            x
        };
        format!("{x}-{y}")
    }
}

// ---------- traits, generics, associated types ----------

pub trait Greet {
    fn greet(&self) -> String;

    fn shout(&self) -> String {
        self.greet().to_uppercase() // default method
    }
}

pub trait Named {
    type Id: Copy; // associated type with bound
    fn id(&self) -> Self::Id;
}

#[derive(Debug, Clone, PartialEq)]
struct Point {
    x: f64,
    y: f64,
}

struct Pair(i32, i32); // tuple struct
struct Unit; // unit struct

enum Shape {
    Circle(f64),
    Rect { width: f64, height: f64 },
    Empty,
}

struct Wrapper<T> {
    inner: T,
}

impl<T: Display> Wrapper<T> {
    fn show(&self) -> String {
        format!("{}", self.inner)
    }
}

impl Greet for Point {
    fn greet(&self) -> String {
        format!("point ({}, {})", self.x, self.y)
    }
}

impl Named for Pair {
    type Id = i32;
    fn id(&self) -> i32 {
        self.0 // tuple index access
    }
}

impl Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Shape::Circle(r) => write!(f, "circle({r:.2})"),
            Shape::Rect { width, height } => write!(f, "rect({width}x{height})"),
            Shape::Empty => f.write_str("empty"),
        }
    }
}

// ---------- the shared function set ----------

fn fib(n: u64) -> u64 {
    if n <= 1 {
        n
    } else {
        fib(n - 1) + fib(n - 2)
    }
}

fn max_of(a: i32, b: i32) -> i32 {
    if a > b { a } else { b }
}

fn sum_to(n: u64) -> u64 {
    let mut total = 0;
    for i in 1..=n {
        total += i;
    }
    total
}

fn is_even(n: i64) -> bool {
    n % 2 == 0
}

fn greet(name: &str) -> String {
    format!("hello, {name}!") // inline format capture
}

fn count_vowels(s: &str) -> usize {
    s.chars()
        .filter(|c| "aeiou".contains(c.to_ascii_lowercase()))
        .count()
}

fn factorial(n: u64) -> u64 {
    let mut result = 1u64;
    let mut i = n;
    while i > 1 {
        result *= i;
        i -= 1;
    }
    result
}

fn dot_product(xs: &[f64], ys: &[f64]) -> f64 {
    xs.iter().zip(ys.iter()).map(|(a, b)| a * b).sum()
}

// ---------- pattern matching ----------

fn classify(x: i32) -> String {
    match x {
        0 => "zero".into(),
        1 | 2 | 3 => "small".into(), // or-pattern
        n if (4..=9).contains(&n) => format!("medium {n}"), // guard + range
        10..=99 => "two-digit".into(),
        negative if negative < 0 => format!("negative {negative}"),
        _ => "other".into(),
    }
}

fn describe(shape: &Shape) -> String {
    match shape {
        Shape::Circle(r) if *r > 10.0 => format!("big circle {r}"), // ref binding in guard
        Shape::Circle(r) => format!("circle of radius {r}"),
        Shape::Rect { width: w, height } => format!("rect {w}x{height}"), // destructuring + rename
        Shape::Empty => "nothing".to_string(),
    }
}

fn binding_at_demo(input: (i32, Option<String>)) -> String {
    match input {
        (n @ 1..=5, Some(ref s)) => format!("small {n} with {s}"), // @ binding + ref
        (_, Some(moved)) => moved,
        (big, None) if big > 100 => format!("huge {big}"),
        (_, None) => String::new(),
    }
}

fn tuple_destructure(p: Pair) -> i32 {
    let Pair(a, b) = p;
    let (x, (y, z)) = (1, (2, 3));
    a + b + x + y + z
}

fn or_pattern_nested(cmd: &Option<char>) -> bool {
    matches!(cmd, Some('h' | 'H' | '?')) // nested or-pattern in matches!
}

// ---------- if let / while let / let else ----------

fn optionals(input: Option<&str>) -> String {
    let Some(s) = input else {
        return String::from("none"); // let-else with diverging block
    };
    if let Some(c) = s.chars().next() {
        return c.to_string();
    }
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c == ' ' {
            break;
        }
    }
    s.into()
}

// ---------- iterators, closures ----------

fn closure_demo() -> Vec<i32> {
    let base = 10;
    let add = |x: i32| x + base; // inferred return
    let typed = |x: i32| -> i32 { x * x }; // explicit closure return type
    let consumes = move || format!("{base}"); // move closure
    let _ = consumes();
    (0..5)
        .map(add)
        .map(|x| typed(x) % 7)
        .filter(|x| *x != 0)
        .collect()
}

fn iterator_pipeline(matrix: &[Vec<i32>]) -> HashMap<i32, usize> {
    matrix
        .iter()
        .flat_map(|row| row.into_iter().filter(|c| **c > 0))
        .map(|c| (*c, 1usize))
        .collect()
}

// ---------- generics, bounds, where clauses ----------

fn largest<T: PartialOrd + Copy>(list: &[T]) -> T {
    let mut best = list[0];
    for &item in list {
        if item > best {
            best = item;
        }
    }
    best
}

fn combine<K, V>(map: &HashMap<K, V>) -> usize
where
    K: std::hash::Hash + Eq,
    V: Clone,
{
    map.len()
}

fn unsized_ok<T: ?Sized>(value: &T) -> bool {
    std::ptr::eq(value, value)
}

fn take_const<const N: usize>(bytes: &[u8; N]) -> usize {
    bytes.len()
}

fn apply_twice(f: for<'a> fn(&'a str) -> &'a str, s: &str) -> String {
    f(f(s)).to_string() // higher-ranked lifetime
}

// ---------- impl Trait / dyn Trait ----------

fn make_greeter(kind: u8) -> Box<dyn Greet> {
    match kind {
        0 => Box::new(Point { x: 1.0, y: 2.0 }),
        1.. => Box::new(Point { x: 0.0, ..Point { x: 1.0, y: 1.0 } }), // struct update syntax
        _ => panic!("unknown greeter kind {kind}"),
    }
}

fn takes_impl(g: &impl Greet) -> String {
    g.shout()
}

fn returns_impl(n: u64) -> impl Iterator<Item = u64> {
    (0..n).filter(|x| x % 3 == 0)
}

// ---------- results and the ? operator ----------

fn parse(s: &str) -> Result<u64, ParseIntError> {
    s.trim().parse::<u64>() // turbofish
}

fn parse_with_default(s: &str, fallback: u64) -> u64 {
    parse(s).unwrap_or(fallback)
}

fn parse_or_double(s: &str) -> Result<u64, String> {
    let v = parse(s).map_err(|e| format!("bad input: {e}"))?; // ? operator
    v.checked_mul(2).ok_or_else(|| "overflow".to_string())
}

// ---------- lifetimes ----------

fn longest<'a>(x: &'a str, y: &'a str) -> &'a str {
    if x.len() > y.len() {
        x
    } else {
        y
    }
}

// ---------- pointers, unsafe, statics ----------

fn pointer_demo() -> i32 {
    let mut value = 5;
    let r = &mut value;
    *r += 1;
    let p: *const i32 = &value; // raw pointer
    let r#fn = "raw identifier"; // raw identifier
    let shadowed = r#fn.len();
    unsafe {
        let indirect = &p as *const *const i32;
        let _ = *indirect; // unsafe deref
    }
    let boxed = Box::new(vec![1, 2, 3]);
    let inner = &*boxed; // deref coercion
    value + shadowed as i32 + inner[0]
}

// ---------- strings and literals ----------

fn strings() {
    let raw = r"C:\path\no\escape";
    let raw_hash = r#"quote "inside" and {not_format}"#;
    let byte = b'B';
    let bytes = b"bytes";
    let grin = '\u{1F600}';
    let escaped = "tab\tnewline\nunicode\u{a54d}";
    let numeric = (0xffff_ffffu32 + 0b1010_0101 + 0o755 + 123u8 as u32) / 2;
    let neg = -3.5f64;
    let _ = (raw, raw_hash, byte, bytes, grin, escaped, numeric, neg);
}

// ---------- loops ----------

fn find_in_matrix(grid: &[Vec<i32>], target: i32) -> Option<(usize, usize)> {
    let mut found = None;
    'outer: for (i, row) in grid.iter().enumerate() {
        for (j, cell) in row.iter().enumerate() {
            if *cell == target {
                found = Some((i, j));
                break 'outer; // labeled break
            }
            if *cell == i32::MIN {
                continue 'outer; // labeled continue
            }
        }
    }
    found
}

fn loop_value() -> u32 {
    let mut n = 0;
    let outcome = loop {
        n += 1;
        if n >= 10 {
            break n; // break with value
        }
        continue;
    };
    outcome
}

// ---------- async / await ----------

async fn async_helper(s: &str) -> String {
    s.to_string()
}

async fn fetch(url: &str) -> String {
    let trimmed = url.trim_start_matches("http://");
    async_helper(trimmed).await
}

// ---------- attributes and macros ----------

#[test]
fn generated_test() {
    assert_eq!(fib(5), 5);
    assert!(or_pattern_nested(&Some('?')));
    let v = vec![1, 2, 3];
    println!("debug: {v:?}");
    let _unused = helpers::shadowing();
}
