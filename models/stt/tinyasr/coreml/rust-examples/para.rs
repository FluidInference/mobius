//! para MODEL LANG TEXT_FILE: one sentence per line in; its probabilities, then the whole text laid out in paragraphs
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (m, t) = (std::fs::read(&a[0]).unwrap(), std::fs::read_to_string(&a[2]).unwrap());
    let s: Vec<&str> = t.lines().take(60).collect();
    for p in tinyasr::para_probs(&m, &s, &a[1]) { println!("{} {} {}", p[0], p[1], p[2]); }
    println!("---");
    let mut out = String::new();
    for w in tinyasr::para_format(&m, &t, &a[1]) { if !w.join && !out.is_empty() { out.push(' '); } out.push_str(&w.text); }
    print!("{out}");
}
