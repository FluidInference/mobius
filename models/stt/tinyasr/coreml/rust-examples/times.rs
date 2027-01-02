// Word times from the same path.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let m = tinyasr::Models::load_file(&a[1], &a[2]).unwrap();
    for s in &a[4..] {
        let (l, p) = s.split_once(':').unwrap();
        let x: Vec<f32> = std::fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let mut t = tinyasr::Transcription::new(&m, l, a[3].parse().unwrap()).unwrap();
        t.push(&x); t.finish();
        
        let n = std::path::Path::new(p).file_stem().unwrap().to_str().unwrap().to_string(); for w in t.flatten() { println!("{}\t{:.2}\t{:.2}\t{}", n, w.start, w.end, w.text.trim()); }
    }
}
