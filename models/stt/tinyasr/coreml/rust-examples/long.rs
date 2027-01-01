// Telegram's own long-recording path. usage: long MODEL VAD BEAM LANG_CODE:F32_FILE...
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let m = tinyasr::Models::load_file(&a[1], &a[2]).unwrap();
    for s in &a[4..] {
        let (l, p) = s.split_once(':').unwrap();
        let x: Vec<f32> = std::fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let mut t = tinyasr::Transcription::new(&m, l, a[3].parse().unwrap()).unwrap();
        t.push(&x); t.finish();
        let mut out = String::new();
        for w in t.flatten() { if !w.join { out.push(' '); } out.push_str(&w.text); }
        println!("{}\t{}", std::path::Path::new(p).file_stem().unwrap().to_str().unwrap(), out.trim().replace('\n', " "));
    }
}
