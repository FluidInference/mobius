// Telegram's live session, fed 0.1 s at a time. usage: live MODEL VAD BEAM LANG_CODE:F32_FILE...
use tinyasr::{Event, Options, Session};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let m = tinyasr::Models::load_file(&a[1], &a[2]).unwrap();
    for s in &a[4..] {
        let (l, p) = s.split_once(':').unwrap();
        let x: Vec<f32> = std::fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let mut t = Session::new(&m, l, Options { beam: a[3].parse().unwrap(), ..Options::default() }).unwrap();
        let mut out = String::new();
        let mut take = |ev: Vec<Event>| for e in ev { if let Event::Commit(ws) = e { for w in ws { if !w.join { out.push(' '); } out.push_str(&w.text); } } };
        for c in x.chunks(1600) { take(t.push(c)); }
        take(t.finish());
        println!("{}\t{}", std::path::Path::new(p).file_stem().unwrap().to_str().unwrap(), out.trim().replace('\n', " "));
    }
}
