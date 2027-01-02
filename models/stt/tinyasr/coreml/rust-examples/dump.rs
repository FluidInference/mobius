// Shipped INT4 runtime as an independent reference: greedy tokens + full-context encoder output per clip.
// usage: dump MODEL OUT_DIR LANG_INDEX:F32_FILE...
use std::{env, fs, path::Path};
fn main() {
    let a: Vec<String> = env::args().collect();
    let m = tinyasr::model::Model::from_file(Path::new(&a[1])).unwrap();
    for s in &a[3..] {
        let (l, p) = s.split_once(':').unwrap();
        let (l, p) = (l.parse::<usize>().unwrap(), Path::new(p));
        let x: Vec<f32> = fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let (enc, te) = m.encode_audio(&x, l).unwrap();
        let t = m.search(&enc, te, l, env::var("BEAM").map_or(1, |b| b.parse().unwrap()), true, None);
        let stem = p.file_stem().unwrap().to_str().unwrap();
        fs::write(Path::new(&a[2]).join(format!("{stem}.enc")), enc.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        println!("{stem} {te} {}", t.iter().map(|t| t.id.to_string()).collect::<Vec<_>>().join(","));
    }
}
