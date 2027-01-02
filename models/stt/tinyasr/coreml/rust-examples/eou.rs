// End-of-turn probability of whole files. usage: eou MODEL LANG_INDEX:F32_FILE...
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let m = tinyasr::model::Model::from_bytes(&std::fs::read(&a[1]).unwrap()).unwrap();
    for s in &a[2..] {
        let (l, p) = s.split_once(':').unwrap();
        let x: Vec<f32> = std::fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        println!("{}\t{:.3}", std::path::Path::new(p).file_stem().unwrap().to_str().unwrap(), m.full_head(&x, l.parse().unwrap()).1.unwrap());
    }
}
