//! lid MODEL OUT_DIR WAV.f32...: writes each clip's log-mel (80 x 3000) and prints its probabilities padded to 30 s, then unpadded
use tinyasr::lid::{Mode, Model};
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let m = Model::from_file(&a[0]).unwrap();
    println!("{}", m.languages().join(" "));
    for f in &a[2..] {
        let x: Vec<f32> = std::fs::read(f).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let name = std::path::Path::new(f).file_stem().unwrap().to_str().unwrap().to_string();
        let mel: Vec<u8> = m.log_mel_30s(&x).iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(format!("{}/{}.mel", a[1], name), mel).unwrap();
        for mode in [Mode::Exact, Mode::Fast] {
            let p = m.predict(&x, mode);
            println!("{name} {} {}", x.len(), p.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "));
        }
    }
}
