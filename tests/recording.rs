//! Recording kernels on one thread must not disturb others. With the driver's default capture mode it did: other
//! threads crashed inside the driver, in each of three runs of this test (driver 617.71, Windows).

use engine_room::gpu::{Arg::*, Gpu};
use std::time::{Duration, Instant};

const ADD: &str = r#"extern "C" __global__ void add(float* x, int n, float by) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] = x[i] * 0.5f + by;
}"#;

#[test]
fn threads_do_not_disturb_each_other() {
    let start = Instant::now();
    let work = move |records: bool| {
        let gpu = Gpu::new().unwrap();
        let add = gpu.compile(ADD, &[], ["add"])[0];
        let mut rounds = 0;
        while start.elapsed() < Duration::from_secs(8) {
            let x = gpu.upload(&[1f32; 1000]);
            let run = || (0..100).for_each(|i| gpu.run(add, 2, 256, &[At(x.at), Int(1000), Real(i as f32)]));
            if records {
                let list = gpu.record(run);
                (0..3).for_each(|_| gpu.play(&list));
            } else {
                (0..3).for_each(|_| run());
            }
            let want = (0..300).fold(1f32, |x, i| x * 0.5 + (i % 100) as f32);
            assert!(x.read::<f32>(1000).iter().all(|v| *v == want), "kernels ran out of order or with other values");
            rounds += 1;
        }
        rounds
    };
    let threads: Vec<_> = [true, true, true, false, false, false].map(|r| std::thread::spawn(move || work(r))).into();
    let rounds: Vec<i32> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    println!("rounds {rounds:?}");
}
