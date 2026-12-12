#[allow(dead_code)]
mod benchmark {
    include!("dotnet_benchmark.rs");

    pub fn run(folder: &str) {
        assert_eq!(rayon::current_num_threads(), 1);
        for (tier, mode) in [("small", "pretrained"), ("large", "trained-ann")] {
            let path = std::path::Path::new(folder).join(format!("{tier}.bin"));
            let a = read_input(path.to_str().unwrap());
            let cfg = HNSWBuildConfiguration::default()
                .with_num_neighbors(32).with_ef_construction(200);
            let p = tachiom::kmeans::KMeansParams::default();
            let train = a.assignments.len().min((p.points_per_centroid * a.coarse_count).max(a.coarse_count));
            println!("PROFILE tier={tier} mode={mode} dim={} docs={} tokens={} k={} train={} points_per_centroid={} routing_M={} routing_efConstruction={} assignment_M={} assignment_efConstruction={} assignment_efSearch={} assignment_lambda={} epochs=3 pq_epochs=3 pq_sample=1024 seed=42 threads={}",
                a.dim, a.lengths.len(), a.assignments.len(), a.coarse_count, train,
                p.points_per_centroid, cfg.num_neighbors_per_vec, cfg.ef_construction,
                p.hnsw_build.num_neighbors_per_vec, p.hnsw_build.ef_construction,
                p.hnsw_search.ef_search, p.hnsw_search.early_termination.lambda(), rayon::current_num_threads());
            drop(build(&a, mode));
            for repeat in 0..3 {
                let start = Instant::now();
                let index = build(&a, mode);
                println!("PROFILE_BUILD tier={tier} mode={mode} repeat={repeat} elapsed_ms={}", start.elapsed().as_secs_f64()*1000.);
                drop(index);
            }
        }
    }
}

fn main() {
    benchmark::run(&std::env::args().nth(1).unwrap());
}
