//! Execute against the exact upstream crate; no translated retrieval implementation.
use half::f16;
use std::collections::HashMap;
use std::cell::RefCell;
use std::fmt::Write;
use tachiom::graph::{Graph, GraphTrait};
use tachiom::hnsw::{HNSW, HNSWBuildConfiguration};
use tachiom::tachiom::{Tachiom, TachiomBuildParams, TacParams, Clustering};
use vectorium::{Dataset, DenseMultiVectorView, DotProduct, MultiVecTwoLevelProductQuantizer,
    MultiVectorDatasetGrowable, PlainDenseDataset, PlainDenseQuantizer, SquaredEuclideanDistance};
use vectorium::{DenseVectorView, QueryEvaluator, VectorEncoder};
use vectorium::core::dataset::ScoredItemGeneric;

fn main() {
    let dim = 8;
    let coarse: Vec<f32> = vec![0.5,0.,0.,0.,0.,0.,0.,0., -0.5,0.,0.,0.,0.,0.,0.,0., 0.,0.5,0.,0.,0.,0.,0.,0.];
    let vectors: Vec<f32> = vec![
        0.8,0.2,-0.1,0.3,0.4,0.1,-0.2,0.6,
        -0.8,0.1,0.2,-0.4,0.1,-0.3,0.7,0.2,
        0.1,0.9,-0.3,0.2,-0.5,0.4,0.1,-0.2,
        -0.6,-0.2,0.8,0.1,0.2,0.7,-0.4,-0.1,
        0.5,0.3,0.1,-0.7,0.4,-0.2,0.1,0.5,
        0.2,0.6,0.3,0.9,-0.1,0.2,0.3,-0.5,
        0.7,-0.4,-0.2,0.1,0.6,0.3,-0.1,0.4];
    let lengths = [2usize,0,1,3,1];
    let assignments = [0usize,1,2,1,0,2,0];
    let pq: Vec<f32> = (0..4).flat_map(|m| (0..256).flat_map(move |k| [(k as f32-128.)/64., (((k*37+m*13)%256) as f32-128.)/96.])).collect();
    let queries = vec![vec![1.,0.2,0.1,0.3,-0.2,0.1,0.4,0.6],
        vec![1.,0.,0.,0.,0.,0.,0.,0., 0.,1.,0.,0.,0.,0.,0.,0., 0.,0.,1.,0.,0.,0.,0.,0.],
        vec![-0.7,-0.2,-0.1,0.5,0.3,-0.4,0.2,0.1]];
    let mut json = format!("{{\"upstream\":\"61e52e13a4545b003eed02886b38bf58bdfd422b\",\"dimension\":{dim},\"vectors\":{vectors:?},\"coarse\":{coarse:?},\"pq\":{pq:?},\"lengths\":{lengths:?},\"assignments\":{assignments:?},\"cases\":[");
    let mut first = true;
    for normalize in [false,true] {
        let quantizer = MultiVecTwoLevelProductQuantizer::<4,f16>::from_pretrained(dim,
            PlainDenseDataset::<f32,SquaredEuclideanDistance>::from_raw(coarse.clone().into_boxed_slice(),3,PlainDenseQuantizer::new(dim)),
            (0..4).map(|m| PlainDenseDataset::from_raw(pq[m*512..(m+1)*512].to_vec().into_boxed_slice(),256,PlainDenseQuantizer::new(2))).collect(), normalize);
        let docs = MultiVectorDatasetGrowable::new(quantizer);
        let input: Vec<f16> = vectors.iter().copied().map(f16::from_f32).collect();
        // Encode using supplied TAC assignments, including intentionally non-nearest groups.
        let mut encoded = Vec::new();
        let mut offsets = vec![0usize];
        let mut start = 0;
        for &len in &lengths {
            docs.encoder().push_encoded_with_ids(DenseMultiVectorView::new(&input[start*dim..(start+len)*dim],dim),
                &assignments[start..start+len].iter().map(|&x| x as u32).collect::<Vec<_>>(), &mut encoded);
            start += len; offsets.push(encoded.len());
        }
        let dataset = vectorium::MultiVectorDataset::from_raw(encoded.into_boxed_slice(),offsets.into_boxed_slice(),docs.encoder().clone());
        let centroid_ds = PlainDenseDataset::<f16,DotProduct>::from_raw(coarse.iter().copied().map(f16::from_f32).collect::<Vec<_>>().into_boxed_slice(),3,PlainDenseQuantizer::new(dim));
        let graph = HNSW::<_,Graph>::build_index(centroid_ds,&HNSWBuildConfiguration::default());
        let index = Tachiom::<4>::from_parts(graph,&assignments,dataset);
        for query in &queries {
            for (probes,candidates,alpha,beta) in [(3,5,None,None),(1,2,None,None),(3,5,Some(0.0),Some(1))] {
              for (ef,lambda) in [(64,None),(1,Some(0.)),(1,Some(0.5)),(2,Some(1.)),(1,Some(2.)),(8,Some(3.))] {
                let hits = index.search(DenseMultiVectorView::new(query,dim),2,probes,candidates,ef,alpha,beta,lambda);
                if !first { json.push(','); } first=false;
                write!(json,"{{\"normalize\":{normalize},\"query\":{query:?},\"probes\":{probes},\"candidates\":{candidates},\"ef\":{ef},\"lambda\":{},\"alpha\":{},\"beta\":{},\"ids\":{:?},\"scores\":{:?}}}",
                    lambda.map_or("null".into(),|x|x.to_string()),
                    alpha.map_or("null".into(),|x|x.to_string()), beta.map_or("null".into(),|x|x.to_string()),
                    hits.iter().map(|h|h.1).collect::<Vec<_>>(),hits.iter().map(|h|h.0).collect::<Vec<_>>()).unwrap();
              }
            }
        }
    }
    // Real upstream TAC allocation, with micro/small/active groups and nonzero spread.
    let mut groups = HashMap::new();
    let mut data = Vec::new();
    let mut ids = Vec::new();
    for (id,count,scale) in [(10usize,3usize,1f32),(20,150,1.),(30,300,1.),(40,400,2.)] {
        let mut indices = Vec::new();
        for i in 0..count {
            indices.push(ids.len()); ids.push(id);
            for d in 0..8 { data.push(f16::from_f32(((i*7+d*11)%23) as f32/16.*scale)); }
        }
        groups.insert(id,indices);
    }
    let allocation = tachiom::tac::allocate_centroids_damped_spread(&groups,&data,8,25,128,256,false);
    let mut allocation: Vec<_> = allocation.into_iter().collect(); allocation.sort();
    write!(json,"],\"allocation\":{:?},\"trained\":[", allocation.iter().map(|&(id,k)|vec![id,k]).collect::<Vec<_>>()).unwrap();
    // A real complete upstream build whose initialization is independent of RNG:
    // one TAC centroid per micro group, exactly 256 training rows per PQ subspace.
    let train: Vec<f16> = (0..256*8).map(|i| f16::from_f32(((i*17+i/8*13)%101) as f32/64.-0.75)).collect();
    let train_ids: Vec<usize> = (0..256).map(|i|i%4).collect();
    let doc_offsets: Vec<usize> = (0..=32).map(|i|i*8*8).collect();
    let train_query: Vec<f32> = train[8*8*7..8*8*7+3*8].iter().map(|v|v.to_f32()).collect();
    first = true;
    for normalize in [false,true] {
        for center in [false,true] {
            let dataset = vectorium::MultiVectorDataset::from_raw(train.clone().into_boxed_slice(),doc_offsets.clone().into_boxed_slice(),vectorium::PlainMultiVecQuantizer::new(8));
            let params = TachiomBuildParams { total_centroids:4, token_ids:train_ids.clone(), normalize, center_dataset:center,
                clustering:Clustering::Tac(TacParams { epochs:Some(3.), ..Default::default() }), pq_epochs:Some(3.), ..Default::default() };
            let index = Tachiom::<4>::build_index(dataset,&params);
            let hits = index.search(DenseMultiVectorView::new(&train_query,8),5,4,32,64,None,None,None);
            if !first { json.push(','); } first=false;
            write!(json,"{{\"normalize\":{normalize},\"center\":{center},\"query\":{train_query:?},\"ids\":{:?},\"scores\":{:?}}}",
                hits.iter().map(|h|h.1).collect::<Vec<_>>(), hits.iter().map(|h|h.0).collect::<Vec<_>>()).unwrap();
        }
    }
    json.push_str("],\"emeans_recipes\":[");
    first = true;
    for (n,k,d,epochs) in [(64usize,2usize,4usize,2f64),(1000,16,2,2.5),(1_000_000,4096,128,2.5),(100,4,8,0.25)] {
        let recipe = vectorium::EMeansParams::default().recipe(n,k,d,epochs);
        if !first { json.push(','); } first=false;
        write!(json,"{{\"n\":{n},\"k\":{k},\"dimension\":{d},\"epochs\":{epochs},\"batch_size\":{},\"alpha\":{},\"rows\":{:?},\"steps\":{},\"tau\":{}}}",
            recipe.batch_size,recipe.alpha0,recipe.epoch_rows,recipe.total_steps,recipe.unused_threshold).unwrap();
    }
    json.push_str("],\"emeans_clustering\":[");
    first = true;
    let clustered: Vec<f16> = (0..64).flat_map(|i| {
        let sign = if i%2==0 {-1f32} else {1f32};
        let noise = (i%8) as f32/128.;
        [sign*3.+noise,sign+noise,0.5+noise,-0.5+noise].map(f16::from_f32)
    }).collect();
    for cap in [None,Some(16usize)] {
        for epochs in [0.25,2.,2.5] {
            let result = tachiom::tac::TacBuilder::new().epochs(epochs).solver(tachiom::KMeansSolver::Emeans)
                .micro_threshold(2).small_threshold(128).max_sample_size(cap).build().train(&clustered,4,&vec![7;64],2);
            let mut centroids: Vec<_> = result.centroids.chunks_exact(4).map(|row|row.iter().map(|v|v.to_f32()).collect::<Vec<_>>()).collect();
            centroids.sort_by(|a,b|a[0].total_cmp(&b[0]));
            let canonical: Vec<_> = result.assignments.iter().map(|&c|usize::from(result.centroids[c as usize*4].to_f32()>0.)).collect();
            if !first { json.push(','); } first=false;
            write!(json,"{{\"epochs\":{epochs},\"cap\":{},\"centroids\":{:?},\"assignments\":{canonical:?}}}",
                cap.map_or("null".into(),|c|c.to_string()),centroids.concat()).unwrap();
        }
    }
    json.push_str("],\"sampled\":[");
    let mut random = 123456789u32;
    let mut sampled_vectors: Vec<f16> = Vec::new();
    for _ in 0..512 {
        let mut row = vec![0f32;8];
        for value in &mut row {
            random ^= random << 13; random ^= random >> 17; random ^= random << 5;
            *value = ((random>>8) as f32/16777216.)*2.-1.;
        }
        let norm = row.iter().map(|x|x*x).sum::<f32>().sqrt();
        sampled_vectors.extend(row.into_iter().map(|v|f16::from_f32(v/norm)));
    }
    first = true;
    for (solver,global,ann) in [(tachiom::KMeansSolver::Lloyd,false,false),(tachiom::KMeansSolver::Emeans,false,false),
        (tachiom::KMeansSolver::Lloyd,true,false),(tachiom::KMeansSolver::Emeans,true,false),
        (tachiom::KMeansSolver::Lloyd,true,true),(tachiom::KMeansSolver::Emeans,true,true)] {
        let dataset = vectorium::MultiVectorDataset::from_raw(sampled_vectors.clone().into_boxed_slice(),
            (0..=64).map(|i|i*64).collect::<Vec<_>>().into_boxed_slice(),vectorium::PlainMultiVecQuantizer::new(8));
        let clustering = if global { Clustering::Global(tachiom::kmeans::KMeansParams {epochs:Some(3.),solver,points_per_centroid:16,
            ann:if ann {kannolo::indexes::ivf::AnnAssignment::On} else {kannolo::indexes::ivf::AnnAssignment::Off},..Default::default()}) }
            else { Clustering::Tac(TacParams {epochs:Some(3.),solver,..Default::default()}) };
        // A single TAC type avoids upstream RandomState HashMap group-order entropy
        // in the stratified sampler while still running its actual sampling branch.
        let params = TachiomBuildParams { total_centroids:8,token_ids:vec![0;512],pq_sample_size:384,center_dataset:false,
            clustering,pq_solver:solver,pq_epochs:Some(3.),..Default::default() };
        let index = Tachiom::<4>::build_index(dataset,&params);
        if !first { json.push(','); } first=false;
        write!(json,"{{\"emeans\":{},\"global\":{global},\"ann\":{ann},\"queries\":[",solver==tachiom::KMeansSolver::Emeans).unwrap();
        for (i,doc) in [4usize,17,29,44,59].into_iter().enumerate() {
            let query: Vec<f32> = sampled_vectors[doc*64..doc*64+24].iter().map(|v|v.to_f32()).collect();
            let hits = index.search(DenseMultiVectorView::new(&query,8),5,8,64,64,None,None,None);
            if i>0 {json.push(',');}
            write!(json,"{{\"query\":{query:?},\"ids\":{:?},\"scores\":{:?}}}",
                hits.iter().map(|h|h.1).collect::<Vec<_>>(), hits.iter().map(|h|h.0).collect::<Vec<_>>()).unwrap();
        }
        json.push_str("]}");
    }
    write!(json,"],\"sampled_vectors\":{:?},\"routing\":[",sampled_vectors.iter().map(|v|v.to_f32()).collect::<Vec<_>>()).unwrap();
    write_routing_oracles(&mut json);
    json.push_str("],\"ivf_refile\":");
    write_ivf_refile_oracle(&mut json);
    json.push('}');
    std::fs::write(std::env::args().nth(1).expect("output path"),json).unwrap();
}

fn write_ivf_refile_oracle(json: &mut String) {
    use kannolo::indexes::ivf::{IvfCentroids,centroid_ivf_n_lists,CENTROID_IVF_N_PROBE};
    type Centroids = vectorium::ScalarDenseDataset<f32,f16,SquaredEuclideanDistance>;
    let original: Vec<f32> = (0..256).flat_map(|i| [(i/16) as f32,(i%16) as f32,((i*3)%11) as f32/16.,0.5]).collect();
    let moved: Vec<f32> = original.chunks_exact(4).rev().flatten().copied().collect();
    let dataset = |values:&[f32]| -> Centroids {
        vectorium::DenseDatasetGeneric::from_raw(values.iter().copied().map(f16::from_f32).collect::<Vec<_>>().into_boxed_slice(),256,vectorium::ScalarDenseQuantizer::new(4))
    };
    let queries: Vec<f32> = [0usize,17,99,128,200,255].iter().flat_map(|&i| {
        let row=&original[i*4..(i+1)*4];[row[0]+0.125,row[1],row[2],row[3]]
    }).collect();
    let mut index=Centroids::build_ivf(dataset(&original),centroid_ivf_n_lists(256),42);
    let params=Centroids::ivf_search_params(CENTROID_IVF_N_PROBE);
    let first:Vec<_>=queries.chunks_exact(4).map(|query|
        vectorium::core::index::Index::search(&index,DenseVectorView::new(query),1,&params)[0].vector).collect();
    index=Centroids::refile_ivf(index,dataset(&moved));
    let second:Vec<_>=queries.chunks_exact(4).map(|query|
        vectorium::core::index::Index::search(&index,DenseVectorView::new(query),1,&params)[0].vector).collect();
    write!(json,"{{\"original\":{original:?},\"moved\":{moved:?},\"queries\":{queries:?},\"ids_initial\":{first:?},\"ids_moved\":{second:?}}}").unwrap();
}

struct OracleGraph {
    links: Vec<Vec<u32>>,
    expanded: RefCell<Vec<usize>>,
}

impl GraphTrait for OracleGraph {
    fn neighbors<'a>(&'a self, u: usize, _: &'a mut Vec<u32>) -> &'a [u32] {
        self.expanded.borrow_mut().push(u);
        &self.links[u]
    }
    fn n_nodes(&self) -> usize { self.links.len() }
    fn n_edges(&self) -> usize { self.links.iter().map(Vec::len).sum() }
    fn max_degree(&self) -> usize { self.links.iter().map(Vec::len).max().unwrap_or(0) }
    fn get_space_usage_bytes(&self) -> usize { self.n_edges()*4 }
}

fn write_routing_oracles(json: &mut String) {
    let graphs = [
        ("discarded-before-bound-loosens",vec![10.,5.,0.125,-10.,8.,-20.,-15.],
            vec![vec![1,2,3,4],vec![5],vec![],vec![],vec![6],vec![],vec![]]),
        ("relaxed-tail-discovers-better",vec![-1.,-1.25,-0.75,-1.5],
            vec![vec![1,2],vec![],vec![3],vec![]]),
        ("force-expansion-until-k",vec![-10.,-9.,-8.,-20.],
            vec![vec![1],vec![2],vec![3],vec![]]),
        ("stable-equal-pool-insertion",vec![1.,0.,0.,-1.],
            vec![vec![1,2],vec![3],vec![],vec![]]),
        ("zero-bound-and-disconnected",vec![0.,0.5,-1.,-4.],
            vec![vec![1],vec![2],vec![],vec![]]),
    ];
    let mut first = true;
    for (name,distances,links) in graphs {
        let flat: Vec<f32> = distances.iter().flat_map(|&d| [-d,0.,0.,0.,0.,0.,0.,0.]).collect();
        let dataset = PlainDenseDataset::<f32,DotProduct>::from_raw(flat.into_boxed_slice(),distances.len(),PlainDenseQuantizer::new(8));
        let query = [1.,0.,0.,0.,0.,0.,0.,0.];
        let evaluator = dataset.encoder().query_evaluator(DenseVectorView::new(&query),&());
        for (k,ef) in [(1usize,1usize),(3,1),(3,2),(2,8)] {
            for lambda in [0.,0.25,0.5,1.,1.25,2.,5.] {
                let graph = OracleGraph {links:links.clone(),expanded:RefCell::new(Vec::new())};
                let hits = graph.beam_search(&dataset,ScoredItemGeneric {
                    distance:evaluator.compute_distance(dataset.get(0)),vector:0
                },&evaluator,k,ef,lambda);
                if !first {json.push(',');} first=false;
                write!(json,"{{\"name\":{name:?},\"distances\":{distances:?},\"links\":{links:?},\"k\":{k},\"ef\":{ef},\"lambda\":{lambda},\"ids\":{:?},\"expanded\":{:?}}}",
                    hits.iter().map(|h|h.vector).collect::<Vec<_>>(),graph.expanded.borrow()).unwrap();
            }
        }
    }
}
