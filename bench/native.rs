use half::f16;
use std::fmt::Write;
use std::time::Instant;
use tachiom::graph::Graph;
use tachiom::hnsw::{HNSW,HNSWBuildConfiguration};
use tachiom::tachiom::{Tachiom,TachiomBuildParams,Clustering};
use vectorium::{Dataset,DenseMultiVectorView,DotProduct,MultiVecTwoLevelProductQuantizer,
    MultiVectorDatasetGrowable,PlainDenseDataset,PlainDenseQuantizer,SquaredEuclideanDistance};

struct Input {dim:usize,lengths:Vec<usize>,coarse_count:usize,query_count:usize,query_tokens:usize,
    vectors:Vec<f32>,coarse:Vec<f32>,assignments:Vec<usize>,pq:Vec<f32>,queries:Vec<f32>}
fn read_u32(bytes:&[u8],pos:&mut usize)->usize {
    let value=u32::from_le_bytes(bytes[*pos..*pos+4].try_into().unwrap()) as usize; *pos+=4;value
}
fn floats(bytes:&[u8],pos:&mut usize,n:usize)->Vec<f32> {
    (0..n).map(|_|{let x=f32::from_le_bytes(bytes[*pos..*pos+4].try_into().unwrap());*pos+=4;x}).collect()
}
fn read_input(path:&str)->Input {
    let b=std::fs::read(path).unwrap();let mut p=0;assert_eq!(read_u32(&b,&mut p),0x31425454);
    let dim=read_u32(&b,&mut p);let docs=read_u32(&b,&mut p);let coarse_count=read_u32(&b,&mut p);
    let query_count=read_u32(&b,&mut p);let query_tokens=read_u32(&b,&mut p);
    let lengths:Vec<_>=(0..docs).map(|_|read_u32(&b,&mut p)).collect();let n:usize=lengths.iter().sum();
    let vectors=floats(&b,&mut p,n*dim);let coarse=floats(&b,&mut p,coarse_count*dim);
    let assignments=(0..n).map(|_|read_u32(&b,&mut p)).collect();let pq=floats(&b,&mut p,256*dim);
    let queries=floats(&b,&mut p,query_count*query_tokens*dim);assert_eq!(p,b.len());
    Input{dim,lengths,coarse_count,query_count,query_tokens,vectors,coarse,assignments,pq,queries}
}
fn build(a:&Input,mode:&str)->Tachiom<4> {
    let d=a.dim;let cfg=HNSWBuildConfiguration::default().with_num_neighbors(32).with_ef_construction(200);
    let input:Vec<_>=a.vectors.iter().copied().map(f16::from_f32).collect();
    if mode!="pretrained" {
        let mut offsets=vec![0usize];for &len in &a.lengths {offsets.push(offsets.last().unwrap()+len*d);}
        let dataset=vectorium::MultiVectorDataset::from_raw(input.into_boxed_slice(),offsets.into_boxed_slice(),vectorium::PlainMultiVecQuantizer::new(d));
        let params=TachiomBuildParams{total_centroids:a.coarse_count,center_dataset:false,pq_sample_size:1024,pq_seed:Some(42),pq_epochs:Some(3.),
            clustering:Clustering::Global(tachiom::kmeans::KMeansParams{epochs:Some(3.),seed:42,
                ann:if mode=="trained-ann" {kannolo::indexes::ivf::AnnAssignment::On}else{kannolo::indexes::ivf::AnnAssignment::Off},..Default::default()}),
            hnsw_params:cfg,..Default::default()};
        return Tachiom::build_index(dataset,&params);
    }
    let quantizer=MultiVecTwoLevelProductQuantizer::<4,f16>::from_pretrained(d,
        PlainDenseDataset::<f32,SquaredEuclideanDistance>::from_raw(a.coarse.clone().into_boxed_slice(),a.coarse_count,PlainDenseQuantizer::new(d)),
        (0..4).map(|m|PlainDenseDataset::from_raw(a.pq[m*256*d/4..(m+1)*256*d/4].to_vec().into_boxed_slice(),256,PlainDenseQuantizer::new(d/4))).collect(),false);
    let docs=MultiVectorDatasetGrowable::new(quantizer);let mut encoded=Vec::new();let mut offsets=vec![0usize];let mut start=0;
    for &len in &a.lengths {
        docs.encoder().push_encoded_with_ids(DenseMultiVectorView::new(&input[start*d..(start+len)*d],d),
            &a.assignments[start..start+len].iter().map(|&x|x as u32).collect::<Vec<_>>(),&mut encoded);
        start+=len;offsets.push(encoded.len());
    }
    let dataset=vectorium::MultiVectorDataset::from_raw(encoded.into_boxed_slice(),offsets.into_boxed_slice(),docs.encoder().clone());
    let centroids=PlainDenseDataset::<f16,DotProduct>::from_raw(a.coarse.iter().copied().map(f16::from_f32).collect::<Vec<_>>().into_boxed_slice(),a.coarse_count,PlainDenseQuantizer::new(d));
    Tachiom::from_parts(HNSW::<_,Graph>::build_index(centroids,&cfg),&a.assignments,dataset)
}
fn search(a:&Input,index:&Tachiom<4>,q:usize)->Vec<(f32,u32)> {
    let n=a.query_tokens*a.dim;
    index.search(DenseMultiVectorView::new(&a.queries[q*n..(q+1)*n],a.dim),10,20.min(a.coarse_count),256.min(a.lengths.len()),64,None,None,Some(0.1))
}
fn main() {
    assert_eq!(rayon::current_num_threads(),1,"Set RAYON_NUM_THREADS=1");
    let args:Vec<_>=std::env::args().collect();let a=read_input(&args[1]);
    let mut json=format!("{{\"runtime\":\"Rust 1.100.0 native CPU release\",\"training_workers\":{},\"modes\":[",rayon::current_num_threads());
    for (i,mode) in ["pretrained","trained-flat","trained-ann"].iter().enumerate() {
        let warm=build(&a,mode);for _ in 0..3 {for q in 0..a.query_count {std::hint::black_box(search(&a,&warm,q));}}drop(warm);
        let mut build_ms=Vec::new();let mut index=None;
        for _ in 0..3 {drop(index.take());let t=Instant::now();let built=build(&a,mode);build_ms.push(t.elapsed().as_secs_f64()*1000.);index=Some(built);}
        let index=index.unwrap();for q in 0..a.query_count {std::hint::black_box(search(&a,&index,q));}
        let mut query_us=Vec::new();let mut ids=Vec::new();let mut scores=Vec::new();
        for repeat in 0..5 {for q in 0..a.query_count {
            let t=Instant::now();let hits=search(&a,&index,q);query_us.push(t.elapsed().as_secs_f64()*1_000_000.);
            if repeat==0 {ids.push(hits.iter().map(|h|h.1).collect::<Vec<_>>());scores.push(hits.iter().map(|h|h.0).collect::<Vec<_>>());}
            std::hint::black_box(hits);
        }}
        let mut saved=Vec::new();index.write_to(&mut saved).unwrap();let mut load_ms=Vec::new();
        for _ in 0..3 {let t=Instant::now();let loaded=Tachiom::<4>::read_from(std::io::Cursor::new(&saved),saved.len() as u64).unwrap();load_ms.push(t.elapsed().as_secs_f64()*1000.);drop(loaded);}
        if i>0 {json.push(',');}
        write!(json,"{{\"mode\":{mode:?},\"build_ms\":{build_ms:?},\"load_ms\":{load_ms:?},\"query_us\":{query_us:?},\"index_bytes\":{},\"ids\":{ids:?},\"scores\":{scores:?}}}",saved.len()).unwrap();
    }
    json.push_str("]}");std::fs::write(&args[2],json).unwrap();
}
