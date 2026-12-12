# Third-party notices

Tachiom.Net is an unofficial derivative of TACHIOM by Silvio Martinico, Franco
Maria Nardini, Cosimo Rulli and Rossano Venturini, under the MIT license reproduced
in LICENSE.

* TACHIOM: https://github.com/tusKANNy/tachiom/tree/61e52e13a4545b003eed02886b38bf58bdfd422b
  — `src/tac/{mod,strategies}.rs`, `src/tachiom.rs`: token grouping, damped-spread
  allocation, inverted postings, coarse scoring and alpha/beta candidate handling.
* vectorium v0.12.0: https://github.com/TusKANNy/vectorium/tree/1ac1b82e877369a2910b8e638e5b1884d8a3ef0e
  — `src/encoders/multivec_two_level_pq.rs`, `src/encoders/pq.rs`,
  `src/clustering/{kmeans,lloyd,emeans}.rs`: coarse+residual PQ, residual norms,
  ADC MaxSim, Lloyd and e-means training. See its separate MIT notice below.
  The e-means implementation includes portions originally from FAISS
  `contrib/e_means` (Copyright (c) Meta Platforms, Inc. and affiliates, MIT),
  implementing Bessa et al., https://arxiv.org/abs/2611.09501.
* rand 0.8.6, rand_core 0.6.4 and rand_chacha 0.3.1 (MIT option of MIT/Apache-2.0):
  https://github.com/rust-random/rand and https://github.com/rust-random/rand/tree/0.8.6
  — seed expansion, ChaCha12 training PRNG, integer sampling and slice sampling.
* kANNolo v0.19.0 (MIT): https://github.com/TusKANNy/kannolo/tree/8757ca3a0b9f739c993629f1c3849d15388144fa
  — `src/graph/graph.rs`: best-cap pool, ef-th relative eligibility, relaxed-tail
  retention and cancellation, forced expansion and final truncation. These are
  expressed through Hnsw.Net's stop-condition lifecycle, not a copied graph router.
  `src/indexes/ivf.rs` supplies global ANN assignment selection, centroid-IVF
  sizing, coarse training, probing and re-filing semantics. TACHIOM's pinned
  `src/kmeans.rs` selects epoch-rebuilt HNSW for Lloyd, re-filed IVF for e-means,
  and HNSW for the final full-corpus assignment. Vectorium's
  `src/clustering/index_assign.rs` defines per-update index refresh behavior.

Runtime dependencies Hnsw.Net and System.Numerics.Tensors are distributed under
their respective MIT licenses; their NuGet packages carry their own notices.
No upstream model checkpoints or datasets are redistributed.

## MIT notices (vectorium, kANNolo and training RNG)

MIT License

Copyright (c) 2026 Rossano Venturini
Copyright (c) 2025 Silvio Martinico
Copyright (c) Meta Platforms, Inc. and affiliates.
Copyright 2018 Developers of the Rand project
Copyright (c) 2014 The Rust Project Developers

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
