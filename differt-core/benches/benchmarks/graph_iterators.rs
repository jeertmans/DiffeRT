use criterion::{BatchSize, Criterion, Throughput, black_box, criterion_group};
use differt_core::geometry::graph::{PathsIterator, complete::CompleteGraph, directed::DiGraph};

const NUM_NODES: usize = 1000;
const DIRECT_PATH: bool = true;
const DEPTH: usize = 5;
const INCLUDE_FROM_AND_TO: bool = false;

fn complete_graph_all_paths(c: &mut Criterion) {
    let mut group = c.benchmark_group("complete_graph_all_paths");
    group.throughput(Throughput::Elements(1));
    let graph = CompleteGraph::new(NUM_NODES);
    let from = NUM_NODES;
    let to = from + 1;

    let mut iter = graph
        .all_paths(from, to, DEPTH, INCLUDE_FROM_AND_TO)
        .cycle();

    group.bench_function("iter", |b| b.iter(|| black_box(iter.next())));

    group.finish();
}

fn complete_graph_all_paths_array_chunks(c: &mut Criterion) {
    let mut group = c.benchmark_group("complete_graph_all_paths_array_chunks");
    let graph = CompleteGraph::new(NUM_NODES);
    let from = NUM_NODES;
    let to = from + 1;

    for chunk_size in [1, 10, 100, 1000] {
        group.throughput(Throughput::Elements(chunk_size as u64));
        let mut iter = graph
            .all_paths_array_chunks(from, to, DEPTH, INCLUDE_FROM_AND_TO, chunk_size)
            .cycle();

        group.bench_function(format!("{chunk_size}"), |b| {
            b.iter(|| black_box(iter.next()))
        });
    }

    group.finish()
}

fn di_graph_from_complete_graph_all_paths(c: &mut Criterion) {
    let mut group = c.benchmark_group("di_graph_from_complete_graph_all_paths");
    group.throughput(Throughput::Elements(1));
    let mut graph: DiGraph = CompleteGraph::new(NUM_NODES).into();
    let (from, to) = graph.insert_from_and_to_nodes(DIRECT_PATH, None, None);

    let mut iter = graph
        .all_paths(from, to, DEPTH, INCLUDE_FROM_AND_TO)
        .cycle();

    group.bench_function("iter", |b| b.iter(|| black_box(iter.next())));

    group.finish();
}

fn di_graph_from_complete_graph_all_paths_array_chunks(c: &mut Criterion) {
    let mut group = c.benchmark_group("di_graph_from_complete_graph_all_paths_array_chunks");
    let mut graph: DiGraph = CompleteGraph::new(NUM_NODES).into();
    let (from, to) = graph.insert_from_and_to_nodes(DIRECT_PATH, None, None);

    for chunk_size in [1, 10, 100, 1000] {
        group.throughput(Throughput::Elements(chunk_size as u64));
        let mut iter = graph
            .all_paths_array_chunks(from, to, DEPTH, INCLUDE_FROM_AND_TO, chunk_size)
            .cycle();

        group.bench_function(format!("{chunk_size}"), |b| {
            b.iter(|| black_box(iter.next()))
        });
    }

    group.finish()
}

fn graph_collect_and_construction(c: &mut Criterion) {
    let mut group = c.benchmark_group("graph_collect_and_construction");

    group.bench_function("complete_collect_array_n50_d4", |b| {
        let g = CompleteGraph::new(50);
        b.iter(|| {
            black_box(g.all_paths(50, 51, 4, false).collect_array());
        })
    });

    group.bench_function("digraph_collect_array_n50_d4", |b| {
        let mut g: DiGraph = CompleteGraph::new(50).into();
        let (from, to) = g.insert_from_and_to_nodes(false, None, None);
        b.iter(|| {
            black_box(g.all_paths(from, to, 4, false).collect_array());
        })
    });

    group.bench_function("digraph_from_complete_n500", |b| {
        b.iter(|| black_box(DiGraph::from(CompleteGraph::new(500))))
    });

    group.bench_function("digraph_filter_by_mask_n500_fast_false", |b| {
        let base = DiGraph::from(CompleteGraph::new(500));
        let mask: Vec<bool> = (0..500).map(|i| i % 5 == 0).collect();
        b.iter_batched(
            || base.clone(),
            |mut g| {
                g.filter_by_mask_slice(&mask, false).unwrap();
                black_box(g);
            },
            BatchSize::SmallInput,
        )
    });

    group.finish();
}

criterion_group!(
    benches,
    complete_graph_all_paths,
    complete_graph_all_paths_array_chunks,
    di_graph_from_complete_graph_all_paths,
    di_graph_from_complete_graph_all_paths_array_chunks,
    graph_collect_and_construction
);
