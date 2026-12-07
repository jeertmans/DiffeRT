use std::{borrow::Cow, sync::Arc};

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2,
    ndarray::{Array2, ArrayView1, ArrayView2, Axis, parallel::prelude::*},
};
use pyo3::{
    exceptions::{PyIndexError, PyOverflowError, PyValueError},
    prelude::*,
    types::PyType,
};

/// NodeId type.
pub type NodeId = usize;

/// An iterator over paths that have constant depth.
pub trait PathsIterator: Iterator<Item = Vec<NodeId>> {
    /// Hint about the actual path depth.
    ///
    /// If not specified, the first path is used to
    /// determine the depth. This is useful if
    /// one needs to have the second axis of
    /// the array be equal to `depth()`, even
    /// in the event of an empty iterator.
    #[inline]
    fn depth(&self) -> Option<usize> {
        None
    }

    /// Write the next path directly into `buf` without allocating a per-path `Vec`.
    ///
    /// Returns `true` if a path was written, or `false` if the iterator is exhausted.
    #[inline]
    fn write_next_path(&mut self, buf: &mut Vec<NodeId>) -> bool {
        match self.next() {
            Some(path) => {
                buf.extend_from_slice(path.as_ref());
                true
            },
            None => false,
        }
    }

    /// Collect all paths into a 2D array.
    ///
    /// # Panicking
    ///
    /// If not all paths have the same depth.
    ///
    /// If it cannot allocate enough memory.
    #[inline]
    fn collect_array(&mut self) -> Array2<NodeId> {
        let mut flat_vec = Vec::new();
        let mut num_paths = 0;
        let depth = match self.depth() {
            Some(depth) => {
                let (lower, _) = self.size_hint();
                if lower > 0 && depth > 0 {
                    flat_vec.reserve(lower.saturating_mul(depth));
                }
                depth
            },
            None => {
                match self.next() {
                    Some(path) => {
                        num_paths += 1;
                        let depth = path.len();
                        let (lower, _) = self.size_hint();
                        flat_vec.reserve((lower + 1).saturating_mul(depth));
                        flat_vec.extend_from_slice(path.as_ref());
                        depth // Depth from first path
                    },
                    None => return Array2::default((0, 0)), // No path, returning
                }
            },
        };

        while self.write_next_path(&mut flat_vec) {
            num_paths += 1;
        }
        Array2::from_shape_vec((num_paths, depth), flat_vec).unwrap()
    }

    fn into_array_chunks_iter(self, chunk_size: usize) -> PathsChunksIter<Self>
    where
        Self: Sized,
    {
        PathsChunksIter {
            iter: self.into_iter(),
            chunk_size,
        }
    }
}

/// Iterator that collects consecutive
/// paths into array chunks.
#[derive(Clone, Debug)]
pub struct PathsChunksIter<I> {
    iter: I,
    chunk_size: usize,
}

impl<I> Iterator for PathsChunksIter<I>
where
    I: PathsIterator,
{
    type Item = Array2<NodeId>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.chunk_size == 0 {
            return None;
        }

        let mut buf = Vec::new();
        if let Some(depth) = self.iter.depth() {
            let (lower, _) = self.iter.size_hint();
            if lower > 0 && depth > 0 {
                buf.reserve(self.chunk_size.min(lower).saturating_mul(depth));
            }
            if !self.iter.write_next_path(&mut buf) {
                return None;
            }
            if lower == 0 && depth > 0 && self.chunk_size > 1 {
                let target = match self.iter.size_hint().1 {
                    Some(upper) => (self.chunk_size - 1).min(upper),
                    None => self.chunk_size - 1,
                };
                buf.reserve(target.saturating_mul(depth));
            }
            let mut num_paths = 1;
            for _ in 1..self.chunk_size {
                if self.iter.write_next_path(&mut buf) {
                    num_paths += 1;
                } else {
                    break;
                }
            }
            Some(Array2::from_shape_vec((num_paths, depth), buf).unwrap())
        } else {
            if !self.iter.write_next_path(&mut buf) {
                return None;
            }
            let depth = buf.len();
            if depth > 0 && self.chunk_size > 1 {
                let target = match self.iter.size_hint().1 {
                    Some(upper) => (self.chunk_size - 1).min(upper),
                    None => self.chunk_size - 1,
                };
                buf.reserve(target.saturating_mul(depth));
            }
            let mut num_paths = 1;
            for _ in 1..self.chunk_size {
                if self.iter.write_next_path(&mut buf) {
                    num_paths += 1;
                } else {
                    break;
                }
            }
            Some(Array2::from_shape_vec((num_paths, depth), buf).unwrap())
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        if self.chunk_size == 0 {
            return (0, Some(0));
        }

        let (lower, maybe_upper) = self.iter.size_hint();

        (
            lower.div_ceil(self.chunk_size),
            maybe_upper.map(|upper| upper.div_ceil(self.chunk_size)),
        )
    }

    #[inline]
    fn count(self) -> usize {
        if self.chunk_size == 0 {
            return 0;
        }
        self.iter.count().div_ceil(self.chunk_size)
    }
}

pub mod complete {
    use super::*;

    /// A complete graph, i.e.,
    /// a simple undirected graph in which every pair of
    /// distinct nodes is connected by a unique edge.
    ///
    /// Args:
    ///     num_nodes (int): The number of nodes.
    #[pyclass]
    #[derive(Clone, Debug)]
    pub struct CompleteGraph {
        #[pyo3(get)]
        /// The number of nodes.
        pub(crate) num_nodes: usize,
    }

    impl CompleteGraph {
        #[inline]
        pub fn all_paths_array_chunks(
            &self,
            from_: NodeId,
            to: NodeId,
            depth: usize,
            include_from_and_to: bool,
            chunk_size: usize,
        ) -> AllPathsFromCompleteGraphChunksIter {
            assert!(chunk_size > 0, "'chunk_size' must be strictly positive");
            AllPathsFromCompleteGraphChunksIter {
                iter: AllPathsFromCompleteGraphIter::new(
                    self.clone(),
                    from_,
                    to,
                    depth,
                    include_from_and_to,
                )
                .into_array_chunks_iter(chunk_size),
            }
        }
    }

    #[cfg(not(tarpaulin_include))]
    #[pymethods]
    impl CompleteGraph {
        #[new]
        #[inline]
        pub fn new(num_nodes: usize) -> CompleteGraph {
            Self { num_nodes }
        }

        /// Return an iterator over all paths of length ``depth``
        /// from node ``from_`` to node ``to``.
        ///
        /// .. note::
        ///
        ///     Unlike for :class:`DiGraph`'s iterators, ``from_`` and
        ///     ``to`` nodes do not need to be part of the graph
        ///     (i.e., ``node_id >= num_nodes``).
        ///     This is especially useful to generate all
        ///     paths from ``from_`` to ``to``, where ``from_`` and
        ///     ``to`` will only ever appear in the first and last
        ///     position, respectively.
        ///
        ///     Therefore, those iterators are equivalents:
        ///
        ///     >>> from differt_core.geometry import CompleteGraph, DiGraph
        ///     >>>
        ///     >>> num_nodes, depth = 100, 5
        ///     >>> complete_graph = CompleteGraph(num_nodes)
        ///     >>> di_graph = DiGraph.from_complete_graph(complete_graph)
        ///     >>> from_, to = (
        ///     ...     di_graph.insert_from_and_to_nodes(
        ///     ...         direct_path=True
        ///     ...     )
        ///     ... )
        ///     >>>
        ///     >>> iter1 = complete_graph.all_paths(from_, to, depth)
        ///     >>> iter2 = di_graph.all_paths(from_, to, depth)
        ///     >>> assert(
        ///     ...     all(
        ///     ...         np.array_equal(p1, p2)
        ///     ...         for p1, p2 in zip(iter1, iter2)
        ///     ...     )
        ///     ... )
        ///
        ///     This note also applies to :meth:`all_paths_array` and
        ///     :meth:`all_paths_array_chunks`.
        ///
        /// Args:
        ///     from\_ (int): The node index to find the paths from.
        ///     to (int): The node index to find the paths to.
        ///     depth (int): The number of nodes to include in each path.
        ///     include_from_and_to (bool): Whether to include or not ``from_``
        ///         and ``to`` nodes in the output paths. If set to
        ///         :data:`False`, the output paths will include
        ///         ``depth - 2`` nodes.
        ///
        /// Returns:
        ///     AllPathsFromCompleteGraphIter: An iterator over all paths.
        #[pyo3(signature = (from_, to, depth, *, include_from_and_to = true))]
        #[pyo3(text_signature = "(self, from_, to, depth, *, include_from_and_to = True)")]
        pub fn all_paths(
            &self,
            from_: NodeId,
            to: NodeId,
            depth: usize,
            include_from_and_to: bool,
        ) -> AllPathsFromCompleteGraphIter {
            AllPathsFromCompleteGraphIter::new(self.clone(), from_, to, depth, include_from_and_to)
        }

        /// Return an array of all paths of length ``depth``
        /// from node ``from_`` to node ``to``.
        ///
        /// Args:
        ///     from\_ (int): The node index to find the paths from.
        ///     to (int): The node index to find the paths to.
        ///     depth (int): The number of nodes to include in each path.
        ///     include_from_and_to (bool): Whether to include or not ``from_``
        ///         and ``to`` nodes in the output paths. If set to
        ///         :data:`False`, the output paths will include
        ///         ``depth - 2`` nodes.
        ///
        /// Returns:
        ///     ``UInt[ndarray, "num_paths path_depth"]``:
        ///         An array of all paths.
        #[pyo3(signature = (from_, to, depth, *, include_from_and_to = true))]
        #[pyo3(text_signature = "(self, from_, to, depth, *, include_from_and_to = True)")]
        fn all_paths_array<'py>(
            &self,
            py: Python<'py>,
            from_: NodeId,
            to: NodeId,
            depth: usize,
            include_from_and_to: bool,
        ) -> Bound<'py, PyArray2<NodeId>> {
            let graph = self.clone();
            let array = py.allow_threads(move || {
                AllPathsFromCompleteGraphIter::new(graph, from_, to, depth, include_from_and_to)
                    .collect_array()
            });
            array.into_pyarray(py)
        }

        /// Return an iterator over all paths of length ``depth``
        /// from node ``from_`` to node ``to``, grouped in chunks of
        /// size of max. ``chunk_size``.
        ///
        /// Args:
        ///     from\_ (int): The node index to find the paths from.
        ///     to (int): The node index to find the paths to.
        ///     depth (int): The number of nodes to include in each path.
        ///     include_from_and_to (bool): Whether to include or not ``from_``
        ///         and ``to`` nodes in the output paths. If set to
        ///         :data:`False`, the output paths will include
        ///         ``depth - 2`` nodes.
        ///     chunk_size (int): The size of each chunk.
        ///
        /// Returns:
        ///     AllPathsFromCompleteGraphChunksIter:
        ///         An iterator over all paths, as array chunks.
        ///
        /// Raises:
        ///     ValueError: If ``chunk_size`` is not strictly positive.
        #[pyo3(name = "all_paths_array_chunks")]
        #[pyo3(signature = (from_, to, depth, *, include_from_and_to = true, chunk_size = 1000))]
        #[pyo3(
            text_signature = "(self, from_, to, depth, *, include_from_and_to = True, chunk_size \
                              = 1000)"
        )]
        fn py_all_paths_array_chunks(
            &self,
            from_: NodeId,
            to: NodeId,
            depth: usize,
            include_from_and_to: bool,
            chunk_size: usize,
        ) -> PyResult<AllPathsFromCompleteGraphChunksIter> {
            if chunk_size == 0 {
                return Err(PyValueError::new_err(
                    "'chunk_size' must be strictly positive",
                ));
            }
            Ok(self.all_paths_array_chunks(from_, to, depth, include_from_and_to, chunk_size))
        }
    }

    /// An iterator over all paths in a complete graph.
    ///
    /// Note:
    ///     Even though this iterator is generally sized, this is not true
    ///     when its length is so large that overflow occurred when computing
    ///     its theoretical length. A warning will be emitted in such cases,
    ///     and the length will be set to the maximal representable value.
    #[pyclass]
    #[derive(Clone, Debug)]
    pub struct AllPathsFromCompleteGraphIter {
        graph: CompleteGraph,
        to: NodeId,
        depth: usize,
        include_from_and_to: bool,
        visited: Vec<NodeId>,
        paths_count: usize,
        paths_total_count: usize,
        overflowed: bool,
    }

    impl AllPathsFromCompleteGraphIter {
        #[inline]
        pub fn new(
            graph: CompleteGraph,
            from: NodeId,
            to: NodeId,
            depth: usize,
            include_from_and_to: bool,
        ) -> Self {
            use std::cmp::Ordering::*;

            let mut visited = Vec::with_capacity(depth);
            let paths_count = 0;
            let mut overflowed = false;

            let paths_total_count = match depth.cmp(&2) {
                Less => 0,
                Equal if from == to => 0,
                Equal => 1,
                Greater => {
                    let num_nodes = graph.num_nodes;
                    let exact: Option<usize> = match num_nodes {
                        0 => Some(0),
                        1 => Some(usize::from(depth == 3 && from != 0 && to != 0)),
                        _ => {
                            let from_in_graph = from < num_nodes;
                            let to_in_graph = to < num_nodes;
                            let n = num_nodes as u128;
                            let nm1 = (num_nodes - 1) as u128;
                            let k = u32::try_from(depth - 2).ok();

                            match (from_in_graph, to_in_graph) {
                                (true, true) => {
                                    // This solution was obtained thanks to user @ronno, see:
                                    // https://math.stackexchange.com/a/4874894/1297520.
                                    if from != to {
                                        let k1 = u32::try_from(depth - 1).ok();
                                        k1.and_then(|exp| {
                                            nm1.checked_pow(exp).and_then(|p| {
                                                if exp % 2 == 0 {
                                                    p.checked_sub(1)
                                                } else {
                                                    p.checked_add(1)
                                                }
                                            })
                                        })
                                        .map(|num| num / n)
                                        .and_then(|v| usize::try_from(v).ok())
                                    } else {
                                        k.and_then(|exp| {
                                            nm1.checked_pow(exp).and_then(|p| {
                                                if exp % 2 == 0 {
                                                    p.checked_sub(1)
                                                } else {
                                                    p.checked_add(1)
                                                }
                                            })
                                        })
                                        .and_then(|num| (num / n).checked_mul(nm1))
                                        .and_then(|v| usize::try_from(v).ok())
                                    }
                                },
                                (false, false) => {
                                    // (num_nodes) * (num_nodes - 1)^(num_intermediate_nodes - 1)
                                    k.and_then(|exp| nm1.checked_pow(exp - 1))
                                        .and_then(|p| n.checked_mul(p))
                                        .and_then(|v| usize::try_from(v).ok())
                                },
                                _ => {
                                    // (num_nodes - 1)^num_intermediate_nodes
                                    k.and_then(|exp| nm1.checked_pow(exp))
                                        .and_then(|v| usize::try_from(v).ok())
                                },
                            }
                        },
                    };

                    exact.unwrap_or_else(|| {
                        overflowed = true;
                        log::warn!(
                            "OverflowError: overflow occurred when computing the total number of \
                             paths, defaulting to maximum value {}.",
                            usize::MAX
                        );
                        usize::MAX
                    })
                },
            };

            if paths_total_count > 0 {
                // Avoid visiting any node if no path exists
                visited.push(from);
            }

            Self {
                graph,
                to,
                depth,
                include_from_and_to,
                visited,
                paths_count,
                paths_total_count,
                overflowed,
            }
        }

        /// Advance to the next valid path, optionally writing it to `buf`.
        #[inline]
        fn advance(&mut self, mut buf: Option<&mut Vec<NodeId>>) -> bool {
            while !self.visited.is_empty() {
                let prev_depth = self.visited.len(); // Can't be 0
                let prev_node_id = self.visited[prev_depth - 1];

                // Is it the last node we should add?
                if prev_depth + 1 >= self.depth {
                    let found = prev_node_id != self.to;
                    if found {
                        if let Some(out) = buf.as_deref_mut() {
                            if self.include_from_and_to {
                                out.extend_from_slice(&self.visited);
                                out.push(self.to);
                            } else {
                                out.extend_from_slice(&self.visited[1..]);
                            }
                        }
                        self.paths_count = self.paths_count.saturating_add(1);
                    }

                    // Update visited nodes
                    let mut index = prev_depth - 1;
                    loop {
                        if index == 0 {
                            self.visited.pop();
                            return found;
                        }

                        let mut next_node = self.visited[index] + 1;
                        if next_node == self.visited[index - 1] {
                            next_node += 1;
                        }

                        if next_node < self.graph.num_nodes {
                            self.visited[index] = next_node;
                            break;
                        } else {
                            self.visited.pop();
                            index -= 1;
                        }
                    }

                    if found {
                        return true;
                    }
                } else {
                    // Otherwise, we should visit one more node
                    let next_node_id = usize::from(prev_node_id == 0);
                    self.visited.push(next_node_id);
                }
            }
            false
        }
    }

    impl Iterator for AllPathsFromCompleteGraphIter {
        type Item = Vec<NodeId>;

        #[inline]
        fn next(&mut self) -> Option<Self::Item> {
            let cap = if self.include_from_and_to {
                self.depth
            } else {
                self.depth.saturating_sub(2)
            };
            let mut path = Vec::with_capacity(cap);
            if self.advance(Some(&mut path)) {
                Some(path)
            } else {
                None
            }
        }

        #[inline]
        fn size_hint(&self) -> (usize, Option<usize>) {
            if self.visited.is_empty() {
                return (0, Some(0));
            }
            let size = self.paths_total_count.saturating_sub(self.paths_count);

            (size, Some(size))
        }

        #[inline]
        fn count(mut self) -> usize {
            if self.visited.is_empty() {
                return 0;
            }
            if !self.overflowed {
                let remaining = self.paths_total_count.saturating_sub(self.paths_count);
                self.visited.clear();
                self.paths_count = self.paths_total_count;
                return remaining;
            }
            let mut n = 0usize;
            while self.advance(None) {
                n += 1;
            }
            n
        }
    }

    impl ExactSizeIterator for AllPathsFromCompleteGraphIter {}

    impl PathsIterator for AllPathsFromCompleteGraphIter {
        #[inline]
        fn depth(&self) -> Option<usize> {
            if self.include_from_and_to {
                Some(self.depth)
            } else {
                Some(self.depth.saturating_sub(2))
            }
        }

        #[inline]
        fn write_next_path(&mut self, buf: &mut Vec<NodeId>) -> bool {
            self.advance(Some(buf))
        }
    }

    #[cfg(not(tarpaulin_include))]
    #[pymethods]
    impl AllPathsFromCompleteGraphIter {
        fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
            slf
        }

        fn __next__<'py>(
            mut slf: PyRefMut<'py, Self>,
            py: Python<'py>,
        ) -> Option<Bound<'py, PyArray1<NodeId>>> {
            slf.next().map(|path| PyArray1::from_vec(py, path))
        }

        fn __len__(&self) -> PyResult<usize> {
            let len = self.len();
            if len > isize::MAX as usize {
                return Err(PyOverflowError::new_err(
                    "Iterator length exceeds maximum Python sequence size",
                ));
            }
            Ok(len)
        }

        /// Count the number of elements in this iterator by consuming it.
        ///
        /// This is much faster that counting the number of elements using Python
        /// code.
        ///
        /// Returns:
        ///     int: The number of elements that this iterator contains.
        ///
        /// Warning:
        ///     This iterator provides :func:`len`, which returns the current
        ///     remaining length of this iterator, without consuming it, and will
        ///     also be faster as it does not need to perform any iteration.
        #[pyo3(name = "count")]
        fn py_count(&mut self, py: Python<'_>) -> usize {
            py.allow_threads(|| {
                if self.visited.is_empty() {
                    return 0;
                }
                if !self.overflowed {
                    let remaining = self.paths_total_count.saturating_sub(self.paths_count);
                    self.visited.clear();
                    self.paths_count = self.paths_total_count;
                    return remaining;
                }
                let mut n = 0usize;
                while self.advance(None) {
                    n += 1;
                }
                n
            })
        }
    }

    /// An iterator over all paths in a complete graph,
    /// as array chunks.
    #[pyclass]
    #[derive(Clone, Debug)]
    pub struct AllPathsFromCompleteGraphChunksIter {
        iter: PathsChunksIter<AllPathsFromCompleteGraphIter>,
    }

    impl Iterator for AllPathsFromCompleteGraphChunksIter {
        type Item = Array2<NodeId>;

        #[inline]
        fn next(&mut self) -> Option<Self::Item> {
            self.iter.next()
        }

        #[inline]
        fn size_hint(&self) -> (usize, Option<usize>) {
            self.iter.size_hint()
        }

        #[inline]
        fn count(self) -> usize {
            self.iter.count()
        }
    }

    impl ExactSizeIterator for AllPathsFromCompleteGraphChunksIter {}

    #[cfg(not(tarpaulin_include))]
    #[pymethods]
    impl AllPathsFromCompleteGraphChunksIter {
        fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
            slf
        }

        fn __next__<'py>(&mut self, py: Python<'py>) -> Option<Bound<'py, PyArray2<NodeId>>> {
            let chunk = py.allow_threads(|| self.iter.next());
            chunk.map(|paths| paths.into_pyarray(py))
        }

        fn __len__(&self) -> PyResult<usize> {
            let len = self.len();
            if len > isize::MAX as usize {
                return Err(PyOverflowError::new_err(
                    "Iterator length exceeds maximum Python sequence size",
                ));
            }
            Ok(len)
        }

        /// Count the number of elements in this iterator by consuming it.
        ///
        /// This is much faster that counting the number of elements using Python
        /// code.
        ///
        /// Returns:
        ///     int: The number of elements that this iterator contains.
        ///
        /// Warning:
        ///     This iterator provides :func:`len`, which returns the current
        ///     remaining length of this iterator, without consuming it, and will
        ///     also be faster as it does not need to perform any iteration.
        #[pyo3(name = "count")]
        fn py_count(&mut self, py: Python<'_>) -> usize {
            py.allow_threads(|| {
                let chunk_size = self.iter.chunk_size;
                if chunk_size == 0 {
                    return 0;
                }
                let inner = &mut self.iter.iter;
                let remaining = if inner.visited.is_empty() {
                    0
                } else if !inner.overflowed {
                    let r = inner.paths_total_count.saturating_sub(inner.paths_count);
                    inner.visited.clear();
                    inner.paths_count = inner.paths_total_count;
                    r
                } else {
                    let mut n = 0usize;
                    while inner.advance(None) {
                        n += 1;
                    }
                    n
                };
                remaining.div_ceil(chunk_size)
            })
        }
    }
}

pub mod directed {
    use super::{complete::CompleteGraph, *};

    /// A directed graph.
    #[pyclass]
    #[derive(Clone, Debug)]
    pub struct DiGraph {
        /// List of list of edges,
        /// where edges[i] is the list of adjacent nodes
        /// of node i.
        edges_list: Arc<Vec<Vec<NodeId>>>,
        /// Per-node disconnected flags so `fast_mode=True` excludes paths
        /// ending at disconnected target nodes as well as starting from them.
        disconnected: Arc<Vec<bool>>,
    }

    impl DiGraph {
        #[inline]
        pub fn empty(num_nodes: usize) -> Self {
            Self {
                edges_list: Arc::new(vec![vec![]; num_nodes]),
                disconnected: Arc::new(vec![false; num_nodes]),
            }
        }

        #[inline]
        pub fn get_adjacent_nodes(&self, node: NodeId) -> &[NodeId] {
            self.edges_list[node].as_ref()
        }

        #[inline]
        pub fn is_disconnected(&self, node: NodeId) -> bool {
            self.disconnected.get(node).copied().unwrap_or(true)
        }

        #[inline]
        pub fn from_adjacency_matrix(adjacency_matrix: &ArrayView2<bool>) -> Self {
            #[cfg(not(tarpaulin_include))]
            assert!(
                adjacency_matrix.is_square(),
                "'adjacency_matrix' must be square"
            );
            let num_nodes = adjacency_matrix.nrows();
            let edges_list = adjacency_matrix
                .axis_iter(Axis(0))
                .into_par_iter()
                .map(|row| {
                    row.indexed_iter()
                        .filter_map(|(index, &item)| if item { Some(index) } else { None })
                        .collect()
                })
                .collect();

            Self {
                edges_list: Arc::new(edges_list),
                disconnected: Arc::new(vec![false; num_nodes]),
            }
        }

        #[inline]
        pub fn insert_from_and_to_nodes(
            &mut self,
            direct_path: bool,
            from_adjacency: Option<&ArrayView1<bool>>,
            to_adjacency: Option<&ArrayView1<bool>>,
        ) -> (NodeId, NodeId) {
            let from = self.num_nodes();
            let to = from + 1;

            if let Some(to_adjacency) = to_adjacency {
                #[cfg(not(tarpaulin_include))]
                assert!(
                    to_adjacency.len() == from,
                    "'to_adjacency' must have exactly 'num_node' elements"
                );
            }
            if let Some(from_adjacency) = from_adjacency {
                #[cfg(not(tarpaulin_include))]
                assert!(
                    from_adjacency.len() == from,
                    "'from_adjacency' must have exactly 'num_node' elements"
                );
            }

            let edges_list = Arc::make_mut(&mut self.edges_list);

            if let Some(to_adjacency) = to_adjacency {
                edges_list
                    .iter_mut()
                    .zip(to_adjacency)
                    .for_each(|(edges, &is_adjacent)| {
                        if is_adjacent {
                            edges.push(to)
                        }
                    });
            } else {
                // Every node is connected to `to`.
                edges_list.iter_mut().for_each(|edges| edges.push(to));
            }

            let mut from_edges: Vec<NodeId> = if let Some(from_adjacency) = from_adjacency {
                (0..from)
                    .zip(from_adjacency)
                    .filter_map(
                        |(node_id, &is_adjacent)| if is_adjacent { Some(node_id) } else { None },
                    )
                    .collect()
            } else {
                // `from` is connected to every node except itself
                (0..from).collect()
            };

            if direct_path {
                from_edges.push(to);
            }

            edges_list.push(from_edges);

            // `to` is not connected to any node
            edges_list.push(vec![]);

            let disconnected = Arc::make_mut(&mut self.disconnected);
            disconnected.push(false);
            disconnected.push(false);

            (from, to)
        }

        pub fn disconnect_nodes(&mut self, nodes: Vec<usize>, fast_mode: bool) -> PyResult<()> {
            let num_nodes = self.num_nodes();
            for &i in &nodes {
                if i >= num_nodes {
                    return Err(PyIndexError::new_err(format!("Node {i} is out-of-bounds")));
                }
            }

            let edges_list = Arc::make_mut(&mut self.edges_list);
            let disconnected = Arc::make_mut(&mut self.disconnected);

            for &i in &nodes {
                edges_list[i].clear();
                disconnected[i] = true;
            }

            if !fast_mode {
                let disconnected_slice = disconnected.as_slice();
                edges_list.par_iter_mut().for_each(|edge| {
                    edge.retain(|&node| !disconnected_slice[node]);
                });
            }

            Ok(())
        }

        pub fn filter_by_mask_slice(&mut self, mask: &[bool], fast_mode: bool) -> PyResult<()> {
            let num_nodes = self.num_nodes();
            if mask.len() > num_nodes {
                return Err(PyValueError::new_err(format!(
                    "'mask' length ({}) must be smaller than or equal to the number of nodes in \
                     the graph ({})",
                    mask.len(),
                    num_nodes
                )));
            }

            let edges_list = Arc::make_mut(&mut self.edges_list);
            let disconnected = Arc::make_mut(&mut self.disconnected);

            // Clear edges from nodes that should be disconnected
            for (i, &keep_node) in mask.iter().enumerate() {
                if !keep_node {
                    edges_list[i].clear();
                    disconnected[i] = true;
                }
            }

            if !fast_mode {
                let disconnected_slice = disconnected.as_slice();
                // Remove references to disconnected nodes from all other nodes in parallel
                edges_list.par_iter_mut().for_each(|edge_list| {
                    edge_list.retain(|&node| !disconnected_slice[node]);
                });
            }

            Ok(())
        }

        #[inline]
        pub fn all_paths(
            &self,
            from_: NodeId,
            to: NodeId,
            depth: usize,
            include_from_and_to: bool,
        ) -> AllPathsFromDiGraphIter {
            AllPathsFromDiGraphIter::new(self.clone(), from_, to, depth, include_from_and_to)
        }

        #[inline]
        pub fn all_paths_array_chunks(
            &self,
            from_: NodeId,
            to: NodeId,
            depth: usize,
            include_from_and_to: bool,
            chunk_size: usize,
        ) -> AllPathsFromDiGraphChunksIter {
            assert!(chunk_size > 0, "'chunk_size' must be strictly positive");
            AllPathsFromDiGraphChunksIter {
                iter: AllPathsFromDiGraphIter::new(
                    self.clone(),
                    from_,
                    to,
                    depth,
                    include_from_and_to,
                )
                .into_array_chunks_iter(chunk_size),
            }
        }
    }

    #[cfg(not(tarpaulin_include))]
    #[pymethods]
    impl DiGraph {
        /// int: The number of nodes.
        #[getter]
        fn num_nodes(&self) -> usize {
            self.edges_list.len()
        }

        /// Create an edgeless directed graph with ``num_nodes`` nodes.
        ///
        /// This is equivalent to creating a directed graph from
        /// an adjacency matrix will all entries equal to :data:`False`.
        ///
        /// Args:
        ///     num\_nodes (int): The number of nodes.
        ///
        /// Returns:
        ///     DiGraph: A directed graph.
        #[classmethod]
        #[pyo3(name = "empty")]
        #[pyo3(text_signature = "(cls, num_nodes)")]
        fn py_empty(_: Bound<'_, PyType>, num_nodes: usize) -> Self {
            Self::empty(num_nodes)
        }

        /// Create a directed graph from an adjacency matrix.
        ///
        /// Each row of the adjacency matrix ``M`` contains boolean
        /// entries: if ``M[i, j]`` is :data:`True`, then node ``i`` is
        /// connected to node ``j``.
        ///
        /// Args:
        ///     adjacency_matrix (:class:`Bool[ndarray, "num_nodes num_nodes"]<jaxtyping.Bool>`):
        ///         The adjacency matrix.
        ///
        /// Returns:
        ///     DiGraph: A directed graph.
        #[classmethod]
        #[pyo3(name = "from_adjacency_matrix")]
        #[pyo3(text_signature = "(cls, adjacency_matrix)")]
        fn py_from_adjacency_matrix(
            cls: Bound<'_, PyType>,
            adjacency_matrix: PyReadonlyArray2<'_, bool>,
        ) -> PyResult<Self> {
            let view = adjacency_matrix.as_array();
            if !view.is_square() {
                return Err(PyValueError::new_err("'adjacency_matrix' must be square"));
            }
            Ok(cls
                .py()
                .allow_threads(|| Self::from_adjacency_matrix(&view)))
        }

        /// Create a directed graph from a complete graph.
        ///
        /// This is equivalent to creating a directed graph from
        /// an adjacency matrix will all entries equal to :data:`True`,
        /// except on the main diagonal (i.e., no loop).
        ///
        /// Args:
        ///     graph (CompleteGraph): The complete graph.
        ///
        /// Returns:
        ///     DiGraph: A directed graph.
        #[classmethod]
        #[pyo3(name = "from_complete_graph")]
        #[pyo3(text_signature = "(cls, graph)")]
        fn py_from_complete_graph(cls: Bound<'_, PyType>, graph: CompleteGraph) -> Self {
            cls.py().allow_threads(|| graph.into())
        }

        /// Insert two additional nodes in the graph: ``from_`` and ``to``.
        ///
        /// Unless specific adjacency information is provided,
        /// the nodes satisfy the following conditions:
        ///
        /// - ``from_`` is connected to every other node in the graph;
        /// - and ``to`` is an `endpoint`, where every other node is connected
        ///   to this node.
        ///
        /// If ``direct_path`` is :data:`True`, then the ``from_`` node is
        /// also connected to the ``to`` node.
        ///
        /// Args:
        ///     direct_path (bool): Whether to create a direction connection
        ///         between ``from_`` and ``to`` nodes.
        ///     from_adjacency (:class:`Bool[ndarray, "num_nodes"]<jaxtyping.Bool>`):
        ///         An optional array indicating nodes that should be
        ///         connected from ``from_`` node.
        ///
        ///         If not specified, all nodes are connected.
        ///     to_adjacency (:class:`Bool[ndarray, "num_nodes"]<jaxtyping.Bool>`):
        ///         An optional array indicating nodes that should be
        ///         connected to ``to_`` node.
        ///
        ///         If not specified, all nodes are connected.
        ///
        /// Returns:
        ///     tuple[int, int]:
        ///         The indices of the two added nodes in the graph.
        #[pyo3(signature = (*, direct_path=true, from_adjacency=None, to_adjacency=None))]
        #[pyo3(name = "insert_from_and_to_nodes")]
        #[pyo3(
            text_signature = "(self, *, direct_path=True, from_adjacency=None, to_adjacency=None)"
        )]
        pub fn py_insert_from_and_to_nodes(
            &mut self,
            direct_path: bool,
            from_adjacency: Option<PyReadonlyArray1<'_, bool>>,
            to_adjacency: Option<PyReadonlyArray1<'_, bool>>,
        ) -> PyResult<(NodeId, NodeId)> {
            let from_view = from_adjacency.as_ref().map(|py_arr| py_arr.as_array());
            let to_view = to_adjacency.as_ref().map(|py_arr| py_arr.as_array());
            let num_nodes = self.num_nodes();

            if let Some(ref arr) = from_view {
                if arr.len() != num_nodes {
                    return Err(PyValueError::new_err(format!(
                        "'from_adjacency' must have exactly 'num_nodes' ({num_nodes}) elements, \
                         got {}",
                        arr.len()
                    )));
                }
            }
            if let Some(ref arr) = to_view {
                if arr.len() != num_nodes {
                    return Err(PyValueError::new_err(format!(
                        "'to_adjacency' must have exactly 'num_nodes' ({num_nodes}) elements, got \
                         {}",
                        arr.len()
                    )));
                }
            }

            Ok(self.insert_from_and_to_nodes(direct_path, from_view.as_ref(), to_view.as_ref()))
        }

        /// Disconnect one or more nodes from the graph.
        ///
        /// This has two effects:
        ///
        /// - all paths from any of the specified nodes will be removed;
        /// - and all paths to any of the specified nodes will be removed.
        ///
        /// Args:
        ///     nodes (int): The nodes to be disconnected.
        ///     fast\_mode (bool): Whether to skip removing the path to any
        ///         of the specified nodes. In practice, removing paths
        ///         from the nodes is sufficient, and faster to perform,
        ///         but can lead to a slower graph traversal when
        ///         generating all possible paths.
        ///
        /// Raises:
        ///     IndexError: If any of the specified nodes is not part
        ///         of the graph.
        #[pyo3(name = "disconnect_nodes")]
        #[pyo3(signature = (*nodes, fast_mode=true))]
        #[pyo3(text_signature = "(self, *nodes, fast_mode=True)")]
        fn py_disconnect_nodes(
            &mut self,
            py: Python<'_>,
            nodes: Vec<usize>,
            fast_mode: bool,
        ) -> PyResult<()> {
            py.allow_threads(|| self.disconnect_nodes(nodes, fast_mode))
        }

        /// Disconnect all nodes where the mask is False, keeping only
        /// nodes where the mask is True.
        ///
        /// This is a more efficient version of :meth:`disconnect_nodes` when
        /// working with NumPy boolean arrays, as it avoids creating
        /// intermediate Vec<usize> collections.
        ///
        /// This has two effects:
        ///
        /// - all paths from nodes where mask is False will be removed;
        /// - and all paths to nodes where mask is False will be removed.
        ///
        /// Args:
        ///     mask (:class:`Bool[ndarray, "num_nodes"]<jaxtyping.Bool>`): A boolean mask array where
        ///         :data:`True` means the node should remain connected, and
        ///         :data:`False` means the node should be disconnected.
        ///     fast_mode (bool): If set to :data:`True` (default),
        ///         only disconnecting all paths (i.e., edges)
        ///         from the nodes is sufficient, and faster to perform,
        ///         but can lead to a slower graph traversal when
        ///         generating all possible paths.
        ///
        /// Raises:
        ///     ValueError: If the length of ``mask`` is larger
        ///         from the number of nodes in the graph.
        #[pyo3(signature = (mask, fast_mode=true))]
        #[pyo3(text_signature = "(self, mask, fast_mode=True)")]
        pub fn filter_by_mask(
            &mut self,
            mask: PyReadonlyArray1<bool>,
            fast_mode: bool,
        ) -> PyResult<()> {
            let py = mask.py();
            let view = mask.as_array();
            let flat: Cow<'_, [bool]> = match view.as_slice() {
                Some(slice) => Cow::Borrowed(slice),
                None => Cow::Owned(view.iter().copied().collect()),
            };
            py.allow_threads(|| self.filter_by_mask_slice(flat.as_ref(), fast_mode))
        }

        /// Return an iterator over all paths of length ``depth``
        /// from node ``from_`` to node ``to``.
        ///
        /// Args:
        ///     from\_ (int): The node index to find the paths from.
        ///     to (int): The node index to find the paths to.
        ///     depth (int): The number of nodes to include in each path.
        ///     include_from_and_to (bool): Whether to include or not ``from_``
        ///         and ``to`` nodes in the output paths. If set to
        ///         :data:`False`, the output paths will include
        ///         ``depth - 2`` nodes.
        ///
        /// Returns:
        ///     AllPathsFromDiGraphIter: An iterator over all paths.
        #[pyo3(name = "all_paths")]
        #[pyo3(signature = (from_, to, depth, *, include_from_and_to = true))]
        #[pyo3(text_signature = "(self, from_, to, depth, *, include_from_and_to = True)")]
        fn py_all_paths(
            &self,
            from_: NodeId,
            to: NodeId,
            depth: usize,
            include_from_and_to: bool,
        ) -> PyResult<AllPathsFromDiGraphIter> {
            if from_ >= self.num_nodes() {
                return Err(PyIndexError::new_err(format!(
                    "Node {from_} is out-of-bounds"
                )));
            }
            Ok(self.all_paths(from_, to, depth, include_from_and_to))
        }

        /// Return an array of all paths of length ``depth``
        /// from node ``from_`` to node ``to``.
        ///
        /// Args:
        ///     from\_ (int): The node index to find the paths from.
        ///     to (int): The node index to find the paths to.
        ///     depth (int): The number of nodes to include in each path.
        ///     include_from_and_to (bool): Whether to include or not ``from_``
        ///         and ``to`` nodes in the output paths. If set to
        ///         :data:`False`, the output paths will include
        ///         ``depth - 2`` nodes.
        ///
        /// Returns:
        ///     ``UInt[ndarray, "num_paths path_depth"]``:
        ///         An array of all paths.
        #[pyo3(signature = (from_, to, depth, *, include_from_and_to = true))]
        #[pyo3(text_signature = "(self, from_, to, depth, *, include_from_and_to = True)")]
        fn all_paths_array<'py>(
            &self,
            py: Python<'py>,
            from_: NodeId,
            to: NodeId,
            depth: usize,
            include_from_and_to: bool,
        ) -> PyResult<Bound<'py, PyArray2<NodeId>>> {
            if from_ >= self.num_nodes() {
                return Err(PyIndexError::new_err(format!(
                    "Node {from_} is out-of-bounds"
                )));
            }
            let graph = self.clone();
            let array = py.allow_threads(move || {
                AllPathsFromDiGraphIter::new(graph, from_, to, depth, include_from_and_to)
                    .collect_array()
            });
            Ok(array.into_pyarray(py))
        }

        /// Return an iterator over all paths of length ``depth``
        /// from node ``from_`` to node ``to``, grouped in chunks of
        /// size of max. ``chunk_size``.
        ///
        /// Args:
        ///     from\_ (int): The node index to find the paths from.
        ///     to (int): The node index to find the paths to.
        ///     depth (int): The number of nodes to include in each path.
        ///     include_from_and_to (bool): Whether to include or not ``from_``
        ///         and ``to`` nodes in the output paths. If set to
        ///         :data:`False`, the output paths will include
        ///         ``depth - 2`` nodes.
        ///     chunk_size (int): The size of each chunk.
        ///
        /// Returns:
        ///     AllPathsFromDiGraphChunksIter:
        ///         An iterator over all paths, as array chunks.
        #[pyo3(name = "all_paths_array_chunks")]
        #[pyo3(signature = (from_, to, depth, *, include_from_and_to = true, chunk_size = 1000))]
        #[pyo3(
            text_signature = "(self, from_, to, depth, *, include_from_and_to = True, chunk_size \
                              = 1000)"
        )]
        fn py_all_paths_array_chunks(
            &self,
            from_: NodeId,
            to: NodeId,
            depth: usize,
            include_from_and_to: bool,
            chunk_size: usize,
        ) -> PyResult<AllPathsFromDiGraphChunksIter> {
            if from_ >= self.num_nodes() {
                return Err(PyIndexError::new_err(format!(
                    "Node {from_} is out-of-bounds"
                )));
            }
            if chunk_size == 0 {
                return Err(PyValueError::new_err(
                    "'chunk_size' must be strictly positive",
                ));
            }
            Ok(self.all_paths_array_chunks(from_, to, depth, include_from_and_to, chunk_size))
        }
    }

    impl From<CompleteGraph> for DiGraph {
        #[inline]
        fn from(graph: CompleteGraph) -> Self {
            let num_nodes = graph.num_nodes;
            let edges_list: Vec<Vec<NodeId>> = (0..num_nodes)
                .into_par_iter()
                .map(|i| {
                    // Reserve one extra slot for `insert_from_and_to_nodes` pushing `to`.
                    let mut row = Vec::with_capacity(num_nodes);
                    row.extend(0..i);
                    row.extend((i + 1)..num_nodes);
                    row
                })
                .collect();

            Self {
                edges_list: Arc::new(edges_list),
                disconnected: Arc::new(vec![false; num_nodes]),
            }
        }
    }

    /// An iterator over all paths in a directed graph.
    #[pyclass]
    #[derive(Clone, Debug)]
    pub struct AllPathsFromDiGraphIter {
        graph: DiGraph,
        to: NodeId,
        depth: usize,
        include_from_and_to: bool,
        visited: Vec<NodeId>,
        edge_indices: Vec<usize>,
    }

    impl AllPathsFromDiGraphIter {
        #[inline]
        pub fn new(
            graph: DiGraph,
            from: NodeId,
            to: NodeId,
            depth: usize,
            include_from_and_to: bool,
        ) -> Self {
            let mut visited = Vec::with_capacity(depth);
            let mut edge_indices = Vec::with_capacity(depth);

            if depth >= 2
                && from < graph.num_nodes()
                && to < graph.num_nodes()
                && !graph.is_disconnected(from)
                && !graph.is_disconnected(to)
            {
                visited.push(from);
                edge_indices.push(0);
            }

            Self {
                graph,
                to,
                depth,
                include_from_and_to,
                visited,
                edge_indices,
            }
        }

        /// Advance DFS to the next valid path without allocating intermediate stacks,
        /// optionally writing the path directly into `buf`.
        #[inline]
        fn advance(&mut self, mut buf: Option<&mut Vec<NodeId>>) -> bool {
            while let Some(&cur) = self.visited.last() {
                if self.visited.len() + 1 >= self.depth {
                    let found = self
                        .graph
                        .get_adjacent_nodes(cur)
                        .binary_search(&self.to)
                        .is_ok();
                    if found {
                        if let Some(out) = buf.as_deref_mut() {
                            if self.include_from_and_to {
                                out.extend_from_slice(&self.visited);
                                out.push(self.to);
                            } else {
                                out.extend_from_slice(&self.visited[1..]);
                            }
                        }
                    }
                    self.visited.pop();
                    self.edge_indices.pop();
                    if found {
                        return true;
                    }
                    continue;
                }

                let idx_ref = self.edge_indices.last_mut().unwrap();
                let adj = self.graph.get_adjacent_nodes(cur);
                if *idx_ref < adj.len() {
                    let child = adj[*idx_ref];
                    *idx_ref += 1;

                    if self.visited.len() + 2 == self.depth {
                        // Direct leaf check avoids pushing/popping a penultimate stack frame.
                        if self
                            .graph
                            .get_adjacent_nodes(child)
                            .binary_search(&self.to)
                            .is_ok()
                        {
                            if let Some(out) = buf.as_deref_mut() {
                                if self.include_from_and_to {
                                    out.extend_from_slice(&self.visited);
                                    out.push(child);
                                    out.push(self.to);
                                } else {
                                    out.extend_from_slice(&self.visited[1..]);
                                    out.push(child);
                                }
                            }
                            return true;
                        }
                    } else {
                        self.visited.push(child);
                        self.edge_indices.push(0);
                    }
                } else {
                    self.visited.pop();
                    self.edge_indices.pop();
                }
            }

            false
        }
    }

    impl Iterator for AllPathsFromDiGraphIter {
        type Item = Vec<NodeId>;

        #[inline]
        fn next(&mut self) -> Option<Self::Item> {
            let cap = if self.include_from_and_to {
                self.depth
            } else {
                self.depth.saturating_sub(2)
            };
            let mut path = Vec::with_capacity(cap);
            if self.advance(Some(&mut path)) {
                Some(path)
            } else {
                None
            }
        }

        #[inline]
        fn count(mut self) -> usize {
            let mut n = 0usize;
            while self.advance(None) {
                n += 1;
            }
            n
        }
    }

    impl PathsIterator for AllPathsFromDiGraphIter {
        #[inline]
        fn depth(&self) -> Option<usize> {
            if self.include_from_and_to {
                Some(self.depth)
            } else {
                Some(self.depth.saturating_sub(2))
            }
        }

        #[inline]
        fn write_next_path(&mut self, buf: &mut Vec<NodeId>) -> bool {
            self.advance(Some(buf))
        }
    }

    #[cfg(not(tarpaulin_include))]
    #[pymethods]
    impl AllPathsFromDiGraphIter {
        fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
            slf
        }

        fn __next__<'py>(
            mut slf: PyRefMut<'py, Self>,
            py: Python<'py>,
        ) -> Option<Bound<'py, PyArray1<NodeId>>> {
            slf.next().map(|path| PyArray1::from_vec(py, path))
        }

        /// Count the number of elements in this iterator by consuming it.
        ///
        /// This is much faster that counting the number of elements using Python
        /// code.
        ///
        /// Returns:
        ///     int: The number of elements that this iterator contains.
        #[pyo3(name = "count")]
        fn py_count(&mut self, py: Python<'_>) -> usize {
            py.allow_threads(|| {
                let mut n = 0usize;
                while self.advance(None) {
                    n += 1;
                }
                n
            })
        }
    }

    /// An iterator over all paths in a directed graph,
    /// as array chunks.
    #[pyclass]
    #[derive(Clone, Debug)]
    pub struct AllPathsFromDiGraphChunksIter {
        iter: PathsChunksIter<AllPathsFromDiGraphIter>,
    }

    impl Iterator for AllPathsFromDiGraphChunksIter {
        type Item = Array2<NodeId>;

        #[inline]
        fn next(&mut self) -> Option<Self::Item> {
            self.iter.next()
        }

        #[inline]
        fn count(self) -> usize {
            self.iter.count()
        }
    }

    #[cfg(not(tarpaulin_include))]
    #[pymethods]
    impl AllPathsFromDiGraphChunksIter {
        fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
            slf
        }

        fn __next__<'py>(&mut self, py: Python<'py>) -> Option<Bound<'py, PyArray2<NodeId>>> {
            let chunk = py.allow_threads(|| self.iter.next());
            chunk.map(|paths| paths.into_pyarray(py))
        }

        /// Count the number of elements in this iterator by consuming it.
        ///
        /// This is much faster that counting the number of elements using Python
        /// code.
        ///
        /// Returns:
        ///     int: The number of elements that this iterator contains.
        #[pyo3(name = "count")]
        fn py_count(&mut self, py: Python<'_>) -> usize {
            py.allow_threads(|| {
                let chunk_size = self.iter.chunk_size;
                if chunk_size == 0 {
                    return 0;
                }
                let mut n = 0usize;
                while self.iter.iter.advance(None) {
                    n += 1;
                }
                n.div_ceil(chunk_size)
            })
        }
    }
}

#[cfg(not(tarpaulin_include))]
#[pymodule(gil_used = false)]
pub(crate) fn graph(m: Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<complete::CompleteGraph>()?;
    m.add_class::<directed::DiGraph>()?;
    m.add_class::<complete::AllPathsFromCompleteGraphIter>()?;
    m.add_class::<complete::AllPathsFromCompleteGraphChunksIter>()?;
    m.add_class::<directed::AllPathsFromDiGraphIter>()?;
    m.add_class::<directed::AllPathsFromDiGraphChunksIter>()?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;

    use numpy::{PyArrayMethods, ToPyArray, ndarray::array, pyo3::Python};
    use rstest::*;

    use super::{complete::CompleteGraph, directed::DiGraph, *};

    fn compare_paths(path1: &[usize], path2: &[usize]) -> Ordering {
        let mut iter1 = path1.iter();
        let mut iter2 = path2.iter();

        loop {
            match (iter1.next(), iter2.next()) {
                (Some(a), Some(b)) => {
                    match a.cmp(b) {
                        Ordering::Equal => continue,
                        ordering => return ordering,
                    }
                },
                (Some(_), None) => return Ordering::Greater,
                (None, Some(_)) => return Ordering::Less,
                (None, None) => return Ordering::Equal,
            }
        }
    }

    #[test]
    fn test_sort_paths() {
        let mut got = [
            [1, 1, 1, 0, 1],
            [1, 0, 1, 1, 1],
            [1, 0, 0, 1, 1],
            [1, 0, 0, 0, 0],
            [1, 1, 0, 1, 0],
        ];

        got.sort_by(|path1, path2| compare_paths(path1, path2));

        let expected = [
            [1, 0, 0, 0, 0],
            [1, 0, 0, 1, 1],
            [1, 0, 1, 1, 1],
            [1, 1, 0, 1, 0],
            [1, 1, 1, 0, 1],
        ];

        assert_eq!(got, expected);
    }

    struct FooPathsIter {
        num_paths: usize,
        depth: usize,
        count: usize,
    }

    impl FooPathsIter {
        fn new(num_paths: usize, depth: usize) -> Self {
            Self {
                num_paths,
                depth,
                count: 0,
            }
        }
    }

    impl Iterator for FooPathsIter {
        type Item = Vec<NodeId>;

        fn next(&mut self) -> Option<Self::Item> {
            if self.count < self.num_paths {
                self.count += 1;
                return Some(vec![0; self.depth]);
            }
            None
        }
    }

    impl PathsIterator for FooPathsIter {}

    #[test]
    fn test_default_paths_iter() {
        let mut iter = FooPathsIter::new(10, 4);
        assert_eq!(iter.depth(), None);

        let array = iter.collect_array();
        assert_eq!(array.shape(), &[10, 4]);

        let mut iter = FooPathsIter::new(0, 4);

        let array = iter.collect_array();
        assert_eq!(array.shape(), &[0, 0]);

        let mut iter = FooPathsIter::new(10, 4).into_array_chunks_iter(3);
        assert_eq!(iter.next().unwrap().shape(), &[3, 4]);
        assert_eq!(iter.next().unwrap().shape(), &[3, 4]);
        assert_eq!(iter.next().unwrap().shape(), &[3, 4]);
        assert_eq!(iter.next().unwrap().shape(), &[1, 4]);
        assert!(iter.next().is_none());
    }

    #[rstest]
    #[case(0, 2, 0, 1)] // One path of depth 2 [0, 1]
    #[case(0, 2, 0, 0)] // No path of depth 2 (because can't be [0, 0])
    #[case(4, 2, 0, 1)] // One path of depth 2 [0, 1]
    #[case(1, 3, 1, 2)] // One path of depth 3 [1, 0, 2]
    #[case(8, 5, 8, 9)]
    #[case(8, 5, 0, 9)]
    #[case(8, 5, 8, 0)]
    #[case(4, 4, 4, 0)]
    #[case(4, 3, 0, 0)]
    #[case(4, 3, 0, 1)]
    #[case(4, 4, 0, 1)]
    #[case(4, 4, 0, 1)]
    #[case(6, 4, 0, 1)]
    #[case(4, 5, 0, 1)]
    #[case(4, 5, 0, 0)]
    #[case(3, 5, 0, 1)]
    #[case(8, 5, 0, 1)]
    #[case(5, 3, 8, 9)]
    #[case(5, 3, 0, 9)]
    #[case(5, 3, 8, 0)]
    #[case(5, 3, 0, 1)]
    #[case(4, 2, 0, 1)]
    #[case(4, 3, 0, 1)]
    #[case(4, 4, 0, 1)]
    #[case(4, 5, 0, 1)]
    #[case(4, 6, 0, 1)]
    #[case(4, 7, 0, 1)]
    #[case(4000, 3, 0, 1)]
    fn test_complete_graph_all_paths_len(
        #[case] num_nodes: usize,
        #[case] depth: usize,
        #[case] from: usize,
        #[case] to: usize,
    ) {
        let iter = CompleteGraph::new(num_nodes).all_paths(from, to, depth, false);
        assert_eq!(iter.depth().unwrap(), depth - 2);
        let iter_cloned = iter.clone();
        let got = iter.len();
        let expected = iter.count();

        assert_eq!(got, expected);

        let iter_skipped = iter_cloned.skip(10);

        let got = iter_skipped.len();
        let expected = iter_skipped.count();

        assert_eq!(got, expected);

        let iter_chunks =
            CompleteGraph::new(num_nodes).all_paths_array_chunks(from, to, depth, false, 100);
        let got = iter_chunks.len();
        let expected = iter_chunks.count();

        assert_eq!(got, expected);
    }

    #[rstest]
    #[case(0, 2, 0, 1, 1)] // One path of depth 2 [0, 1]
    #[case(0, 2, 0, 0, 0)] // No path of depth 2 (because can't be [0, 0])
    #[case(4, 2, 0, 1, 1)] // One path of depth 2 [0, 1]
    #[case(1, 3, 1, 2, 1)] // One path of depth 3 [1, 0, 2]
    #[case(0, 1, 0, 1, 0)] // No path of depth 1
    #[case(0, 2, 0, 1, 1)] // One path of depth 2
    #[case(0, 3, 0, 1, 0)] // No path of depth 3
    #[case(0, 4, 0, 1, 0)] // No path of depth 4
    #[case(1, 3, 0, 0, 0)] // No path of depth 3
    #[case(2, 3, 0, 0, 1)] // One path of depth 3
    #[case(2, 3, 0, 2, 1)] // One path of depth 3
    #[case(1, 3, 1, 1, 1)] // One path of depth 3
    fn test_complete_graph_edge_cases(
        #[case] num_nodes: usize,
        #[case] depth: usize,
        #[case] from: usize,
        #[case] to: usize,
        #[case] expected: usize,
    ) {
        let iter = CompleteGraph::new(num_nodes).all_paths(from, to, depth, true);
        assert_eq!(iter.depth().unwrap(), depth);
        let got = iter.count();

        assert_eq!(got, expected);
    }

    #[test]
    fn test_complete_graph_overflow() {
        testing_logger::setup();
        let iter = CompleteGraph::new(1_000_000_000).all_paths(0, 1, 10, true);
        assert_eq!(iter.len(), usize::MAX);
        testing_logger::validate(|captured_logs| {
            assert_eq!(captured_logs.len(), 1);
            assert_eq!(
                captured_logs[0].body,
                format!(
                    "OverflowError: overflow occurred when computing the total number of paths, \
                     defaulting to maximum value {}.",
                    usize::MAX
                )
            );
            assert_eq!(captured_logs[0].level, log::Level::Warn);
        });
    }

    #[test]
    #[should_panic(expected = "'chunk_size' must be strictly positive")]
    fn test_complete_graph_zero_chunk_size() {
        CompleteGraph::new(10).all_paths_array_chunks(0, 1, 2, false, 0);
    }

    #[test]
    #[should_panic(expected = "'chunk_size' must be strictly positive")]
    fn test_di_graph_zero_chunk_size() {
        DiGraph::from(CompleteGraph::new(10)).all_paths_array_chunks(0, 1, 2, false, 0);
    }

    #[test]
    #[should_panic(expected = "'adjacency_matrix' must be square")]
    fn test_di_graph_from_nonsquare_matrix() {
        let matrix = Array2::default((10, 9));
        let _ = DiGraph::from_adjacency_matrix(&matrix.view());
    }

    #[rstest]
    #[case(1)]
    #[case(10)]
    fn test_di_graph_from_false_matrix(#[case] num_nodes: usize) {
        let matrix = Array2::default((num_nodes, num_nodes));
        let graph = DiGraph::from_adjacency_matrix(&matrix.view());
        assert!(graph.all_paths(0, 0, 0, true).count() == 0);
    }

    #[test]
    fn test_di_graph_insert_with_adjacency() {
        let graph = DiGraph::from(CompleteGraph::new(5));

        let full_counts = {
            let mut cloned = graph.clone();
            let (from, to) = cloned.insert_from_and_to_nodes(false, None, None);
            cloned.all_paths(from, to, 3, false).count()
        };

        let from_counts = {
            let mut cloned = graph.clone();
            let from_adjacency = ndarray::arr1(&[false, false, false, true, true]);
            let (from, to) =
                cloned.insert_from_and_to_nodes(false, Some(&from_adjacency.view()), None);
            cloned.all_paths(from, to, 3, false).count()
        };

        assert_eq!(full_counts * 2, from_counts * 5);

        let to_counts = {
            let mut cloned = graph.clone();
            let to_adjacency = ndarray::arr1(&[false, true, false, true, true]);
            let (from, to) =
                cloned.insert_from_and_to_nodes(false, None, Some(&to_adjacency.view()));
            cloned.all_paths(from, to, 3, false).count()
        };

        assert_eq!(full_counts * 3, to_counts * 5);
    }

    #[test]
    #[should_panic(expected = "'from_adjacency' must have exactly 'num_node' elements")]
    fn test_di_graph_insert_with_from_adjacency() {
        let mut graph = DiGraph::from(CompleteGraph::new(5));
        let from_adjacency = ndarray::arr1(&[false, false, false, true]);
        graph.insert_from_and_to_nodes(false, Some(&from_adjacency.view()), None);
    }

    #[test]
    #[should_panic(expected = "'to_adjacency' must have exactly 'num_node' elements")]
    fn test_di_graph_insert_with_to_adjacency() {
        let mut graph = DiGraph::from(CompleteGraph::new(5));
        let to_adjacency = ndarray::arr1(&[false, false, false, true, true, false]);
        graph.insert_from_and_to_nodes(false, None, Some(&to_adjacency.view()));
    }

    #[rstest]
    #[case(9, 1, array![[0], [1], [2], [3], [4], [5], [6], [7], [8]])]
    #[case(3, 1, array![[0], [1], [2]])]
    #[case(
        3,
        2,
        array![[0, 1], [0, 2], [1, 0], [1, 2], [2, 0], [2, 1]]
    )]
    #[case(
        3,
        3,
        array![
            [0, 1, 0],
            [0, 1, 2],
            [0, 2, 0],
            [0, 2, 1],
            [1, 0, 1],
            [1, 0, 2],
            [1, 2, 0],
            [1, 2, 1],
            [2, 0, 1],
            [2, 0, 2],
            [2, 1, 0],
            [2, 1, 2],
        ]
    )]
    fn test_di_graph_all_paths(
        #[case] num_nodes: usize,
        #[case] depth: usize,
        #[case] expected: Array2<NodeId>,
    ) {
        let mut graph: DiGraph = CompleteGraph::new(num_nodes).into();
        let (from, to) = graph.insert_from_and_to_nodes(true, None, None);
        let got = graph.all_paths(from, to, depth + 2, false).collect_array();

        assert_eq!(got, expected);
    }

    #[rstest]
    #[case(9, 2)]
    #[case(3, 3)]
    fn test_empty_di_graph_returns_all_paths(#[case] num_nodes: usize, #[case] depth: usize) {
        let mut graph = DiGraph::empty(num_nodes);
        let (from, to) = graph.insert_from_and_to_nodes(false, None, None);

        assert_eq!(graph.all_paths(from, to, depth + 2, true).count(), 0);
    }

    #[rstest]
    #[case(9, 2)]
    #[case(3, 3)]
    fn test_di_graph_returns_sorted_paths(#[case] num_nodes: usize, #[case] depth: usize) {
        let mut graph: DiGraph = CompleteGraph::new(num_nodes).into();
        let (from, to) = graph.insert_from_and_to_nodes(true, None, None);
        let got: Vec<_> = graph.all_paths(from, to, depth + 2, true).collect();

        let mut expected = got.clone();

        expected.sort_by(|path1, path2| compare_paths(path1, path2));

        assert_eq!(got, expected);
    }

    #[rstest]
    #[case(5, 3)]
    #[case(8, 3)]
    fn test_di_graph_array_chunks_is_iter(#[case] num_nodes: usize, #[case] depth: usize) {
        let mut graph: DiGraph = CompleteGraph::new(num_nodes).into();
        let (from, to) = graph.insert_from_and_to_nodes(true, None, None);
        let iter = graph.all_paths(from, to, depth + 2, true);
        let chunks_iter = graph.all_paths_array_chunks(from, to, depth + 2, true, 1);

        assert!(iter.eq(chunks_iter.map(|chunk_array| chunk_array.as_slice().unwrap().to_vec())));
    }

    #[rstest]
    #[case(5, 3)]
    #[case(8, 3)]
    fn test_complete_graph_and_di_graph_on_equivalent_cases(
        #[case] num_nodes: usize,
        #[case] depth: usize,
    ) {
        let complete_graph = CompleteGraph::new(num_nodes);
        let mut di_graph: DiGraph = complete_graph.clone().into();
        let (from, to) = di_graph.insert_from_and_to_nodes(true, None, None);
        let complete_iter = complete_graph.all_paths(from, to, depth + 2, true);
        let di_iter = di_graph.all_paths(from, to, depth + 2, true);

        assert!(complete_iter.eq(di_iter));
    }

    #[rstest]
    #[case(true)]
    #[case(false)]
    fn test_di_graph_disconnect_node(#[case] fast_mode: bool) {
        let mut graph: DiGraph = CompleteGraph::new(10).into();
        let (from, to) = graph.insert_from_and_to_nodes(true, None, None);

        // Count paths before disconnecting any nodes
        let paths_before = graph.all_paths(from, to, 3, false).count();

        // Disconnect nodes 2 and 5
        let disconnected_nodes = vec![2, 5];
        graph
            .disconnect_nodes(disconnected_nodes.clone(), fast_mode)
            .unwrap();

        // Count paths after disconnecting nodes
        let paths_after: Vec<_> = graph.all_paths(from, to, 3, false).collect();

        // Verify that no path contains any of the disconnected nodes
        for path in &paths_after {
            for &node in &disconnected_nodes {
                assert!(
                    !path.contains(&node),
                    "Path {:?} should not contain disconnected node {}",
                    path,
                    node
                );
            }
        }

        // Verify that we have fewer paths after disconnection
        assert!(
            paths_after.len() < paths_before,
            "Should have fewer paths after disconnecting nodes"
        );

        // Test disconnecting a single node
        let mut graph2: DiGraph = CompleteGraph::new(5).into();
        let (from2, to2) = graph2.insert_from_and_to_nodes(true, None, None);

        let paths_before2 = graph2.all_paths(from2, to2, 4, false).count();
        graph2.disconnect_nodes(vec![1], fast_mode).unwrap();
        let paths_after2: Vec<_> = graph2.all_paths(from2, to2, 4, false).collect();

        // Verify node 1 is not in any path
        for path in &paths_after2 {
            assert!(
                !path.contains(&1),
                "Path {:?} should not contain disconnected node 1",
                path
            );
        }

        assert!(paths_after2.len() < paths_before2);

        // Test disconnecting all intermediate nodes (should result in no paths for depth > 2)
        let mut graph3: DiGraph = CompleteGraph::new(3).into();
        let (from3, to3) = graph3.insert_from_and_to_nodes(false, None, None); // No direct path

        // Disconnect all intermediate nodes (0, 1, 2)
        graph3.disconnect_nodes(vec![0, 1, 2], fast_mode).unwrap();
        let paths_after3 = graph3.all_paths(from3, to3, 4, false).count();

        // Should have no paths since all intermediate nodes are disconnected
        assert_eq!(
            paths_after3, 0,
            "Should have no paths when all intermediate nodes are disconnected"
        );
    }

    #[rstest]
    #[case(true)]
    #[case(false)]
    fn test_di_graph_filter_by_mask(#[case] fast_mode: bool) {
        Python::with_gil(|py| {
            let mut graph: DiGraph = CompleteGraph::new(8).into();
            let (from, to) = graph.insert_from_and_to_nodes(true, None, None);

            // Count paths before filtering
            let paths_before = graph.all_paths(from, to, 3, false).count();

            // Create a mask that keeps nodes 0, 2, 4, 6 and disconnects 1, 3, 5, 7
            let mask = array![true, false, true, false, true, false, true, false].to_pyarray(py);

            // Apply the mask filter
            graph.filter_by_mask(mask.readonly(), fast_mode).unwrap();

            // Count paths after filtering
            let paths_after: Vec<_> = graph.all_paths(from, to, 3, false).collect();

            // Verify that no path contains any of the disconnected nodes (1, 3, 5, 7)
            let disconnected_nodes = vec![1, 3, 5, 7];
            for path in &paths_after {
                for &node in &disconnected_nodes {
                    assert!(
                        !path.contains(&node),
                        "Path {:?} should not contain disconnected node {}",
                        path,
                        node
                    );
                }
            }

            // Verify that we have fewer paths after filtering
            assert!(
                paths_after.len() < paths_before,
                "Should have fewer paths after filtering by mask"
            );

            // Test with a mask that disconnects all nodes (should result in no paths)
            let mut graph2: DiGraph = CompleteGraph::new(4).into();
            let (from2, to2) = graph2.insert_from_and_to_nodes(false, None, None);

            // Disconnect all intermediate nodes
            let all_false_mask = ndarray::array![false, false, false, false].to_pyarray(py);
            graph2
                .filter_by_mask(all_false_mask.readonly(), fast_mode)
                .unwrap();

            let paths_after2 = graph2.all_paths(from2, to2, 4, false).count();
            assert_eq!(
                paths_after2, 0,
                "Should have no paths when all nodes are disconnected"
            );
        });
    }
}
