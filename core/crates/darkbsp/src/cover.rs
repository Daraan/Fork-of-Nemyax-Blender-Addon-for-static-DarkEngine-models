//! Minimum vertex cover: components, leaf reduction, LP bound, branch and bound. Used for the
//! lower bound on cuts (core.md 7.3): a vertex is one cut of a face along a line, an edge is a
//! pair of faces that touch and needs one of its two cuts.

/// Minimum vertex cover of the undirected graph with vertices `0..n`.
/// Returns (lower, upper): lower <= minimum cover size <= upper. They are equal when the
/// search finished; `node_limit` caps the branch-and-bound nodes over the whole call.
///
/// Panics if an edge names a vertex `>= n`.
pub fn vertex_cover(n: usize, edges: &[(u32, u32)], node_limit: u64) -> (usize, usize) {
    // A self-loop forces its vertex into the cover, which covers all its other edges too.
    let mut looped = vec![false; n];
    for &(u, v) in edges {
        if u == v {
            looped[u as usize] = true;
        }
    }
    let forced = looped.iter().filter(|&&l| l).count();

    let mut list: Vec<(usize, usize)> = edges
        .iter()
        .map(|&(u, v)| (u.min(v) as usize, u.max(v) as usize))
        .filter(|&(u, v)| !looped[u] && !looped[v])
        .collect();
    list.sort_unstable();
    list.dedup();
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in &list {
        adj[u].push(v);
        adj[v].push(u);
    }

    let mut seen = vec![false; n];
    let mut components = Vec::new();
    for start in 0..n {
        if seen[start] || adj[start].is_empty() {
            continue;
        }
        seen[start] = true;
        let mut members = vec![start];
        let mut head = 0;
        while head < members.len() {
            for &w in &adj[members[head]] {
                if !seen[w] {
                    seen[w] = true;
                    members.push(w);
                }
            }
            head += 1;
        }
        members.sort_unstable();
        components.push(members);
    }
    // Smallest first, so one large component cannot use up the budget of the small ones.
    components.sort_by_key(|c| (c.len(), c[0]));

    let mut local = vec![0; n];
    let mut nodes_left = node_limit;
    let (mut lower, mut upper) = (forced, forced);
    for members in &components {
        for (i, &v) in members.iter().enumerate() {
            local[v] = i;
        }
        let relabelled = members
            .iter()
            .map(|&v| adj[v].iter().map(|&w| local[w]).collect())
            .collect();
        let (lo, hi) = Graph::new(relabelled).solve(&mut nodes_left);
        lower += lo;
        upper += hi;
    }
    (lower, upper)
}

/// One component with reversible vertex removal.
struct Graph {
    adj: Vec<Vec<usize>>,
    alive: Vec<bool>,
    /// Number of alive neighbours, meaningful for alive vertices only.
    deg: Vec<usize>,
    /// Removed vertices in order, for undoing.
    trail: Vec<usize>,
    /// Number of vertices put into the cover so far.
    size: usize,
}

struct Branch {
    vertex: usize,
    mark: usize,
    size: usize,
    second: bool,
}

impl Graph {
    fn new(adj: Vec<Vec<usize>>) -> Self {
        Graph {
            alive: vec![true; adj.len()],
            deg: adj.iter().map(Vec::len).collect(),
            trail: Vec::new(),
            size: 0,
            adj,
        }
    }

    fn remove(&mut self, v: usize) {
        self.alive[v] = false;
        self.trail.push(v);
        for &w in &self.adj[v] {
            if self.alive[w] {
                self.deg[w] -= 1;
            }
        }
    }

    fn take(&mut self, v: usize) {
        self.remove(v);
        self.size += 1;
    }

    fn undo(&mut self, mark: usize, size: usize) {
        while self.trail.len() > mark {
            let v = self.trail.pop().unwrap();
            for &w in &self.adj[v] {
                if self.alive[w] {
                    self.deg[w] += 1;
                }
            }
            self.alive[v] = true;
        }
        self.size = size;
    }

    /// Takes the neighbour of every leaf until there is no leaf. Isolated vertices stay
    /// alive with degree 0 and are ignored everywhere.
    fn reduce(&mut self) {
        let mut leaves: Vec<usize> = (0..self.adj.len())
            .filter(|&v| self.alive[v] && self.deg[v] == 1)
            .collect();
        while let Some(leaf) = leaves.pop() {
            // Stale entry: the leaf or its neighbour may be gone by now.
            if !self.alive[leaf] || self.deg[leaf] != 1 {
                continue;
            }
            let w = *self.adj[leaf].iter().find(|&&w| self.alive[w]).unwrap();
            self.take(w);
            for &x in &self.adj[w] {
                if self.alive[x] && self.deg[x] == 1 {
                    leaves.push(x);
                }
            }
        }
    }

    /// Alive vertex of maximum non-zero degree, smallest index on ties.
    fn max_degree(&self) -> Option<usize> {
        let mut best = None;
        let mut degree = 0;
        for v in 0..self.adj.len() {
            if self.alive[v] && self.deg[v] > degree {
                best = Some(v);
                degree = self.deg[v];
            }
        }
        best
    }

    /// Size of a greedy maximal matching, a cheap lower bound.
    fn greedy_matching(&self, used: &mut [bool]) -> usize {
        used.fill(false);
        let mut count = 0;
        for u in 0..self.adj.len() {
            if !self.alive[u] || used[u] || self.deg[u] == 0 {
                continue;
            }
            if let Some(&w) = self.adj[u].iter().find(|&&w| self.alive[w] && !used[w]) {
                used[u] = true;
                used[w] = true;
                count += 1;
            }
        }
        count
    }

    /// LP relaxation bound: half a maximum matching of the bipartite double cover.
    fn lp_bound(&self) -> usize {
        let n = self.adj.len();
        // mate[v] is the left vertex matched to right vertex v.
        let mut mate: Vec<Option<usize>> = vec![None; n];
        let mut matched = vec![false; n];
        let mut size: usize = 0;
        for u in (0..n).filter(|&u| self.alive[u]) {
            if let Some(&v) = self.adj[u]
                .iter()
                .find(|&&v| self.alive[v] && mate[v].is_none())
            {
                mate[v] = Some(u);
                matched[u] = true;
                size += 1;
            }
        }
        // Kuhn's augmenting paths with an explicit stack of (left vertex, next edge).
        let mut visited = vec![usize::MAX; n];
        let mut path: Vec<(usize, usize)> = Vec::new();
        for start in 0..n {
            if !self.alive[start] || matched[start] {
                continue;
            }
            path.clear();
            path.push((start, 0));
            while let Some(&mut (u, ref mut next)) = path.last_mut() {
                let Some(&v) = self.adj[u].get(*next) else {
                    path.pop();
                    continue;
                };
                *next += 1;
                if !self.alive[v] || visited[v] == start {
                    continue;
                }
                visited[v] = start;
                match mate[v] {
                    Some(w) => path.push((w, 0)),
                    None => {
                        for &(u, next) in &path {
                            mate[self.adj[u][next - 1]] = Some(u);
                        }
                        size += 1;
                        break;
                    }
                }
            }
        }
        size.div_ceil(2)
    }

    /// (lower, upper) for this component, spending at most `nodes_left` search nodes.
    fn solve(mut self, nodes_left: &mut u64) -> (usize, usize) {
        self.reduce();
        // The reduction preserves the optimum, so forced + LP(rest) is a lower bound.
        let lower = self.size + self.lp_bound();

        let (mark, size) = (self.trail.len(), self.size);
        while let Some(v) = self.max_degree() {
            self.take(v);
        }
        let mut best = self.size;
        self.undo(mark, size);

        let mut used = vec![false; self.adj.len()];
        let mut stack: Vec<Branch> = Vec::new();
        'search: while best > lower {
            if *nodes_left == 0 {
                return (lower, best);
            }
            *nodes_left -= 1;
            self.reduce();
            if self.size + self.greedy_matching(&mut used) < best {
                match self.max_degree() {
                    Some(vertex) => {
                        // First branch: the vertex is in the cover.
                        stack.push(Branch {
                            vertex,
                            mark: self.trail.len(),
                            size: self.size,
                            second: false,
                        });
                        self.take(vertex);
                        continue;
                    }
                    // No edges left and smaller than the incumbent.
                    None => best = self.size,
                }
            }
            while let Some(branch) = stack.last_mut() {
                self.undo(branch.mark, branch.size);
                if branch.second {
                    stack.pop();
                    continue;
                }
                branch.second = true;
                // Second branch: the vertex is not in the cover, so all neighbours are.
                let vertex = branch.vertex;
                for i in 0..self.adj[vertex].len() {
                    let w = self.adj[vertex][i];
                    if self.alive[w] {
                        self.take(w);
                    }
                }
                continue 'search;
            }
            break;
        }
        (best, best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exact(n: usize, edges: &[(u32, u32)]) -> (usize, usize) {
        vertex_cover(n, edges, 1_000_000)
    }

    fn random_graph(seed: u64, n: usize, m: usize) -> Vec<(u32, u32)> {
        let mut s = seed;
        let mut next = move || {
            // splitmix64
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        (0..m)
            .map(|_| ((next() % n as u64) as u32, (next() % n as u64) as u32))
            .collect()
    }

    /// Self-loops fall out naturally: the mask has to contain the vertex.
    fn brute_force(n: usize, edges: &[(u32, u32)]) -> usize {
        (0u32..1 << n)
            .filter(|m| edges.iter().all(|&(u, v)| m & (1 << u | 1 << v) != 0))
            .map(|m| m.count_ones() as usize)
            .min()
            .unwrap()
    }

    #[test]
    fn small_graphs() {
        assert_eq!(exact(0, &[]), (0, 0));
        assert_eq!(exact(5, &[]), (0, 0));
        assert_eq!(exact(2, &[(0, 1)]), (1, 1));
        assert_eq!(exact(4, &[(0, 1), (1, 2), (2, 3)]), (2, 2));
        assert_eq!(exact(3, &[(0, 1), (1, 2), (2, 0)]), (2, 2));
        let star: Vec<_> = (1..7).map(|i| (0, i)).collect();
        assert_eq!(exact(7, &star), (1, 1));
        assert_eq!(exact(5, &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]), (3, 3));
    }

    #[test]
    fn k222() {
        let mut e = Vec::new();
        for u in 0..6 {
            for v in u + 1..6 {
                if u / 2 != v / 2 {
                    e.push((u, v));
                }
            }
        }
        assert_eq!(exact(6, &e), (4, 4));
    }

    #[test]
    fn petersen() {
        let mut e = Vec::new();
        for i in 0..5 {
            e.push((i, (i + 1) % 5));
            e.push((i, i + 5));
            e.push((i + 5, (i + 2) % 5 + 5));
        }
        assert_eq!(exact(10, &e), (6, 6));
    }

    #[test]
    fn duplicates_and_self_loops() {
        let clean = [(0, 1), (1, 2), (2, 0)];
        let dirty = [(1, 0), (0, 1), (1, 2), (2, 1), (2, 0), (0, 2), (0, 1)];
        assert_eq!(exact(3, &dirty), exact(3, &clean));
        assert_eq!(exact(1, &[(0, 0), (0, 0)]), (1, 1));
        assert_eq!(exact(3, &[(0, 0), (0, 1), (1, 2)]), (2, 2));
    }

    #[test]
    fn components_add_up() {
        let e = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)];
        assert_eq!(exact(6, &e), (4, 4));
    }

    #[test]
    fn matches_brute_force() {
        for seed in 0..200u64 {
            let n = 5 + (seed % 12) as usize;
            let m = 1 + (seed * 7 % (3 * n as u64)) as usize;
            let e = random_graph(seed, n, m);
            let best = brute_force(n, &e);
            assert_eq!(exact(n, &e), (best, best), "seed {seed} n {n} {e:?}");
            for limit in [0, 1, 3] {
                let (lo, hi) = vertex_cover(n, &e, limit);
                assert!(lo <= best && best <= hi, "seed {seed} limit {limit}: {lo} {best} {hi}");
            }
        }
    }

    #[test]
    fn node_limit_zero_still_bounds() {
        let e = random_graph(42, 60, 150);
        let (best, best_hi) = exact(60, &e);
        assert_eq!(best, best_hi);
        let (lo, hi) = vertex_cover(60, &e, 0);
        assert!(lo >= 1 && lo <= best && best <= hi, "{lo} {best} {hi}");
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore = "timing test, run with --release")]
    fn large_graph_is_fast() {
        let e = random_graph(7, 3000, 5000);
        let start = std::time::Instant::now();
        let (lo, hi) = vertex_cover(3000, &e, 200_000);
        let took = start.elapsed();
        println!("3000/5000: ({lo}, {hi}) in {took:?}");
        assert!(lo >= 1 && lo <= hi);
        assert!(took.as_secs() < 30, "{took:?}");
    }
}
