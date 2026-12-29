//! Measure-only counters for the experiments of core.md 7.3, switched on by `params.census`:
//! each says how much one idea could save on the tree that was built anyway and changes no
//! tree. Also the plane sweep those counters share with `params.sweep_planes`.

use crate::geom::{Geo, Poly, V3, dot};

/// What a wider family of split planes would have offered at the nodes that cut something.
#[derive(Clone, Debug, Default)]
pub struct Sweep {
    /// Nodes where the family holds a plane that cuts fewer faces than the chosen one.
    pub cheaper_nodes: usize,
    /// Of those, nodes where it holds a plane that cuts nothing.
    pub zero_nodes: usize,
    /// Cuts saved at those nodes, counted at the node only (nothing is known about its children).
    pub cuts_saved: usize,
    /// The same, but counting only cuts of faces that do not touch the face that gave the
    /// chosen plane. A face that touches it has to be cut on that line sooner or later.
    pub saved_untouching: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Census {
    pub on: bool,
    /// Split nodes of the final tree, those whose plane cut something, and the cuts.
    pub split_nodes: usize,
    pub cutting_nodes: usize,
    pub cuts: usize,
    /// Idea 2, one subtree per cycle group: nodes whose set holds more than one cyclic group,
    /// and cuts of faces outside the group of the face that gave the plane.
    pub multi_group_nodes: usize,
    pub cuts_other_group: usize,
    /// Idea 3: planes parallel to a face of the node, and planes along 13 fixed directions.
    pub offset: Sweep,
    pub fixed: Sweep,
    /// Idea 4: minimum vertex cover of the touching pairs, as (lower, upper) bound.
    pub cover: (usize, usize),
    /// Idea 5: one row per plane that lookahead rated: faces to partition, is greedy's pick,
    /// cut bytes, cuts, conflict edges broken, imbalance, rollout cost, was chosen.
    pub picks: Vec<[u64; 8]>,
    /// Seconds in: conflict graph, rest of the node analysis, plane choice, partition.
    pub seconds: [f64; 4],
}

impl Census {
    pub fn add(&mut self, o: &Census) {
        self.split_nodes += o.split_nodes;
        self.cutting_nodes += o.cutting_nodes;
        self.cuts += o.cuts;
        self.multi_group_nodes += o.multi_group_nodes;
        self.cuts_other_group += o.cuts_other_group;
        for (a, b) in [(&mut self.offset, &o.offset), (&mut self.fixed, &o.fixed)] {
            a.cheaper_nodes += b.cheaper_nodes;
            a.zero_nodes += b.zero_nodes;
            a.cuts_saved += b.cuts_saved;
            a.saved_untouching += b.saved_untouching;
        }
        self.cover = (self.cover.0 + o.cover.0, self.cover.1 + o.cover.1);
        self.picks.extend_from_slice(&o.picks);
        for k in 0..4 {
            self.seconds[k] += o.seconds[k];
        }
    }
}

/// Fewest faces a plane with a given normal cuts, over all its offsets. `spans`: per face its
/// range along the normal, already shrunk by its band, and whether it is on a cycle. Only
/// offsets with a whole cyclic face on each side count, so both children get smaller.
pub fn sweep(spans: &[(f64, f64, bool)]) -> Option<usize> {
    let below = spans.iter().filter(|s| s.2).map(|s| s.1).fold(f64::INFINITY, f64::min);
    let above = spans.iter().filter(|s| s.2).map(|s| s.0).fold(f64::NEG_INFINITY, f64::max);
    let (mut los, mut his): (Vec<f64>, Vec<f64>) = spans.iter().filter(|s| s.0 < s.1).map(|s| (s.0, s.1)).unzip();
    los.sort_by(f64::total_cmp);
    his.sort_by(f64::total_cmp);
    // the count changes only at span ends, and a face is not cut by a plane at its own end
    spans
        .iter()
        .flat_map(|s| [s.0, s.1])
        .filter(|&t| t >= below && t <= above)
        .map(|t| los.partition_point(|&lo| lo < t) - his.partition_point(|&hi| hi <= t))
        .min()
}

/// The offset along a normal at which a plane cuts no face and splits the faces most evenly,
/// with a whole cyclic face on each side; `spans` as for `sweep`. The middle of a gap if
/// there is one, else a point where spans only touch.
///
/// The simpler version, with a third sort and three binary searches per offset: the
/// `reference` of the test `gap_finds_what_the_sorted_search_found`, and commit d123e98.
pub fn gap(spans: &[(f64, f64, bool)]) -> Option<f64> {
    let below = spans.iter().filter(|s| s.2).map(|s| s.1).fold(f64::INFINITY, f64::min);
    let above = spans.iter().filter(|s| s.2).map(|s| s.0).fold(f64::NEG_INFINITY, f64::max);
    // no offset has a whole cyclic face on each side (often so: this saves the sorting)
    if !(below <= above) {
        return None;
    }
    let (mut los, mut his): (Vec<f64>, Vec<f64>) = spans.iter().filter(|s| s.0 < s.1).map(|s| (s.0, s.1)).unzip();
    los.sort_by(f64::total_cmp);
    his.sort_by(f64::total_cmp);
    // the span ends in order: a merge of the two sorted lists
    let (mut ends, mut i, mut j) = (Vec::with_capacity(los.len() + his.len()), 0, 0);
    while i < los.len() || j < his.len() {
        let t = if j == his.len() || (i < los.len() && los[i].total_cmp(&his[j]).is_le()) {
            i += 1;
            los[i - 1]
        } else {
            j += 1;
            his[j - 1]
        };
        if t >= below && t <= above {
            ends.push(t);
        }
    }
    ends.dedup();
    // (imbalance, at a span end, offset): a gap's middle wins over its ends. The offsets come in
    // rising order, so the counts of spans starting below and ending at or below each offset
    // grow: two pointers count them.
    let rate = |offsets: &mut dyn Iterator<Item = f64>, end: bool| {
        let (mut started, mut ended) = (0, 0);
        let mut best = None;
        for t in offsets {
            while started < los.len() && los[started] < t {
                started += 1;
            }
            while ended < his.len() && his[ended] <= t {
                ended += 1;
            }
            // as many spans started below t as ended at or below it: none runs across t
            let r = (started == ended).then_some((ended.abs_diff(los.len() - started), end, t));
            best = [best, r].into_iter().flatten().min_by(|a: &(usize, bool, f64), b| (a.0, a.1).cmp(&(b.0, b.1)).then(a.2.total_cmp(&b.2)));
        }
        best
    };
    let middle = rate(&mut ends.windows(2).map(|w| 0.5 * (w[0] + w[1])), false);
    let end = rate(&mut ends.iter().copied(), true);
    [middle, end].into_iter().flatten().min_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)).then(a.2.total_cmp(&b.2))).map(|r| r.2)
}

/// The 13 directions of a cube's axes, face diagonals and space diagonals.
pub fn fixed_directions() -> Vec<V3> {
    let mut out = Vec::new();
    for x in -1i32..=1 {
        for y in -1i32..=1 {
            for z in -1i32..=1 {
                // one of each opposite pair: the first non-zero component is positive
                if [x, y, z].into_iter().find(|&c| c != 0) == Some(1) {
                    let l = ((x * x + y * y + z * z) as f64).sqrt();
                    out.push([x as f64 / l, y as f64 / l, z as f64 / l]);
                }
            }
        }
    }
    out
}

/// Span of a face along `n`, shrunk by `w` at both ends.
pub fn span(geo: &Geo, p: &Poly, n: &V3, w: f64) -> (f64, f64) {
    let pos = geo.points(p);
    let (lo, hi) = p.verts.iter().map(|&v| dot(n, &pos[v as usize])).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), s| (lo.min(s), hi.max(s)));
    (lo + w, hi - w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sweep_finds_the_offset_that_cuts_least_between_two_cyclic_faces() {
        assert_eq!(sweep(&[(0.0, 1.0, true), (2.0, 3.0, true)]), Some(0));
        // nested spans: no offset has a whole cyclic face on each side
        assert_eq!(sweep(&[(0.0, 3.0, true), (1.0, 2.0, true)]), None);
        // a face across the gap is cut wherever the plane goes
        assert_eq!(sweep(&[(0.0, 1.0, true), (0.5, 2.5, false), (2.0, 3.0, true)]), Some(1));
        // a face thinner than its band is never cut
        assert_eq!(sweep(&[(0.0, 1.0, true), (1.5, 1.4, false), (2.0, 3.0, true)]), Some(0));
        assert_eq!(fixed_directions().len(), 13);
        // the plane goes to the middle of the gap that splits most evenly and cuts nothing
        assert_eq!(gap(&[(0.0, 1.0, true), (2.0, 3.0, true)]), Some(1.5));
        assert_eq!(gap(&[(0.0, 1.0, true), (2.0, 3.0, false), (4.0, 5.0, false), (6.0, 7.0, true)]), Some(3.5));
        assert_eq!(gap(&[(0.0, 3.0, true), (1.0, 2.0, true)]), None);
        assert_eq!(gap(&[(0.0, 1.0, true), (0.5, 2.5, false), (2.0, 3.0, true)]), None);
        // spans that only touch leave one point
        assert_eq!(gap(&[(0.0, 1.0, true), (1.0, 2.0, true)]), Some(1.0));
    }

    #[test]
    fn gap_finds_what_the_sorted_search_found() {
        // `gap` as it was, with a sort for the ends and three binary searches per offset
        let reference = |spans: &[(f64, f64, bool)]| -> Option<f64> {
            let below = spans.iter().filter(|s| s.2).map(|s| s.1).fold(f64::INFINITY, f64::min);
            let above = spans.iter().filter(|s| s.2).map(|s| s.0).fold(f64::NEG_INFINITY, f64::max);
            let (mut los, mut his): (Vec<f64>, Vec<f64>) = spans.iter().filter(|s| s.0 < s.1).map(|s| (s.0, s.1)).unzip();
            los.sort_by(f64::total_cmp);
            his.sort_by(f64::total_cmp);
            let mut ends: Vec<f64> = los.iter().chain(&his).copied().filter(|&t| t >= below && t <= above).collect();
            ends.sort_by(f64::total_cmp);
            ends.dedup();
            let middles: Vec<f64> = ends.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
            let rate = |t: f64, end: bool| {
                let (under, over) = (his.partition_point(|&hi| hi <= t), los.len() - los.partition_point(|&lo| lo < t));
                (los.partition_point(|&lo| lo < t) == under).then_some((under.abs_diff(over), end, t))
            };
            middles.iter().filter_map(|&t| rate(t, false)).chain(ends.iter().filter_map(|&t| rate(t, true)))
                .min_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)).then(a.2.total_cmp(&b.2))).map(|r| r.2)
        };
        // spans on a coarse grid, so that ends coincide, spans touch and some are thinner than their band
        let mut rng = crate::strategy::Rng(7);
        let mut found = 0;
        for _ in 0..20_000 {
            let n = 1 + rng.next() as usize % 12;
            let spans: Vec<(f64, f64, bool)> = (0..n)
                .map(|_| {
                    let lo = (rng.next() % 9) as f64 - 4.0;
                    (lo, lo + (rng.next() % 5) as f64 - 1.0, rng.next() % 3 > 0)
                })
                .collect();
            let want = reference(&spans);
            found += want.is_some() as usize;
            assert_eq!(gap(&spans).map(f64::to_bits), want.map(f64::to_bits), "{spans:?}");
        }
        assert!(found > 1000, "too few spans with a gap: {found}");
    }
}
