//! The model in one space: every polygon and every split plane taken through its subobject's
//! chain of matrices into the root's space, with all joints at rest. Order between a child
//! subobject and its parent's polygons can only be judged there.

use crate::Model;

type V = [f64; 3];

/// p -> a * p + t
#[derive(Clone, Copy)]
struct Affine {
    a: [[f64; 3]; 3],
    t: V,
}

const IDENTITY: Affine = Affine { a: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], t: [0.0; 3] };

impl Affine {
    fn point(&self, p: &V) -> V {
        [0, 1, 2].map(|i| self.a[i][0] * p[0] + self.a[i][1] * p[1] + self.a[i][2] * p[2] + self.t[i])
    }

    /// `self` after `inner`.
    fn after(&self, inner: &Affine) -> Affine {
        let a = [0, 1, 2].map(|i| [0, 1, 2].map(|j| (0..3).map(|k| self.a[i][k] * inner.a[k][j]).sum()));
        Affine { a, t: self.point(&inner.t) }
    }

    /// The plane n.p + d = 0 after the map, with a unit normal. A zero plane stays zero.
    fn plane(&self, pl: &[f64; 4]) -> [f64; 4] {
        let a = &self.a;
        // inverse transpose = cofactors / determinant
        let cof = |i: usize, j: usize| a[(i + 1) % 3][(j + 1) % 3] * a[(i + 2) % 3][(j + 2) % 3] - a[(i + 1) % 3][(j + 2) % 3] * a[(i + 2) % 3][(j + 1) % 3];
        let det = a[0][0] * cof(0, 0) + a[0][1] * cof(0, 1) + a[0][2] * cof(0, 2);
        let n = [0, 1, 2].map(|i| (cof(i, 0) * pl[0] + cof(i, 1) * pl[1] + cof(i, 2) * pl[2]) / det);
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if l == 0.0 {
            return [0.0; 4];
        }
        [n[0] / l, n[1] / l, n[2] / l, (pl[3] - (n[0] * self.t[0] + n[1] * self.t[1] + n[2] * self.t[2])) / l]
    }
}

pub(crate) struct World {
    /// Calls into other subobjects are followed: the model says where the subobjects are.
    pub follow: bool,
    /// Per polygon: its corners.
    pub pts: Vec<Vec<V>>,
    /// Per polygon: its stored plane.
    pub plane: Vec<[f64; 4]>,
    /// Per polygon: the subobject whose node lists hold it (`usize::MAX`: none).
    pub poly_sub: Vec<usize>,
    /// Per subobject: how much longer a length can get on the way into the root's space. 1 for a
    /// rotation. shortcut: the longest image of an axis, too short for a sheared basis.
    pub stretch: Vec<f64>,
    /// Per node: the plane of a split node, n.p + d = 0 (the traversal's d sign applied).
    pub node_plane: Vec<[f64; 4]>,
    pub errors: Vec<String>,
}

impl World {
    pub fn new(m: &Model, plane_d_sign: i32) -> World {
        let (q, n, s_count) = (m.poly_plane.len(), m.node_type.len(), m.subobj_node.len());
        let mut errors = Vec::new();
        let mut follow = !m.subobj_matrix.is_empty();
        if follow && (m.subobj_matrix.len() != s_count || m.subobj_parent.len() != s_count) {
            errors.push("subobj_parent and subobj_matrix need one entry per subobject".to_string());
            follow = false;
        }
        let mut to_root = vec![IDENTITY; s_count];
        for s in 0..if follow { s_count } else { 0 } {
            let (x, parent) = (m.subobj_matrix[s].map(|v| v as f64), m.subobj_parent[s]);
            let own = Affine { a: [[x[0], x[1], x[2]], [x[4], x[5], x[6]], [x[8], x[9], x[10]]], t: [x[3], x[7], x[11]] };
            if parent >= s as i32 {
                errors.push(format!("subobject {s}: parent {parent} does not come first"));
            } else if parent >= 0 {
                to_root[s] = to_root[parent as usize].after(&own);
            }
            // a root's own matrix is not applied: the file stores none
            if !to_root[s].plane(&[1.0, 0.0, 0.0, 0.0]).iter().all(|v| v.is_finite()) {
                errors.push(format!("subobject {s}: its matrix cannot be inverted"));
                to_root[s] = IDENTITY;
            }
        }
        // the node chunk is one block per subobject, led by its subobj node
        let (mut cur, mut node_sub, mut poly_sub) = (usize::MAX, vec![usize::MAX; n], vec![usize::MAX; q]);
        for i in 0..n {
            if m.node_type[i] == 4 {
                cur = m.node_a[i] as usize;
            }
            node_sub[i] = cur;
            for &p in &m.node_list[m.node_list_start[i] as usize..m.node_list_start[i + 1] as usize] {
                if (p as usize) < q {
                    poly_sub[p as usize] = cur;
                }
            }
        }
        let map = |s: usize| to_root.get(s).unwrap_or(&IDENTITY);
        let pts = (0..q)
            .map(|p| {
                let (a, b) = (m.poly_loop_start[p] as usize, m.poly_loop_start[p + 1] as usize);
                m.loop_vertex[a..b].iter().map(|&v| map(poly_sub[p]).point(&m.vertices[v as usize].map(|x| x as f64))).collect()
            })
            .collect();
        let plane = (0..q).map(|p| map(poly_sub[p]).plane(&m.poly_plane[p].map(|x| x as f64))).collect();
        let node_plane = (0..n)
            .map(|i| {
                let f = m.node_plane[i];
                map(node_sub[i]).plane(&[f[0] as f64, f[1] as f64, f[2] as f64, (f[3] * plane_d_sign as f32) as f64])
            })
            .collect();
        let stretch = to_root.iter().map(|m| (0..3).map(|j| (0..3).map(|i| m.a[i][j].powi(2)).sum::<f64>().sqrt()).fold(0.0, f64::max)).collect();
        World { follow, pts, plane, poly_sub, stretch, node_plane, errors }
    }
}
