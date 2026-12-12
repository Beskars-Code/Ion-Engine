//! Topology of one lattice cell: which of its 12 edges the surface crosses, and
//! how those crossings group into separate pieces of surface.
//!
//! Corner `n` has bit `a` set when it lies on the high side along axis `a`.
//! Edge `4 * a + ob + 2 * oc` runs along axis `a`, offset by `ob` on axis
//! `(a + 1) % 3` and by `oc` on axis `(a + 2) % 3`.

use std::sync::LazyLock;

/// Label of an edge the surface does not cross.
pub(crate) const UNCROSSED: u8 = u8::MAX;

/// The corner an edge starts from; it ends one step along its axis.
pub(crate) const fn edge_start(edge: usize) -> usize {
    let axis = edge / 4;
    let (ob, oc) = (edge & 1, (edge >> 1) & 1);
    ob << ((axis + 1) % 3) | oc << ((axis + 2) % 3)
}

/// Per face, its 4 edges in order around it: edge `i` joins corners `i` and
/// `i + 1` of [`FACE_CORNERS`].
const FACE_EDGES: [[usize; 4]; 6] = face_table().0;
const FACE_CORNERS: [[usize; 4]; 6] = face_table().1;

const fn face_table() -> ([[usize; 4]; 6], [[usize; 4]; 6]) {
    let mut edges = [[0; 4]; 6];
    let mut corners = [[0; 4]; 6];
    let mut face = 0;
    while face < 6 {
        let (axis, side) = (face / 2, face % 2);
        let (g, h) = ((axis + 1) % 3, (axis + 2) % 3);
        // Around the face: (0, 0), (1, 0), (1, 1), (0, 1) in (g, h).
        corners[face] = [
            side << axis,
            side << axis | 1 << g,
            side << axis | 1 << g | 1 << h,
            side << axis | 1 << h,
        ];
        // Along g the next axes are h then this face's axis; along h, the
        // face's axis then g.
        edges[face] = [
            4 * g + 2 * side,
            4 * h + side + 2,
            4 * g + 1 + 2 * side,
            4 * h + side,
        ];
        face += 1;
    }
    (edges, corners)
}

/// Per inside-corner mask (bit `n` set when corner `n` is inside): each crossed
/// edge labeled with the piece of surface it belongs to, numbered from 0, and
/// the piece count.
pub(crate) static PIECES: LazyLock<[([u8; 12], u8); 256]> =
    LazyLock::new(|| std::array::from_fn(|inside| pieces(inside as u8)));

/// Two crossings join when a face links them: on a face with 4 crossings, the
/// pairs around each outside corner, so the inside stays connected across it.
/// Both cells sharing the face apply the rule alike, so neighbors agree on the
/// pieces.
fn pieces(inside: u8) -> ([u8; 12], u8) {
    let corner = |n: usize| inside >> n & 1 == 1;
    let crossed = |edge: usize| {
        let start = edge_start(edge);
        corner(start) != corner(start | 1 << (edge / 4))
    };
    let mut parent: [usize; 12] = std::array::from_fn(|edge| edge);
    let root = |parent: &[usize; 12], mut edge: usize| {
        while parent[edge] != edge {
            edge = parent[edge];
        }
        edge
    };
    for (edges, corners) in FACE_EDGES.iter().zip(&FACE_CORNERS) {
        let cut: Vec<usize> = edges.iter().copied().filter(|&e| crossed(e)).collect();
        let links: Vec<(usize, usize)> = match cut.as_slice() {
            [a, b] => vec![(*a, *b)],
            [_, _, _, _] => (0..4)
                .filter(|&i| !corner(corners[i]))
                .map(|i| (edges[(i + 3) % 4], edges[i]))
                .collect(),
            _ => Vec::new(),
        };
        for (a, b) in links {
            let (ra, rb) = (root(&parent, a), root(&parent, b));
            parent[ra] = rb;
        }
    }
    let mut labels = [UNCROSSED; 12];
    let mut count = 0;
    for edge in 0..12 {
        if !crossed(edge) {
            continue;
        }
        let first = (0..12).find(|&e| crossed(e) && root(&parent, e) == root(&parent, edge));
        let first = first.expect("an edge shares its own root");
        if first == edge {
            labels[edge] = count;
            count += 1;
        } else {
            labels[edge] = labels[first];
        }
    }
    (labels, count)
}
