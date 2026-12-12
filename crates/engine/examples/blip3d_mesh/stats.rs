//! Topology numbers of a mesh: open, crowded and misoriented edges, connected
//! pieces, and the sign of the enclosed volume.

use ion_mesh::Mesh;

pub fn summary(label: &str, mesh: &Mesh) -> String {
    // Each half-edge as (low vertex, high vertex, runs low to high).
    let mut edges: Vec<(u32, u32, bool)> = mesh
        .triangles
        .iter()
        .flat_map(|t| (0..3).map(move |c| (t[c], t[(c + 1) % 3])))
        .map(|(a, b)| (a.min(b), a.max(b), a < b))
        .collect();
    edges.sort_unstable();
    let (mut boundary, mut non_manifold, mut misoriented) = (0, 0, 0);
    for group in edges.chunk_by(|x, y| (x.0, x.1) == (y.0, y.1)) {
        match group {
            [_] => boundary += 1,
            [x, y] => misoriented += usize::from(x.2 == y.2),
            _ => non_manifold += 1,
        }
    }
    format!(
        "{label}: {} triangles, {} vertices, {boundary} boundary edges, {non_manifold} non-manifold edges, {misoriented} misoriented edges, {} components, volume {:+.5}",
        mesh.triangles.len(),
        mesh.positions.len(),
        components(mesh),
        volume(mesh),
    )
}

/// Pieces whose triangles connect through shared vertices.
fn components(mesh: &Mesh) -> usize {
    let mut parent: Vec<u32> = (0..mesh.positions.len() as u32).collect();
    fn root(parent: &mut [u32], mut v: u32) -> u32 {
        while parent[v as usize] != v {
            parent[v as usize] = parent[parent[v as usize] as usize];
            v = parent[v as usize];
        }
        v
    }
    for t in &mesh.triangles {
        let first = root(&mut parent, t[0]);
        for &v in &t[1..] {
            let other = root(&mut parent, v);
            parent[other as usize] = first;
        }
    }
    let mut roots: Vec<u32> = mesh
        .triangles
        .iter()
        .map(|t| root(&mut parent, t[0]))
        .collect();
    roots.sort_unstable();
    roots.dedup();
    roots.len()
}

/// Signed enclosed volume: positive when the faces wind outward.
fn volume(mesh: &Mesh) -> f64 {
    let p = |v: u32| mesh.positions[v as usize].map(f64::from);
    mesh.triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(p);
            let cross = [
                b[1] * c[2] - b[2] * c[1],
                b[2] * c[0] - b[0] * c[2],
                b[0] * c[1] - b[1] * c[0],
            ];
            (a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2]) / 6.0
        })
        .sum()
}
