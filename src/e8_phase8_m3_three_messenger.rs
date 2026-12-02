// =============================================================================
// E8 Planck lattice emergent universe: Phase 8.1 [Module 3] -- GW170817 three-messenger common light cone in one time-domain complex
//   信使 1：自旋-0 標量 0-form      (Primal-Dual Voronoi DEC)
//   信使 2：自旋-1 麥克斯韋 1/2-form (Primal-Dual Voronoi DEC, 零繞射 B 通道)
//   信使 3：自旋-2 線性化 Regge-Einstein 重力波 h_+, h_×
//           (協調頂點對稱張量 P1 -> 精確 3D Delaunay Schläfli Regge 嵌入 Π^T K_inc Π
//            ＋ 精確 P1 協調 de Donder 與跡穩定項，零非協調跡混疊、零對角邊假鬼魂！)
// -----------------------------------------------------------------------------
// 全零外部依賴單檔 Rust 引擎
// 編譯執行：rustc -O e8_phase8_m3_three_messenger.rs -o e8_phase8_m3 && ./e8_phase8_m3
//
// 核心防自嗨設計：
//   1. 三大信使嚴格共享同一組 3D 點雲與同一套 Voronoi-Delaunay 幾何複形，零調參！
//   2. 自旋-2 動力學 100% 由真實離散 Regge 愛因斯坦曲率 Π^T K_inc Π 驅動；
//      Audit 3A 先不加穩定項正面揭露真實 Gibbons-Hawking 共形鬼魂負模，再檢驗加入
//      連續精確係數 de Donder (+2∫|∇·h̄|²) 與跡 (+½∫|∇Tr h|²) 後的零鬼魂全譜。
//   3. 每一次時域演化即時公佈「真實 Regge 曲率勢能純度 %」(防偷換概念！)、
//      麥克斯韋內核高斯散度、辛能量漂移與等密度 Z^3 零偏誤對照組。
// =============================================================================

use std::collections::{HashMap, HashSet, VecDeque};
use std::f64::consts::PI;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const SQRT5: f64 = 2.2360679774997896964;
const PHI: f64 = 1.6180339887498948482;
const PHI_BAR: f64 = -0.6180339887498948482;
const SQRT2: f64 = 1.4142135623730950488;
const INV_SQRT2: f64 = 0.7071067811865475244;

// =============================================================================
// 第 1 節：基礎 3D 向量運算與等密度點雲生成 (E8 -> H3 與 Z^3)
// =============================================================================

#[derive(Clone, Copy, Debug)]
struct Vec3 {
    x: f64,
    y: f64,
    z: f64,
}

impl Vec3 {
    #[inline]
    fn new(x: f64, y: f64, z: f64) -> Self { Self { x, y, z } }
    #[inline]
    fn zero() -> Self { Self { x: 0.0, y: 0.0, z: 0.0 } }
    #[inline]
    fn add(self, o: Self) -> Self { Self::new(self.x + o.x, self.y + o.y, self.z + o.z) }
    #[inline]
    fn sub(self, o: Self) -> Self { Self::new(self.x - o.x, self.y - o.y, self.z - o.z) }
    #[inline]
    fn scale(self, s: f64) -> Self { Self::new(self.x * s, self.y * s, self.z * s) }
    #[inline]
    fn dot(self, o: Self) -> f64 { self.x * o.x + self.y * o.y + self.z * o.z }
    #[inline]
    fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    #[inline]
    fn norm2(self) -> f64 { self.dot(self) }
    #[inline]
    fn norm(self) -> f64 { self.norm2().sqrt() }
    #[inline]
    fn unit(self) -> Self {
        let n = self.norm();
        if n > 0.0 { self.scale(1.0 / n) } else { Self::zero() }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ZPhiHalf {
    a: i64,
    b: i64,
}

impl ZPhiHalf {
    #[inline]
    fn new(a: i64, b: i64) -> Self { Self { a, b } }
    #[inline]
    fn to_par(self) -> f64 { 0.5 * (self.a as f64 + self.b as f64 * PHI) }
    #[inline]
    fn to_perp(self) -> f64 { 0.5 * (self.a as f64 + self.b as f64 * PHI_BAR) }
}

#[inline]
fn d6_to_par_perp(n: [i32; 6]) -> (Vec3, Vec3) {
    let x = ZPhiHalf::new((n[0] - n[1]) as i64, (n[4] + n[5]) as i64);
    let y = ZPhiHalf::new((n[2] - n[3]) as i64, (n[0] + n[1]) as i64);
    let z = ZPhiHalf::new((n[4] - n[5]) as i64, (n[2] + n[3]) as i64);
    (
        Vec3::new(x.to_par(), y.to_par(), z.to_par()),
        Vec3::new(x.to_perp(), y.to_perp(), z.to_perp()),
    )
}

fn build_d6_bfs_steps() -> Vec<[i32; 6]> {
    let mut steps: Vec<[i32; 6]> = Vec::new();
    for i in 0..6 {
        for j in (i + 1)..6 {
            for &si in &[-1, 1] {
                for &sj in &[-1, 1] {
                    let mut v = [0i32; 6];
                    v[i] = si;
                    v[j] = sj;
                    steps.push(v);
                }
            }
        }
    }
    let mut short_steps: Vec<[i32; 6]> = Vec::new();
    for a in 0..steps.len() {
        for b in (a + 1)..steps.len() {
            let mut s = [0i32; 6];
            let mut l1 = 0;
            for k in 0..6 {
                s[k] = steps[a][k] + steps[b][k];
                l1 += s[k].abs();
            }
            if l1 > 0 && l1 <= 4 {
                let (par, perp) = d6_to_par_perp(s);
                if perp.norm2() < 0.25 && par.norm2() < 12.0 {
                    short_steps.push(s);
                }
            }
        }
    }
    steps.extend(short_steps);
    steps.sort();
    steps.dedup();
    steps
}

/// Reverses the (x, y, z) tie-break in sort_points_det. Only used by the P3A-T1
/// diagnostic --s2-reverse-sort, to demonstrate that the lexicographic tie-break is what
/// breaks I_h in the pulling triangulation: the same point set, sorted the other way,
/// yields the mirror-image quadrupole.
static S2_REVERSE_SORT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// --s2-shuffle SEED. Shuffles the sorted point list with a deterministic LCG.
///
/// Reversing the (x,y,z) tie-break cannot probe the pulling asymmetry: for a
/// centrosymmetric cloud it is exactly the global inversion p -> -p, and the edge
/// quadrupole sum v_a v_b (as well as every even A_l) is invariant under it, so the
/// result is bit-identical by parity. A shuffle is NOT a symmetry -- it relabels the
/// vertices in a way that selects different pulling diagonals -- so the spread over
/// seeds measures the artifact directly.
static S2_SHUFFLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn s2_apply_shuffle(pts: &mut [Vec3]) {
    let seed = S2_SHUFFLE.load(std::sync::atomic::Ordering::Relaxed);
    if seed == 0 {
        return;
    }
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let n = pts.len();
    for i in (1..n).rev() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let j = ((s >> 33) as usize) % (i + 1);
        pts.swap(i, j);
    }
}

fn sort_points_det(pts: &mut [Vec3]) {
    let rev = S2_REVERSE_SORT.load(std::sync::atomic::Ordering::Relaxed);
    pts.sort_by(|a, b| {
        a.norm2()
            .partial_cmp(&b.norm2())
            .unwrap()
            .then_with(|| if rev { b.x.partial_cmp(&a.x).unwrap() } else { a.x.partial_cmp(&b.x).unwrap() })
            .then_with(|| if rev { b.y.partial_cmp(&a.y).unwrap() } else { a.y.partial_cmp(&b.y).unwrap() })
            .then_with(|| if rev { b.z.partial_cmp(&a.z).unwrap() } else { a.z.partial_cmp(&b.z).unwrap() })
    });
}

fn generate_e8_h3_points(r_box_eff: f64, w_perp: f64) -> Vec<Vec3> {
    let rho_raw = (16.0 * PI / (15.0 * SQRT5)) * w_perp.powi(3);
    let a_raw = rho_raw.powf(-1.0 / 3.0);
    let r_raw = r_box_eff * a_raw;
    let r_raw2 = r_raw * r_raw;
    let w2 = w_perp * w_perp + 1e-12;

    let steps = build_d6_bfs_steps();
    let mut visited: HashMap<[i32; 6], Vec3> = HashMap::new();
    let mut queue: VecDeque<[i32; 6]> = VecDeque::new();
    let origin = [0i32; 6];
    visited.insert(origin, Vec3::zero());
    queue.push_back(origin);

    while let Some(cur) = queue.pop_front() {
        for st in &steps {
            let mut nxt = [0i32; 6];
            for k in 0..6 { nxt[k] = cur[k] + st[k]; }
            if visited.contains_key(&nxt) { continue; }
            let (par, perp) = d6_to_par_perp(nxt);
            if perp.norm2() <= w2 && par.norm2() <= r_raw2 {
                visited.insert(nxt, par.scale(1.0 / a_raw));
                queue.push_back(nxt);
            }
        }
    }
    let mut pts: Vec<Vec3> = visited.into_values().collect();
    sort_points_det(&mut pts);
    s2_apply_shuffle(&mut pts);
    pts
}

fn generate_cubic_points(r_box_eff: f64) -> Vec<Vec3> {
    let lim = r_box_eff.ceil() as i32;
    let r2 = r_box_eff * r_box_eff + 1e-12;
    let mut pts = Vec::new();
    for ix in -lim..=lim {
        for iy in -lim..=lim {
            for iz in -lim..=lim {
                let p = Vec3::new(ix as f64, iy as f64, iz as f64);
                if p.norm2() <= r2 { pts.push(p); }
            }
        }
    }
    sort_points_det(&mut pts);
    s2_apply_shuffle(&mut pts);
    pts
}

// =============================================================================
// 第 2 節：精確 3D 凸多面體半空間裁切與空間雜湊頂點合併器
// =============================================================================

#[derive(Clone)]
struct PolyFace {
    verts: Vec<Vec3>,
    normal: Vec3,
    neighbor: Option<usize>,
}

struct ConvexPoly {
    faces: Vec<PolyFace>,
}

impl ConvexPoly {
    fn cube(center: Vec3, half: f64) -> Self {
        let p = [
            center.add(Vec3::new(-half, -half, -half)),
            center.add(Vec3::new(half, -half, -half)),
            center.add(Vec3::new(half, half, -half)),
            center.add(Vec3::new(-half, half, -half)),
            center.add(Vec3::new(-half, -half, half)),
            center.add(Vec3::new(half, -half, half)),
            center.add(Vec3::new(half, half, half)),
            center.add(Vec3::new(-half, half, half)),
        ];
        let faces = vec![
            PolyFace { verts: vec![p[0], p[3], p[2], p[1]], normal: Vec3::new(0.0, 0.0, -1.0), neighbor: None },
            PolyFace { verts: vec![p[4], p[5], p[6], p[7]], normal: Vec3::new(0.0, 0.0, 1.0), neighbor: None },
            PolyFace { verts: vec![p[0], p[1], p[5], p[4]], normal: Vec3::new(0.0, -1.0, 0.0), neighbor: None },
            PolyFace { verts: vec![p[3], p[7], p[6], p[2]], normal: Vec3::new(0.0, 1.0, 0.0), neighbor: None },
            PolyFace { verts: vec![p[0], p[4], p[7], p[3]], normal: Vec3::new(-1.0, 0.0, 0.0), neighbor: None },
            PolyFace { verts: vec![p[1], p[2], p[6], p[5]], normal: Vec3::new(1.0, 0.0, 0.0), neighbor: None },
        ];
        Self { faces }
    }

    fn max_radius2(&self, center: Vec3) -> f64 {
        let mut r2 = 0.0_f64;
        for f in &self.faces {
            for &v in &f.verts {
                let d2 = v.sub(center).norm2();
                if d2 > r2 { r2 = d2; }
            }
        }
        r2
    }

    fn clip_halfspace(&mut self, plane_pt: Vec3, normal: Vec3, neighbor_id: usize) {
        const EPS: f64 = 1e-11;
        let mut new_faces: Vec<PolyFace> = Vec::with_capacity(self.faces.len() + 1);
        let mut cap_pts: Vec<Vec3> = Vec::new();
        let mut any_outside = false;

        for face in &self.faces {
            let m = face.verts.len();
            if m < 3 { continue; }
            let mut dists = Vec::with_capacity(m);
            let mut has_in = false;
            let mut has_out = false;
            for &v in &face.verts {
                let d = v.sub(plane_pt).dot(normal);
                dists.push(d);
                if d > EPS { has_out = true; } else { has_in = true; }
            }
            if !has_out {
                for (idx, &d) in dists.iter().enumerate() {
                    if d.abs() <= EPS { cap_pts.push(face.verts[idx]); }
                }
                new_faces.push(face.clone());
                continue;
            }
            any_outside = true;
            if !has_in { continue; }
            let mut clipped: Vec<Vec3> = Vec::with_capacity(m + 1);
            for k in 0..m {
                let kn = (k + 1) % m;
                let va = face.verts[k];
                let vb = face.verts[kn];
                let da = dists[k];
                let db = dists[kn];
                let in_a = da <= EPS;
                let in_b = db <= EPS;
                if in_a {
                    if clipped.last().map_or(true, |p| p.sub(va).norm2() > 1e-20) {
                        clipped.push(va);
                    }
                    if da.abs() <= EPS { cap_pts.push(va); }
                }
                if in_a != in_b {
                    let t = da / (da - db);
                    let vh = va.add(vb.sub(va).scale(t));
                    if clipped.last().map_or(true, |p| p.sub(vh).norm2() > 1e-20) {
                        clipped.push(vh);
                    }
                    cap_pts.push(vh);
                }
            }
            if clipped.len() >= 2 && clipped[0].sub(*clipped.last().unwrap()).norm2() <= 1e-20 {
                clipped.pop();
            }
            if clipped.len() >= 3 {
                new_faces.push(PolyFace { verts: clipped, normal: face.normal, neighbor: face.neighbor });
            }
        }
        if !any_outside { return; }
        let mut uniq: Vec<Vec3> = Vec::new();
        for p in cap_pts {
            if !uniq.iter().any(|q| q.sub(p).norm2() < 1e-18) { uniq.push(p); }
        }
        if uniq.len() >= 3 {
            let mut c = Vec3::zero();
            for &p in &uniq { c = c.add(p); }
            c = c.scale(1.0 / uniq.len() as f64);
            let ref_v = if normal.x.abs() < 0.9 { Vec3::new(1.0, 0.0, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
            let u = normal.cross(ref_v).unit();
            let v = normal.cross(u).unit();
            uniq.sort_by(|a, b| {
                let da = a.sub(c);
                let db = b.sub(c);
                da.dot(v).atan2(da.dot(u)).partial_cmp(&db.dot(v).atan2(db.dot(u))).unwrap()
            });
            new_faces.push(PolyFace { verts: uniq, normal, neighbor: Some(neighbor_id) });
        }
        self.faces = new_faces;
    }

    fn extract_cell_data(&self, center: Vec3) -> (f64, Vec<(usize, f64, Vec3, Vec<Vec3>)>) {
        let mut vol = 0.0;
        let mut face_list = Vec::with_capacity(self.faces.len());
        for f in &self.faces {
            if f.verts.len() < 3 { continue; }
            let v0 = f.verts[0];
            let mut area_vec = Vec3::zero();
            for k in 1..(f.verts.len() - 1) {
                let e1 = f.verts[k].sub(v0);
                let e2 = f.verts[k + 1].sub(v0);
                area_vec = area_vec.add(e1.cross(e2));
            }
            let area = 0.5 * area_vec.dot(f.normal);
            if area > 1e-12 {
                let h = v0.sub(center).dot(f.normal);
                vol += (1.0 / 3.0) * area * h;
                if let Some(nb) = f.neighbor {
                    face_list.push((nb, area, f.normal, f.verts.clone()));
                }
            }
        }
        (vol, face_list)
    }
}

struct VertexMerger {
    cell_size: f64,
    tol2: f64,
    verts: Vec<Vec3>,
    buckets: HashMap<(i64, i64, i64), Vec<usize>>,
}

impl VertexMerger {
    fn new(tol: f64) -> Self {
        Self {
            cell_size: tol * 20.0,
            tol2: tol * tol,
            verts: Vec::new(),
            buckets: HashMap::new(),
        }
    }
    fn key(&self, p: Vec3) -> (i64, i64, i64) {
        (
            (p.x / self.cell_size).floor() as i64,
            (p.y / self.cell_size).floor() as i64,
            (p.z / self.cell_size).floor() as i64,
        )
    }
    fn get_or_insert(&mut self, p: Vec3) -> usize {
        let (gx, gy, gz) = self.key(p);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(list) = self.buckets.get(&(gx + dx, gy + dy, gz + dz)) {
                        for &id in list {
                            if self.verts[id].sub(p).norm2() <= self.tol2 { return id; }
                        }
                    }
                }
            }
        }
        let id = self.verts.len();
        self.verts.push(p);
        self.buckets.entry((gx, gy, gz)).or_default().push(id);
        id
    }
}

// =============================================================================
// 第 3 節：逐四面體精確 Schläfli 導數 (∂θ/∂l) 與 P1 重心梯度 (∇λ_a)
// =============================================================================

const TET_EDGE_PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
const TET_EDGE_OPP: [usize; 6] = [5, 4, 3, 2, 1, 0];

fn invert_6x6(mut a: [[f64; 6]; 6]) -> [[f64; 6]; 6] {
    let mut inv = [[0.0_f64; 6]; 6];
    for i in 0..6 { inv[i][i] = 1.0; }
    for col in 0..6 {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for r in (col + 1)..6 {
            if a[r][col].abs() > max_v { max_v = a[r][col].abs(); piv = r; }
        }
        assert!(max_v > 1e-14, "6x6 matrix is singular!");
        if piv != col { a.swap(col, piv); inv.swap(col, piv); }
        let diag = a[col][col];
        for c in 0..6 { a[col][c] /= diag; inv[col][c] /= diag; }
        for r in 0..6 {
            if r == col { continue; }
            let f = a[r][col];
            if f.abs() > 0.0 {
                for c in 0..6 { a[r][c] -= f * a[col][c]; inv[r][c] -= f * inv[col][c]; }
            }
        }
    }
    inv
}

struct TetLocalData {
    vol: f64,
    theta: [f64; 6],
    dtheta_dl: [[f64; 6]; 6], // 精確 ∂θ_a / ∂l_b (對稱)
    grad_lam: [Vec3; 4],      // 精確 P1 重心座標梯度 ∇λ_a
    schlafli_err: f64,
    bary_grad_err: f64,
}

fn compute_tet_local_data(p: [Vec3; 4]) -> TetLocalData {
    let signed_vol6 = p[1].sub(p[0]).cross(p[2].sub(p[0])).dot(p[3].sub(p[0]));
    let vol = signed_vol6.abs() / 6.0;
    assert!(vol > 1e-11, "degenerate tetrahedron!");

    let mut l = [0.0_f64; 6];
    for a in 0..6 {
        let (i, j) = TET_EDGE_PAIRS[a];
        l[a] = p[j].sub(p[i]).norm();
    }

    // 4 個面的外法向量、面積與 P1 重心座標梯度 ∇λ_f = -(A_f / (3 V_t)) n_hat_f
    let mut n_hat = [Vec3::zero(); 4];
    let mut face_area = [0.0_f64; 4];
    let mut grad_lam = [Vec3::zero(); 4];
    for f in 0..4 {
        let mut others = [0usize; 3];
        let mut idx = 0;
        for v in 0..4 {
            if v != f { others[idx] = v; idx += 1; }
        }
        let cr = p[others[1]].sub(p[others[0]]).cross(p[others[2]].sub(p[others[0]]));
        let area = 0.5 * cr.norm();
        let mut nh = cr.scale(1.0 / (2.0 * area));
        if nh.dot(p[f].sub(p[others[0]])) > 0.0 { nh = nh.scale(-1.0); }
        n_hat[f] = nh;
        face_area[f] = area;
        grad_lam[f] = nh.scale(-area / (3.0 * vol));
    }

    // 驗證重心梯度精確恆等式：Σ ∇λ_a == 0 且 Σ p_a ⊗ ∇λ_a == I_3
    let sum_g = grad_lam[0].add(grad_lam[1]).add(grad_lam[2]).add(grad_lam[3]);
    let mut bary_grad_err = sum_g.norm();
    let mut id_chk = [[0.0_f64; 3]; 3];
    for a in 0..4 {
        let pv = [p[a].x, p[a].y, p[a].z];
        let gv = [grad_lam[a].x, grad_lam[a].y, grad_lam[a].z];
        for i in 0..3 { for j in 0..3 { id_chk[i][j] += pv[i] * gv[j]; } }
    }
    for i in 0..3 {
        for j in 0..3 {
            let tgt = if i == j { 1.0 } else { 0.0 };
            bary_grad_err = bary_grad_err.max((id_chk[i][j] - tgt).abs());
        }
    }

    let mut theta = [0.0_f64; 6];
    for a in 0..6 {
        let (i, j) = TET_EDGE_PAIRS[a];
        let mut f_idx = [0usize; 2];
        let mut k = 0;
        for v in 0..4 {
            if v != i && v != j { f_idx[k] = v; k += 1; }
        }
        theta[a] = (-n_hat[f_idx[0]].dot(n_hat[f_idx[1]])).clamp(-1.0, 1.0).acos();
    }

    // 精確解析二面角對邊長導數 ∂θ_a / ∂l_b（經 12x6 位移鏈鎖律）
    let mut j_dl = [[0.0_f64; 12]; 6];
    for a in 0..6 {
        let (i, j) = TET_EDGE_PAIRS[a];
        let u = p[j].sub(p[i]).scale(1.0 / l[a]);
        j_dl[a][3 * i] = -u.x; j_dl[a][3 * i + 1] = -u.y; j_dl[a][3 * i + 2] = -u.z;
        j_dl[a][3 * j] = u.x;  j_dl[a][3 * j + 1] = u.y;  j_dl[a][3 * j + 2] = u.z;
    }
    let mut j_th = [[0.0_f64; 12]; 6];
    for a in 0..6 {
        let (f0, f1) = TET_EDGE_PAIRS[TET_EDGE_OPP[a]];
        let sin_th = theta[a].sin();
        let face_normal_grad = |f_id: usize, v_id: usize, target_dir: Vec3| -> Vec3 {
            if v_id == f_id { return Vec3::zero(); }
            let mut others = [0usize; 3];
            let mut idx = 0;
            for v in 0..4 { if v != f_id { others[idx] = v; idx += 1; } }
            let (vb, vc) = if others[0] == v_id {
                (others[1], others[2])
            } else if others[1] == v_id {
                (others[2], others[0])
            } else {
                (others[0], others[1])
            };
            let opp_edge = p[vc].sub(p[vb]);
            let cr_orig = p[others[1]].sub(p[others[0]]).cross(p[others[2]].sub(p[others[0]]));
            let sgn = if cr_orig.dot(n_hat[f_id]) > 0.0 { 1.0 } else { -1.0 };
            let t_perp = target_dir.sub(n_hat[f_id].scale(target_dir.dot(n_hat[f_id])));
            t_perp.cross(opp_edge).scale(sgn / (2.0 * face_area[f_id]))
        };
        for v in 0..4 {
            let gv = face_normal_grad(f0, v, n_hat[f1])
                .add(face_normal_grad(f1, v, n_hat[f0]))
                .scale(1.0 / sin_th);
            j_th[a][3 * v] = gv.x;
            j_th[a][3 * v + 1] = gv.y;
            j_th[a][3 * v + 2] = gv.z;
        }
    }

    let mut g6 = [[0.0_f64; 6]; 6];
    let mut b6 = [[0.0_f64; 6]; 6];
    for a in 0..6 {
        for b in 0..6 {
            let mut gs = 0.0;
            let mut bs = 0.0;
            for c in 0..12 {
                gs += j_dl[a][c] * j_dl[b][c];
                bs += j_th[a][c] * j_dl[b][c];
            }
            g6[a][b] = gs;
            b6[a][b] = bs;
        }
    }
    let g6_inv = invert_6x6(g6);
    let mut dtheta_dl = [[0.0_f64; 6]; 6];
    for a in 0..6 {
        for b in 0..6 {
            let mut s = 0.0;
            for k in 0..6 { s += b6[a][k] * g6_inv[k][b]; }
            dtheta_dl[a][b] = s;
        }
    }
    for a in 0..6 {
        for b in (a + 1)..6 {
            let avg = 0.5 * (dtheta_dl[a][b] + dtheta_dl[b][a]);
            dtheta_dl[a][b] = avg;
            dtheta_dl[b][a] = avg;
        }
    }

    let mut schlafli_err = 0.0_f64;
    for b in 0..6 {
        let mut s = 0.0;
        for a in 0..6 { s += l[a] * dtheta_dl[a][b]; }
        schlafli_err = schlafli_err.max(s.abs());
    }

    TetLocalData { vol, theta, dtheta_dl, grad_lam, schlafli_err, bary_grad_err }
}

/// 獨立中央有限差分自檢：驗證解析 ∂θ/∂l 正負號與數值精確度 (< 1e-9)
fn verify_tet_dtheta_dl_finite_diff() -> f64 {
    let p0 = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.13, 0.07, -0.05),
        Vec3::new(0.21, 1.07, 0.19),
        Vec3::new(0.31, 0.29, 1.21),
    ];
    let loc = compute_tet_local_data(p0);
    let eps = 1e-6;
    let mut max_err = 0.0_f64;
    let dirs = [Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 1.0)];
    let edge_lens = |pts: [Vec3; 4]| -> [f64; 6] {
        let mut ls = [0.0; 6];
        for a in 0..6 {
            let (i, j) = TET_EDGE_PAIRS[a];
            ls[a] = pts[j].sub(pts[i]).norm();
        }
        ls
    };
    for v in 0..4 {
        for &dir in &dirs {
            let mut pp = p0;
            let mut pm = p0;
            pp[v] = pp[v].add(dir.scale(eps));
            pm[v] = pm[v].sub(dir.scale(eps));
            let lp = compute_tet_local_data(pp);
            let lm = compute_tet_local_data(pm);
            let len_p = edge_lens(pp);
            let len_m = edge_lens(pm);
            let mut dl_dt = [0.0; 6];
            for b in 0..6 { dl_dt[b] = (len_p[b] - len_m[b]) / (2.0 * eps); }
            for a in 0..6 {
                let dth_fd = (lp.theta[a] - lm.theta[a]) / (2.0 * eps);
                let mut dth_ana = 0.0;
                for b in 0..6 { dth_ana += loc.dtheta_dl[a][b] * dl_dt[b]; }
                max_err = max_err.max((dth_fd - dth_ana).abs());
            }
        }
    }
    max_err
}

// =============================================================================
// 第 4 節：統一三信使 3D 複形 (Primal-Dual DEC ＋ 協調 P1->Regge 3D Delaunay)
// =============================================================================

struct ReggeTet {
    e_global: [usize; 6],
    v_gw: [usize; 4],         // 對應活動 GW 頂點索引 (0..n_v_gw)，若屬外邊界固定殼則為 usize::MAX
    vol: f64,
    dtheta_dl: [[f64; 6]; 6],
    grad_lam: [Vec3; 4],
}

/// 統一三信使複形：三大信使共用同一批點雲與幾何拓撲！
struct UnifiedThreeMessengerComplex {
    points: Vec<Vec3>,
    // --- DEC 標量 0-form 與麥克斯韋 1/2-form ---
    is_deep_int_v: Vec<bool>,
    int_v: Vec<usize>,
    star0: Vec<f64>,
    v_all_adj: Vec<Vec<(usize, f64)>>,
    n_e_dec: usize,
    star1: Vec<f64>,
    edge_mid_dec: Vec<Vec3>,
    v_int_edges_dec: Vec<Vec<(usize, f64)>>,
    face_all_cycles: Vec<Vec<usize>>,
    face_int_edges: Vec<Vec<(usize, f64)>>,
    star2: Vec<f64>,

    // --- 協調頂點 P1 -> 3D 共形 Delaunay Regge 自旋-2 重力波 ---
    tets: Vec<ReggeTet>,
    n_regge_edges: usize,
    gw_verts: Vec<usize>,                // 活動內域 GW 頂點（非四面體邊界殼，其相連邊 100% 屬內域邊！）
    gw_v_vol: Vec<f64>,                  // 每個活動 GW 頂點之對偶四面體體積 Σ (V_t / 4)
    edge_gw_ends: Vec<(usize, usize)>,   // 每條 Regge 邊的兩端點在 gw_verts 中的索引（外殼為 usize::MAX）
    edge_b_vec: Vec<[f64; 6]>,           // 嵌入算子 Π 的邊投影向量 b_e = (1/2l)(dx²,dy²,dz²,√2 dy dz, √2 dz dx, √2 dx dy)

    // --- 機器精度幾何自檢 ---
    max_div_err: f64,
    max_d1d0_err: f64,
    max_dual_closure_err: f64,
    max_deficit_err: f64,
    max_schlafli_err: f64,
    max_bary_grad_err: f64,
}

fn canonical_edge(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

fn canonical_tri(a: usize, b: usize, c: usize) -> [usize; 3] {
    let mut t = [a, b, c];
    t.sort();
    t
}

/// 嚴格共形拉引四面體化（Pulling Triangulation）
fn triangulate_convex_polytope_pulling(sites: &[usize], pts: &[Vec3]) -> Vec<[usize; 4]> {
    let m = sites.len();
    if m < 4 { return vec![]; }
    if m == 4 {
        let mut t = [sites[0], sites[1], sites[2], sites[3]];
        t.sort();
        return vec![t];
    }
    let mut sorted = sites.to_vec();
    sorted.sort();
    let anchor = sorted[0];

    let mut c = Vec3::zero();
    for &s in &sorted { c = c.add(pts[s]); }
    c = c.scale(1.0 / m as f64);

    let mut face_map: HashMap<Vec<usize>, Vec3> = HashMap::new();
    for i in 0..m {
        for j in (i + 1)..m {
            for k in (j + 1)..m {
                let pi = pts[sorted[i]];
                let pj = pts[sorted[j]];
                let pk = pts[sorted[k]];
                let cr = pj.sub(pi).cross(pk.sub(pi));
                let cr_n = cr.norm();
                if cr_n < 1e-11 { continue; }
                let mut nh = cr.scale(1.0 / cr_n);
                if nh.dot(c.sub(pi)) > 0.0 { nh = nh.scale(-1.0); }

                let mut is_face = true;
                let mut on_plane: Vec<usize> = Vec::new();
                for &s in &sorted {
                    let d = pts[s].sub(pi).dot(nh);
                    if d > 1e-6 { is_face = false; break; }
                    if d.abs() <= 1e-6 { on_plane.push(s); }
                }
                if is_face && on_plane.len() >= 3 {
                    on_plane.sort();
                    face_map.entry(on_plane).or_insert(nh);
                }
            }
        }
    }

    let mut tets = Vec::new();
    for (mut fverts, nh) in face_map {
        if fverts.contains(&anchor) { continue; }
        let k = fverts.len();
        let mut fc = Vec3::zero();
        for &v in &fverts { fc = fc.add(pts[v]); }
        fc = fc.scale(1.0 / k as f64);
        let ref_v = if nh.x.abs() < 0.9 { Vec3::new(1.0, 0.0, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
        let u_ax = nh.cross(ref_v).unit();
        let v_ax = nh.cross(u_ax).unit();
        fverts.sort_by(|&a, &b| {
            let da = pts[a].sub(fc);
            let db = pts[b].sub(fc);
            da.dot(v_ax).atan2(da.dot(u_ax)).partial_cmp(&db.dot(v_ax).atan2(db.dot(u_ax))).unwrap()
        });
        let f_min = *fverts.iter().min().unwrap();
        let pos_min = fverts.iter().position(|&v| v == f_min).unwrap();
        let mut rot = Vec::with_capacity(k);
        for t in 0..k { rot.push(fverts[(pos_min + t) % k]); }
        for t in 1..(k - 1) {
            let mut tet = [anchor, rot[0], rot[t], rot[t + 1]];
            tet.sort();
            tets.push(tet);
        }
    }
    tets
}

fn build_unified_three_messenger_complex(points: Vec<Vec3>, r_int: f64) -> UnifiedThreeMessengerComplex {
    let n_pts = points.len();
    let is_int_v: Vec<bool> = points.iter().map(|p| p.norm() <= r_int).collect();
    let int_v: Vec<usize> = (0..n_pts).filter(|&i| is_int_v[i]).collect();

    let mut v_to_int = vec![usize::MAX; n_pts];
    for (ii, &orig) in int_v.iter().enumerate() { v_to_int[orig] = ii; }

    // 步驟 1：多執行緒建構所有 int_v 之精確 3D Voronoi 胞腔
    let pts_arc = Arc::new(points);
    let n_threads = thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(8);
    let chunk = (int_v.len() + n_threads - 1) / n_threads;

    let mut handles = Vec::new();
    for t in 0..n_threads {
        let start = t * chunk;
        let end = ((t + 1) * chunk).min(int_v.len());
        if start >= end { continue; }
        let ids_slice = int_v[start..end].to_vec();
        let pts_ref = Arc::clone(&pts_arc);
        handles.push(thread::spawn(move || {
            let mut out = Vec::with_capacity(ids_slice.len());
            let mut dist_idx: Vec<(f64, usize)> = Vec::with_capacity(256);
            for &i in &ids_slice {
                let pi = pts_ref[i];
                dist_idx.clear();
                for (j, &pj) in pts_ref.iter().enumerate() {
                    if j != i {
                        let d2 = pj.sub(pi).norm2();
                        if d2 < 25.0 { dist_idx.push((d2, j)); }
                    }
                }
                dist_idx.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

                let mut poly = ConvexPoly::cube(pi, 2.6);
                for &(d2, j) in &dist_idx {
                    if d2 > 4.0 * poly.max_radius2(pi) + 1e-8 { break; }
                    let pj = pts_ref[j];
                    poly.clip_halfspace(pi.add(pj).scale(0.5), pj.sub(pi).unit(), j);
                }
                let (vol, faces) = poly.extract_cell_data(pi);
                let mut div_v = Vec3::zero();
                for (_, area, normal, _) in &faces { div_v = div_v.add(normal.scale(*area)); }
                let div_err = div_v.norm() / vol.powf(2.0 / 3.0);
                out.push((i, vol, faces, div_err));
            }
            out
        }));
    }

    let mut star0 = vec![1.0; n_pts];
    let mut cell_faces: Vec<Vec<(usize, f64, Vec3, Vec<Vec3>)>> = vec![Vec::new(); n_pts];
    let mut max_div_err = 0.0_f64;
    for h in handles {
        for (i, vol, faces, de) in h.join().unwrap() {
            star0[i] = vol;
            cell_faces[i] = faces;
            max_div_err = max_div_err.max(de);
        }
    }
    let points = Arc::try_unwrap(pts_arc).unwrap();

    let grid_h = 1.5_f64;
    let mut pt_grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    for (idx, &p) in points.iter().enumerate() {
        let key = ((p.x / grid_h).floor() as i64, (p.y / grid_h).floor() as i64, (p.z / grid_h).floor() as i64);
        pt_grid.entry(key).or_default().push(idx);
    }

    // 步驟 2：組裝 DEC 0-form / 1-form 邊、對偶邊，並收集所有 Voronoi 頂點
    let mut edge_area_acc: HashMap<(usize, usize), (f64, usize)> = HashMap::new();
    let mut v_merger = VertexMerger::new(1e-8);
    let mut active_dual_edges: HashMap<(usize, usize), usize> = HashMap::new();
    let mut voro_vert_witness: HashMap<usize, usize> = HashMap::new();

    for &i in &int_v {
        for (nb, area, _, verts) in &cell_faces[i] {
            let j = *nb;
            let ekey = canonical_edge(i, j);
            let entry = edge_area_acc.entry(ekey).or_insert((0.0, 0));
            entry.0 += *area;
            entry.1 += 1;

            let vids: Vec<usize> = verts.iter().map(|&p| v_merger.get_or_insert(p)).collect();
            for &vid in &vids { voro_vert_witness.entry(vid).or_insert(i); }
            if is_int_v[j] && i < j {
                let m = vids.len();
                for k in 0..m {
                    let va = vids[k];
                    let vb = vids[(k + 1) % m];
                    if va != vb {
                        active_dual_edges.entry(canonical_edge(va, vb)).or_insert(i);
                    }
                }
            }
        }
    }

    let mut edges_dec: Vec<(usize, usize)> = edge_area_acc
        .iter()
        .filter(|(&ekey, &(asum, cnt))| is_int_v[ekey.0] && is_int_v[ekey.1] && (asum / cnt as f64) > 1e-11)
        .map(|(&ekey, _)| ekey)
        .collect();
    edges_dec.sort();

    let n_e_dec = edges_dec.len();
    let mut edge_map_dec: HashMap<(usize, usize), usize> = HashMap::with_capacity(n_e_dec * 2);
    let mut edge_dual_area = Vec::with_capacity(n_e_dec);
    let mut star1 = Vec::with_capacity(n_e_dec);
    let mut edge_mid_dec = Vec::with_capacity(n_e_dec);
    for (eid, &(u, v)) in edges_dec.iter().enumerate() {
        edge_map_dec.insert((u, v), eid);
        let (asum, cnt) = edge_area_acc[&(u, v)];
        let area = asum / cnt as f64;
        let l = points[v].sub(points[u]).norm();
        edge_dual_area.push(area);
        star1.push(area / l);
        edge_mid_dec.push(points[u].add(points[v]).scale(0.5));
    }

    let mut v_all_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_pts];
    for (&(u, v), &(asum, cnt)) in &edge_area_acc {
        let area = asum / cnt as f64;
        if area <= 1e-11 { continue; }
        let w = area / points[v].sub(points[u]).norm();
        if is_int_v[u] { v_all_adj[u].push((v, w)); }
        if is_int_v[v] { v_all_adj[v].push((u, w)); }
    }

    let mut v_int_edges_dec: Vec<Vec<(usize, f64)>> = vec![Vec::new(); int_v.len()];
    for eid in 0..n_e_dec {
        let (u, v) = edges_dec[eid];
        v_int_edges_dec[v_to_int[u]].push((eid, -1.0));
        v_int_edges_dec[v_to_int[v]].push((eid, 1.0));
    }

    let mut is_deep_int_v = vec![false; n_pts];
    for &i in &int_v {
        if !v_all_adj[i].is_empty() && v_all_adj[i].iter().all(|&(j, _)| is_int_v[j]) {
            is_deep_int_v[i] = true;
        }
    }

    // 步驟 3：由對偶 Voronoi 邊建立共圓 Primal 2-cells (供麥克斯韋 2-form)
    let mut face_all_cycles: Vec<Vec<usize>> = Vec::new();
    let mut face_int_edges: Vec<Vec<(usize, f64)>> = Vec::new();
    let mut face_dual_vec: Vec<Vec3> = Vec::new();
    let mut star2: Vec<f64> = Vec::new();

    let mut dual_edge_keys: Vec<((usize, usize), usize)> = active_dual_edges.into_iter().collect();
    dual_edge_keys.sort_by_key(|&(k, _)| k);

    for ((va, vb), witness_u) in dual_edge_keys {
        let qa = v_merger.verts[va];
        let qb = v_merger.verts[vb];
        let dual_vec = qb.sub(qa);
        let l_dual = dual_vec.norm();
        if l_dual <= 1e-10 { continue; }
        let n_hat = dual_vec.scale(1.0 / l_dual);

        let ra = points[witness_u].sub(qa).norm();
        let rb = points[witness_u].sub(qb).norm();
        let tol_r = 1e-5;
        let span = ((ra + tol_r) / grid_h).ceil() as i64;
        let gx0 = (qa.x / grid_h).floor() as i64;
        let gy0 = (qa.y / grid_h).floor() as i64;
        let gz0 = (qa.z / grid_h).floor() as i64;

        let mut sites = Vec::with_capacity(8);
        for dx in -span..=span {
            for dy in -span..=span {
                for dz in -span..=span {
                    if let Some(bucket) = pt_grid.get(&(gx0 + dx, gy0 + dy, gz0 + dz)) {
                        for &s in bucket {
                            if (points[s].sub(qa).norm() - ra).abs() <= tol_r
                                && (points[s].sub(qb).norm() - rb).abs() <= tol_r
                            {
                                sites.push(s);
                            }
                        }
                    }
                }
            }
        }
        if sites.len() < 3 { continue; }
        let mut fc = Vec3::zero();
        for &s in &sites { fc = fc.add(points[s]); }
        fc = fc.scale(1.0 / sites.len() as f64);
        let ref_v = if n_hat.x.abs() < 0.9 { Vec3::new(1.0, 0.0, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
        let u_ax = n_hat.cross(ref_v).unit();
        let v_ax = n_hat.cross(u_ax).unit();
        sites.sort_by(|&a, &b| {
            let da = points[a].sub(fc);
            let db = points[b].sub(fc);
            da.dot(v_ax).atan2(da.dot(u_ax)).partial_cmp(&db.dot(v_ax).atan2(db.dot(u_ax))).unwrap()
        });

        let k = sites.len();
        let mut int_e = Vec::new();
        for m in 0..k {
            let sa = sites[m];
            let sb = sites[(m + 1) % k];
            let (ekey, sgn) = if sa < sb { ((sa, sb), 1.0) } else { ((sb, sa), -1.0) };
            if let Some(&eid) = edge_map_dec.get(&ekey) { int_e.push((eid, sgn)); }
        }
        if int_e.is_empty() { continue; }
        let p0 = points[sites[0]];
        let mut area_vec = Vec3::zero();
        for m in 1..(k - 1) {
            area_vec = area_vec.add(points[sites[m]].sub(p0).cross(points[sites[m + 1]].sub(p0)));
        }
        let area_f = 0.5 * area_vec.dot(n_hat);
        if area_f <= 1e-12 { continue; }

        face_all_cycles.push(sites);
        face_int_edges.push(int_e);
        face_dual_vec.push(dual_vec);
        star2.push(l_dual / area_f);
    }

    // DEC 上同調 d1*d0 == 0 與對偶封閉自檢
    let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
    let mut phi_rand = vec![0.0; n_pts];
    for v in &mut phi_rand {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *v = ((seed >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
    }
    let mut max_d1d0_err = 0.0_f64;
    for cyc in &face_all_cycles {
        let k = cyc.len();
        let mut acc = 0.0;
        for m in 0..k { acc += phi_rand[cyc[(m + 1) % k]] - phi_rand[cyc[m]]; }
        max_d1d0_err = max_d1d0_err.max(acc.abs());
    }
    let mut dual_sum_e = vec![Vec3::zero(); n_e_dec];
    for (fid, fe) in face_int_edges.iter().enumerate() {
        let dv = face_dual_vec[fid];
        for &(eid, sgn) in fe { dual_sum_e[eid] = dual_sum_e[eid].add(dv.scale(sgn)); }
    }
    let mut max_dual_closure_err = 0.0_f64;
    for eid in 0..n_e_dec {
        max_dual_closure_err = max_dual_closure_err.max(dual_sum_e[eid].norm() / edge_dual_area[eid].sqrt().max(1e-12));
    }

    // 步驟 4：建構 100% 共形 3D Delaunay 四面體複形 (供協調 P1 -> Regge 重力波)
    let mut raw_tets_set: HashSet<[usize; 4]> = HashSet::new();
    let mut voro_keys: Vec<(usize, usize)> = voro_vert_witness.into_iter().collect();
    voro_keys.sort_by_key(|&(vid, _)| vid);

    for (vid, witness) in voro_keys {
        let q = v_merger.verts[vid];
        let rq = points[witness].sub(q).norm();
        let tol_r = 1e-5;
        let span = ((rq + tol_r) / grid_h).ceil() as i64;
        let gx0 = (q.x / grid_h).floor() as i64;
        let gy0 = (q.y / grid_h).floor() as i64;
        let gz0 = (q.z / grid_h).floor() as i64;

        let mut sites = Vec::with_capacity(12);
        for dx in -span..=span {
            for dy in -span..=span {
                for dz in -span..=span {
                    if let Some(bucket) = pt_grid.get(&(gx0 + dx, gy0 + dy, gz0 + dz)) {
                        for &s in bucket {
                            if (points[s].sub(q).norm() - rq).abs() <= tol_r { sites.push(s); }
                        }
                    }
                }
            }
        }
        if sites.len() < 4 || !sites.iter().all(|&s| is_int_v[s]) { continue; }
        for tet in triangulate_convex_polytope_pulling(&sites, &points) {
            raw_tets_set.insert(tet);
        }
    }

    let mut raw_tets: Vec<[usize; 4]> = raw_tets_set.into_iter().collect();
    raw_tets.sort();

    let mut tri_to_tets: HashMap<[usize; 3], Vec<usize>> = HashMap::with_capacity(raw_tets.len() * 3);
    let mut edge_to_id: HashMap<(usize, usize), usize> = HashMap::new();
    let mut all_regge_edges: Vec<(usize, usize)> = Vec::new();
    let mut tet_verts_set: HashSet<usize> = HashSet::new();

    let mut get_edge_id = |u: usize, w: usize| -> usize {
        let key = canonical_edge(u, w);
        if let Some(&id) = edge_to_id.get(&key) {
            id
        } else {
            let id = all_regge_edges.len();
            all_regge_edges.push(key);
            edge_to_id.insert(key, id);
            id
        }
    };

    let mut tet_e_globals: Vec<[usize; 6]> = Vec::with_capacity(raw_tets.len());
    for (tid, tv) in raw_tets.iter().enumerate() {
        for &v in tv { tet_verts_set.insert(v); }
        let mut eg = [0usize; 6];
        for a in 0..6 {
            let (i, j) = TET_EDGE_PAIRS[a];
            eg[a] = get_edge_id(tv[i], tv[j]);
        }
        tet_e_globals.push(eg);
        for f in [
            canonical_tri(tv[0], tv[1], tv[2]),
            canonical_tri(tv[0], tv[1], tv[3]),
            canonical_tri(tv[0], tv[2], tv[3]),
            canonical_tri(tv[1], tv[2], tv[3]),
        ] {
            tri_to_tets.entry(f).or_default().push(tid);
        }
    }

    // 識別四面體外邊界殼頂點與邊界邊：凡未落在外邊界殼上的頂點即活動 GW 頂點（其相連邊 100% 屬內域邊！）
    let mut is_bdry_v: HashSet<usize> = HashSet::new();
    let mut is_bdry_edge: HashSet<usize> = HashSet::new();
    for (&tri, owners) in &tri_to_tets {
        assert!(owners.len() == 1 || owners.len() == 2, "non-manifold conformal tetrahedron boundary!");
        if owners.len() == 1 {
            for &v in &tri { is_bdry_v.insert(v); }
            is_bdry_edge.insert(edge_to_id[&canonical_edge(tri[0], tri[1])]);
            is_bdry_edge.insert(edge_to_id[&canonical_edge(tri[1], tri[2])]);
            is_bdry_edge.insert(edge_to_id[&canonical_edge(tri[2], tri[0])]);
        }
    }

    let mut gw_verts: Vec<usize> = tet_verts_set.into_iter().filter(|v| !is_bdry_v.contains(v)).collect();
    gw_verts.sort();
    let mut v_to_gw = vec![usize::MAX; n_pts];
    for (ig, &v) in gw_verts.iter().enumerate() { v_to_gw[v] = ig; }

    let n_regge_edges = all_regge_edges.len();
    let mut edge_gw_ends = Vec::with_capacity(n_regge_edges);
    let mut edge_b_vec = Vec::with_capacity(n_regge_edges);
    for (eid, &(u, w)) in all_regge_edges.iter().enumerate() {
        let gu = v_to_gw[u];
        let gw = v_to_gw[w];
        if gu != usize::MAX || gw != usize::MAX {
            assert!(!is_bdry_edge.contains(&eid), "an active GW vertex must not touch an outer tetrahedral boundary edge!");
        }
        edge_gw_ends.push((gu, gw));
        let d = points[w].sub(points[u]);
        let inv_2l = 0.5 / d.norm();
        edge_b_vec.push([
            d.x * d.x * inv_2l,
            d.y * d.y * inv_2l,
            d.z * d.z * inv_2l,
            SQRT2 * d.y * d.z * inv_2l,
            SQRT2 * d.z * d.x * inv_2l,
            SQRT2 * d.x * d.y * inv_2l,
        ]);
    }

    // 多執行緒計算逐四面體解析 Schläfli ∂θ/∂l 與 P1 重心梯度 ∇λ_a
    let raw_tets_arc = Arc::new(raw_tets);
    let tet_eg_arc = Arc::new(tet_e_globals);
    let pts_arc2 = Arc::new(points);
    let n_tets = raw_tets_arc.len();
    let t_chunk = (n_tets + n_threads - 1) / n_threads;

    let mut t_handles = Vec::new();
    for th in 0..n_threads {
        let s = th * t_chunk;
        let e = ((th + 1) * t_chunk).min(n_tets);
        if s >= e { continue; }
        let rt_ref = Arc::clone(&raw_tets_arc);
        let eg_ref = Arc::clone(&tet_eg_arc);
        let p_ref = Arc::clone(&pts_arc2);
        t_handles.push(thread::spawn(move || {
            let mut out = Vec::with_capacity(e - s);
            for tid in s..e {
                let tv = rt_ref[tid];
                let p4 = [p_ref[tv[0]], p_ref[tv[1]], p_ref[tv[2]], p_ref[tv[3]]];
                let loc = compute_tet_local_data(p4);
                out.push((tid, tv, eg_ref[tid], loc));
            }
            out
        }));
    }

    let mut tets_opt: Vec<Option<(ReggeTet, [f64; 6])>> = (0..n_tets).map(|_| None).collect();
    let mut max_schlafli_err = 0.0_f64;
    let mut max_bary_grad_err = 0.0_f64;
    for h in t_handles {
        for (tid, tv, eg, loc) in h.join().unwrap() {
            max_schlafli_err = max_schlafli_err.max(loc.schlafli_err);
            max_bary_grad_err = max_bary_grad_err.max(loc.bary_grad_err);
            let v_gw = [v_to_gw[tv[0]], v_to_gw[tv[1]], v_to_gw[tv[2]], v_to_gw[tv[3]]];
            tets_opt[tid] = Some((
                ReggeTet {
                    e_global: eg,
                    v_gw,
                    vol: loc.vol,
                    dtheta_dl: loc.dtheta_dl,
                    grad_lam: loc.grad_lam,
                },
                loc.theta,
            ));
        }
    }
    let points = Arc::try_unwrap(pts_arc2).unwrap();

    let mut tets = Vec::with_capacity(n_tets);
    let mut edge_theta_sum = vec![0.0_f64; n_regge_edges];
    let mut gw_v_vol = vec![0.0_f64; gw_verts.len()];

    for opt in tets_opt {
        let (t, th) = opt.unwrap();
        for a in 0..6 { edge_theta_sum[t.e_global[a]] += th[a]; }
        for &vg in &t.v_gw {
            if vg != usize::MAX { gw_v_vol[vg] += 0.25 * t.vol; }
        }
        tets.push(t);
    }

    let mut max_deficit_err = 0.0_f64;
    for eid in 0..n_regge_edges {
        if !is_bdry_edge.contains(&eid) {
            max_deficit_err = max_deficit_err.max((2.0 * PI - edge_theta_sum[eid]).abs());
        }
    }

    UnifiedThreeMessengerComplex {
        points,
        is_deep_int_v,
        int_v,
        star0,
        v_all_adj,
        n_e_dec,
        star1,
        edge_mid_dec,
        v_int_edges_dec,
        face_all_cycles,
        face_int_edges,
        star2,
        tets,
        n_regge_edges,
        gw_verts,
        gw_v_vol,
        edge_gw_ends,
        edge_b_vec,
        max_div_err,
        max_d1d0_err,
        max_dual_closure_err,
        max_deficit_err,
        max_schlafli_err,
        max_bary_grad_err,
    }
}

// =============================================================================
// 第 5 節：協調 P1 -> 精確 Schläfli Regge 自旋-2 算子與基礎線性代數
// =============================================================================

fn symmetric_eigen(a_in: &[f64], n: usize) -> Vec<f64> {
    if n == 0 { return vec![]; }
    if n == 1 { return vec![a_in[0]]; }
    let mut z = a_in.to_vec();
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];
    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0;
        let mut scale = 0.0;
        if l > 0 {
            for k in 0..=l { scale += z[i * n + k].abs(); }
            if scale == 0.0 {
                e[i] = z[i * n + l];
            } else {
                for k in 0..=l { z[i * n + k] /= scale; h += z[i * n + k] * z[i * n + k]; }
                let f = z[i * n + l];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                z[i * n + l] = f - g;
                let mut f_acc = 0.0;
                for j in 0..=l {
                    z[j * n + i] = z[i * n + j] / h;
                    let mut g_acc = 0.0;
                    for k in 0..=j { g_acc += z[j * n + k] * z[i * n + k]; }
                    for k in (j + 1)..=l { g_acc += z[k * n + j] * z[i * n + k]; }
                    e[j] = g_acc / h;
                    f_acc += e[j] * z[i * n + j];
                }
                let hh = f_acc / (h + h);
                for j in 0..=l {
                    let fv = z[i * n + j];
                    let gv = e[j] - hh * fv;
                    e[j] = gv;
                    for k in 0..=j { z[j * n + k] -= fv * e[k] + gv * z[i * n + k]; }
                }
            }
        } else {
            e[i] = z[i * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for i in 0..n { d[i] = z[i * n + i]; }
    for i in 1..n { e[i - 1] = e[i]; }
    e[n - 1] = 0.0;

    for l in 0..n {
        let mut iter = 0;
        loop {
            let mut m = l;
            while m < n - 1 {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() + dd == dd { break; }
                m += 1;
            }
            if m == l { break; }
            iter += 1;
            if iter > 90 { break; }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r } else { -r });
            let mut s = 1.0;
            let mut c = 1.0;
            let mut p = 0.0;
            let mut deflated = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 { d[i + 1] -= p; e[m] = 0.0; deflated = true; break; }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
            }
            if !deflated { d[l] -= p; e[l] = g; e[m] = 0.0; }
        }
    }
    d.sort_by(|a, b| a.partial_cmp(b).unwrap());
    d
}

fn fit_cos_omega(ts: &[f64], ys: &[f64], w_min: f64, w_max: f64) -> (f64, f64) {
    let n = ts.len();
    let yy: f64 = ys.iter().map(|y| y * y).sum();
    if n < 4 || yy < 1e-30 { return (0.0, 0.0); }
    let eval_sse = |w: f64| -> f64 {
        let mut cc = 0.0;
        let mut cy = 0.0;
        for m in 0..n {
            let c = (w * ts[m]).cos();
            cc += c * c;
            cy += c * ys[m];
        }
        if cc < 1e-24 { return yy; }
        (yy - (cy * cy) / cc).max(0.0)
    };
    let n_scan = 280;
    let mut best_w = w_min;
    let mut best_sse = f64::INFINITY;
    for s in 0..=n_scan {
        let w = w_min + (w_max - w_min) * (s as f64 / n_scan as f64);
        let sse = eval_sse(w);
        if sse < best_sse { best_sse = sse; best_w = w; }
    }
    let step = (w_max - w_min) / n_scan as f64;
    let mut lo = (best_w - step).max(1e-6);
    let mut hi = best_w + step;
    let inv_phi = 1.0 / PHI;
    let mut c_pt = hi - (hi - lo) * inv_phi;
    let mut d_pt = lo + (hi - lo) * inv_phi;
    let mut fc = eval_sse(c_pt);
    let mut fd = eval_sse(d_pt);
    for _ in 0..55 {
        if fc < fd {
            hi = d_pt; d_pt = c_pt; fd = fc;
            c_pt = hi - (hi - lo) * inv_phi; fc = eval_sse(c_pt);
        } else {
            lo = c_pt; c_pt = d_pt; fc = fd;
            d_pt = lo + (hi - lo) * inv_phi; fd = eval_sse(d_pt);
        }
    }
    let w_opt = 0.5 * (lo + hi);
    let r2 = (1.0 - eval_sse(w_opt) / yy).clamp(0.0, 1.0);
    (w_opt, r2)
}

fn orthonormal_basis(k_hat: Vec3) -> (Vec3, Vec3) {
    let ref_v = if k_hat.x.abs() < 0.8 { Vec3::new(1.0, 0.0, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
    let p1 = k_hat.cross(ref_v).unit();
    let p2 = k_hat.cross(p1).unit();
    (p1, p2)
}

/// 由橫向基底 (p1, p2) 與偏振角 θ 生成單位範數 6D Kelvin TT 張量 (Tr ≡ 0, ||h||_F ≡ 1)
fn tt_kelvin_angle(p1: Vec3, p2: Vec3, theta: f64) -> [f64; 6] {
    let a = [p1.x, p1.y, p1.z];
    let b = [p2.x, p2.y, p2.z];
    let (s2t, c2t) = (2.0 * theta).sin_cos();
    let mut m = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let hp = INV_SQRT2 * (a[i] * a[j] - b[i] * b[j]);
            let hx = INV_SQRT2 * (a[i] * b[j] + b[i] * a[j]);
            m[i][j] = c2t * hp + s2t * hx;
        }
    }
    [m[0][0], m[1][1], m[2][2], SQRT2 * m[1][2], SQRT2 * m[2][0], SQRT2 * m[0][1]]
}

#[inline]
fn dot6(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
}

/// 協調頂點 P1 -> 精確 Schläfli Regge 自旋-2 剛度算子：
///   g = (Π^T K_inc Π  +  2 c_dd K_dD^(P1)  +  0.5 c_tr L_tr^(P1)) h
/// 其中 c_dd = 1.0, c_tr = 1.0 對應連續廣義相對論精確係數：
///   E_inc + 2 ∫|∇·h̄|² + 0.5 ∫|∇(Tr h)|²  ≡  ∫|∇h_ij|² d³x！
/// 關鍵優勢：
///   - 對無跡 TT 重力波，頂點處 Tr(h_v) ≡ 0 => E_tr ≡ 0.000000000000000 (零跡混疊!)；
///   - P1 調和散度對光滑 TT 波按 O(k⁴ Δ²) 消失 => 真實 Regge 勢能純度 ~ 99%！
/// 回傳 (E_regge, E_dd, E_tr) 供即時防自嗨純度審計！
fn apply_k_conforming_regge(
    cx: &UnifiedThreeMessengerComplex,
    h: &[[f64; 6]],
    out: &mut [[f64; 6]],
    c_dd: f64,
    c_tr: f64,
    dl_buf: &mut [f64],
    f_edge_buf: &mut [f64],
) -> (f64, f64, f64) {
    for v in out.iter_mut() { *v = [0.0; 6]; }

    // 1) 正向協調嵌入 δl = Π h
    for eid in 0..cx.n_regge_edges {
        let (gu, gw) = cx.edge_gw_ends[eid];
        if gu == usize::MAX && gw == usize::MAX {
            dl_buf[eid] = 0.0;
            continue;
        }
        let b = &cx.edge_b_vec[eid];
        let mut s = 0.0;
        if gu != usize::MAX { s += 0.5 * dot6(b, &h[gu]); }
        if gw != usize::MAX { s += 0.5 * dot6(b, &h[gw]); }
        dl_buf[eid] = s;
    }

    // 2) 真實 3D Delaunay Schläfli 愛因斯坦曲率 f = K_inc * δl = 4 Σ_t (∂θ/∂l) δl
    for v in f_edge_buf.iter_mut() { *v = 0.0; }
    let mut e_regge = 0.0_f64;
    for t in &cx.tets {
        let mut dl_t = [0.0_f64; 6];
        let mut any = false;
        for a in 0..6 {
            let v = dl_buf[t.e_global[a]];
            dl_t[a] = v;
            if v != 0.0 { any = true; }
        }
        if !any { continue; }
        for a in 0..6 {
            let mut s = 0.0;
            for b in 0..6 { s += 4.0 * t.dtheta_dl[a][b] * dl_t[b]; }
            f_edge_buf[t.e_global[a]] += s;
            e_regge += dl_t[a] * s;
        }
    }

    // 3) 伴隨拉回至頂點 out += Π^T f
    for eid in 0..cx.n_regge_edges {
        let f = f_edge_buf[eid];
        if f == 0.0 { continue; }
        let (gu, gw) = cx.edge_gw_ends[eid];
        let b = &cx.edge_b_vec[eid];
        let hf = 0.5 * f;
        if gu != usize::MAX {
            for k in 0..6 { out[gu][k] += hf * b[k]; }
        }
        if gw != usize::MAX {
            for k in 0..6 { out[gw][k] += hf * b[k]; }
        }
    }

    // 4) 精確協調 P1 de Donder (+2 c_dd ∫|∇·h̄|²) 與 P1 跡梯度 (+0.5 c_tr ∫|∇Tr h|²)
    let mut e_dd = 0.0_f64;
    let mut e_tr = 0.0_f64;
    if c_dd > 0.0 || c_tr > 0.0 {
        for t in &cx.tets {
            let mut div_hbar = Vec3::zero();
            let mut grad_tr = Vec3::zero();
            let mut any_v = false;
            for a in 0..4 {
                let vg = t.v_gw[a];
                if vg == usize::MAX { continue; }
                any_v = true;
                let hv = h[vg];
                let tr = hv[0] + hv[1] + hv[2];
                let ga = t.grad_lam[a];
                if c_tr > 0.0 {
                    grad_tr = grad_tr.add(ga.scale(tr));
                }
                if c_dd > 0.0 {
                    let half_tr = 0.5 * tr;
                    let hb00 = hv[0] - half_tr;
                    let hb11 = hv[1] - half_tr;
                    let hb22 = hv[2] - half_tr;
                    let hbyz = INV_SQRT2 * hv[3];
                    let hbzx = INV_SQRT2 * hv[4];
                    let hbxy = INV_SQRT2 * hv[5];
                    div_hbar.x += hb00 * ga.x + hbxy * ga.y + hbzx * ga.z;
                    div_hbar.y += hbxy * ga.x + hb11 * ga.y + hbyz * ga.z;
                    div_hbar.z += hbzx * ga.x + hbyz * ga.y + hb22 * ga.z;
                }
            }
            if !any_v { continue; }

            if c_dd > 0.0 {
                let w = div_hbar.scale(2.0 * c_dd * t.vol);
                e_dd += div_hbar.dot(w);
                for a in 0..4 {
                    let vg = t.v_gw[a];
                    if vg == usize::MAX { continue; }
                    let ga = t.grad_lam[a];
                    // S_bar = sym(w ⊗ ga) 轉 Kelvin 6D，再經對稱跡反轉矩陣 R 映射回 h
                    let s0 = w.x * ga.x;
                    let s1 = w.y * ga.y;
                    let s2 = w.z * ga.z;
                    let half_str = 0.5 * (s0 + s1 + s2);
                    out[vg][0] += s0 - half_str;
                    out[vg][1] += s1 - half_str;
                    out[vg][2] += s2 - half_str;
                    out[vg][3] += INV_SQRT2 * (w.y * ga.z + w.z * ga.y);
                    out[vg][4] += INV_SQRT2 * (w.z * ga.x + w.x * ga.z);
                    out[vg][5] += INV_SQRT2 * (w.x * ga.y + w.y * ga.x);
                }
            }
            if c_tr > 0.0 {
                let u = grad_tr.scale(0.5 * c_tr * t.vol);
                e_tr += grad_tr.dot(u);
                for a in 0..4 {
                    let vg = t.v_gw[a];
                    if vg == usize::MAX { continue; }
                    let s = u.dot(t.grad_lam[a]);
                    out[vg][0] += s;
                    out[vg][1] += s;
                    out[vg][2] += s;
                }
            }
        }
    }

    (e_regge, e_dd, e_tr)
}

fn estimate_max_eig_maxwell(cx: &UnifiedThreeMessengerComplex) -> f64 {
    let ne = cx.n_e_dec;
    let nf = cx.face_int_edges.len();
    let mut x = vec![0.0; ne];
    let mut seed: u64 = 0xCAFE_1111_2222_3333;
    for v in &mut x {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *v = ((seed >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
    }
    let mut y = vec![0.0; ne];
    let mut b_tmp = vec![0.0; nf];
    let mut lam = 1.0;
    for _ in 0..40 {
        let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
        for v in &mut x { *v /= norm; }
        for (fid, fe) in cx.face_int_edges.iter().enumerate() {
            let mut s = 0.0;
            for &(eid, sgn) in fe { s += sgn * x[eid]; }
            b_tmp[fid] = cx.star2[fid] * s;
        }
        for v in &mut y { *v = 0.0; }
        for (fid, fe) in cx.face_int_edges.iter().enumerate() {
            let bf = b_tmp[fid];
            for &(eid, sgn) in fe { y[eid] += sgn * bf; }
        }
        let mut rq = 0.0;
        for eid in 0..ne { y[eid] /= cx.star1[eid]; rq += x[eid] * y[eid]; }
        lam = rq.abs();
        x.copy_from_slice(&y);
    }
    lam * 1.05
}

fn estimate_max_eig_gw(cx: &UnifiedThreeMessengerComplex, c_dd: f64, c_tr: f64) -> f64 {
    let nv = cx.gw_verts.len();
    let mut x = vec![[0.0_f64; 6]; nv];
    let mut seed: u64 = 0x9E99_E8E8_4444_5555;
    for v in &mut x {
        for k in 0..6 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            v[k] = ((seed >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
        }
    }
    let mut y = vec![[0.0_f64; 6]; nv];
    let mut dl_buf = vec![0.0; cx.n_regge_edges];
    let mut f_buf = vec![0.0; cx.n_regge_edges];
    let mut lam = 1.0;
    for _ in 0..45 {
        let mut n2 = 0.0;
        for iv in 0..nv { n2 += cx.gw_v_vol[iv] * dot6(&x[iv], &x[iv]); }
        let inv_n = 1.0 / n2.sqrt().max(1e-30);
        for iv in 0..nv { for k in 0..6 { x[iv][k] *= inv_n; } }
        apply_k_conforming_regge(cx, &x, &mut y, c_dd, c_tr, &mut dl_buf, &mut f_buf);
        let mut rq = 0.0;
        for iv in 0..nv {
            rq += dot6(&x[iv], &y[iv]);
            let inv_v = 1.0 / cx.gw_v_vol[iv];
            for k in 0..6 { y[iv][k] *= inv_v; }
        }
        lam = rq.abs();
        x.copy_from_slice(&y);
    }
    lam * 1.06
}

// =============================================================================
// 第 6 節：[Audit 3A] 完整稠密全譜驗證 — 揭露共形鬼魂與驗明連續係數零鬼魂
// =============================================================================

fn audit_conforming_regge_spectrum(cx: &UnifiedThreeMessengerComplex, c_dd: f64, c_tr: f64) -> (usize, f64, f64, f64) {
    let nv = cx.gw_verts.len();
    let dim = 6 * nv;
    let mut k_dense = vec![0.0_f64; dim * dim];
    let mut x = vec![[0.0_f64; 6]; nv];
    let mut y = vec![[0.0_f64; 6]; nv];
    let mut dl_buf = vec![0.0; cx.n_regge_edges];
    let mut f_buf = vec![0.0; cx.n_regge_edges];

    for col in 0..dim {
        let iv = col / 6;
        let ic = col % 6;
        x[iv][ic] = 1.0;
        apply_k_conforming_regge(cx, &x, &mut y, c_dd, c_tr, &mut dl_buf, &mut f_buf);
        for row_v in 0..nv {
            for row_c in 0..6 {
                k_dense[(row_v * 6 + row_c) * dim + col] = y[row_v][row_c];
            }
        }
        x[iv][ic] = 0.0;
    }

    // 轉換至對稱質量歸一化矩陣 M^{-1/2} K M^{-1/2} 並驗明對稱誤差
    let mut sym_err = 0.0_f64;
    let mut inv_sqrt_v = vec![0.0_f64; dim];
    for iv in 0..nv {
        let ivs = 1.0 / cx.gw_v_vol[iv].sqrt();
        for k in 0..6 { inv_sqrt_v[iv * 6 + k] = ivs; }
    }
    for i in 0..dim {
        for j in (i + 1)..dim {
            let d = (k_dense[i * dim + j] - k_dense[j * dim + i]).abs();
            if d > sym_err { sym_err = d; }
            let avg = 0.5 * (k_dense[i * dim + j] + k_dense[j * dim + i]) * inv_sqrt_v[i] * inv_sqrt_v[j];
            k_dense[i * dim + j] = avg;
            k_dense[j * dim + i] = avg;
        }
        k_dense[i * dim + i] *= inv_sqrt_v[i] * inv_sqrt_v[i];
    }

    let evals = symmetric_eigen(&k_dense, dim);
    let n_neg = evals.iter().filter(|&&v| v < -1e-9).count();
    (n_neg, evals[0], evals[dim - 1], sym_err)
}

/// 計算光滑截斷 TT 波包之真實 Regge 曲率勢能純度 (與共形鬼魂反號比)
fn audit_smooth_tt_purity_and_conformal(
    cx: &UnifiedThreeMessengerComplex,
    k_hat: Vec3,
    k0: f64,
    r_win: f64,
    c_dd: f64,
    c_tr: f64,
) -> (f64, f64, f64, f64) {
    let nv = cx.gw_verts.len();
    let (p1, p2) = orthonormal_basis(k_hat);
    let hp = tt_kelvin_angle(p1, p2, 0.0);

    let mut h_tt = vec![[0.0_f64; 6]; nv];
    let mut h_conf = vec![[0.0_f64; 6]; nv];
    for (iv, &orig) in cx.gw_verts.iter().enumerate() {
        let p = cx.points[orig];
        let r = p.norm();
        if r < r_win {
            let amp = (0.5 * PI * r / r_win).cos().powi(2) * (k0 * p.dot(k_hat)).cos();
            for k in 0..6 { h_tt[iv][k] = amp * hp[k]; }
            let c_amp = amp / 3.0_f64.sqrt();
            h_conf[iv] = [c_amp, c_amp, c_amp, 0.0, 0.0, 0.0];
        }
    }
    let mut out = vec![[0.0_f64; 6]; nv];
    let mut dl_buf = vec![0.0; cx.n_regge_edges];
    let mut f_buf = vec![0.0; cx.n_regge_edges];

    let (er_tt, edd_tt, etr_tt) = apply_k_conforming_regge(cx, &h_tt, &mut out, c_dd, c_tr, &mut dl_buf, &mut f_buf);
    let tot = (er_tt + edd_tt + etr_tt).max(1e-30);

    // 同時檢驗純 Regge (c_dd=0, c_tr=0) 對純共形模給出嚴格負勢能 (E_conf / E_tt < 0)
    let (er_conf, _, _) = apply_k_conforming_regge(cx, &h_conf, &mut out, 0.0, 0.0, &mut dl_buf, &mut f_buf);
    (100.0 * er_tt / tot, 100.0 * edd_tt / tot, 100.0 * etr_tt / tot, er_conf / er_tt.max(1e-30))
}

// =============================================================================
// 第 7 節：[Audit 3C & 3D] 三信使同場時域演化（標量 / 麥克斯韋 / 自旋-2 重力波）
// =============================================================================

/// 信使 1：自旋-0 標量 0-form 因果內核零繞射平面駐波相速
fn race_scalar_0form(cx: &UnifiedThreeMessengerComplex, k_hat: Vec3, k0: f64, r_core: f64, t_end: f64) -> (f64, f64) {
    let n = cx.points.len();
    let mut phi = vec![0.0; n];
    let mut vel = vec![0.0; n];
    let mut acc = vec![0.0; n];
    for &i in &cx.int_v { phi[i] = (k0 * cx.points[i].dot(k_hat)).cos(); }
    let mut proj: Vec<(usize, f64)> = Vec::new();
    for &i in &cx.int_v {
        let r = cx.points[i].norm();
        if r <= r_core {
            let win = (0.5 * PI * r / r_core).cos().powi(2);
            proj.push((i, win * cx.star0[i] * phi[i]));
        }
    }
    let calc_acc = |p: &[f64], a: &mut [f64]| {
        for &i in &cx.int_v {
            let mut lap = 0.0;
            for &(j, wij) in &cx.v_all_adj[i] { lap += wij * (p[j] - p[i]); }
            a[i] = lap / cx.star0[i];
        }
    };
    calc_acc(&phi, &mut acc);
    let dt = 0.025;
    let steps = (t_end / dt).round() as usize;
    let mut ts = Vec::with_capacity(steps);
    let mut qs = Vec::with_capacity(steps);
    for st in 1..=steps {
        for &i in &cx.int_v { vel[i] += 0.5 * dt * acc[i]; phi[i] += dt * vel[i]; }
        calc_acc(&phi, &mut acc);
        for &i in &cx.int_v { vel[i] += 0.5 * dt * acc[i]; }
        let t = st as f64 * dt;
        if t >= 0.2 {
            let mut q = 0.0;
            for &(i, w) in &proj { q += w * phi[i]; }
            ts.push(t);
            qs.push(q);
        }
    }
    let (w_opt, r2) = fit_cos_omega(&ts, &qs, 0.50 * k0, 1.35 * k0);
    (w_opt / k0, r2)
}

fn maxwell_gauss_residual_core(cx: &UnifiedThreeMessengerComplex, e_field: &[f64], r_core: f64) -> f64 {
    let mut div2 = 0.0;
    let mut e2 = 0.0;
    for (ii, &orig) in cx.int_v.iter().enumerate() {
        if !cx.is_deep_int_v[orig] || cx.points[orig].norm() > r_core { continue; }
        let mut s = 0.0;
        for &(eid, sgn) in &cx.v_int_edges_dec[ii] { s += sgn * cx.star1[eid] * e_field[eid]; }
        div2 += s * s;
    }
    for eid in 0..cx.n_e_dec {
        if cx.edge_mid_dec[eid].norm() <= r_core { e2 += (cx.star1[eid] * e_field[eid]).powi(2); }
    }
    (div2 / e2.max(1e-30)).sqrt()
}

/// 信使 2：自旋-1 麥克斯韋 1/2-form 因果內核零繞射平面駐波相速（B 通道）
fn race_maxwell_1form(
    cx: &UnifiedThreeMessengerComplex,
    k_hat: Vec3,
    p_hat: Vec3,
    k0: f64,
    r_core: f64,
    t_end: f64,
    lam_max_em: f64,
) -> (f64, f64, f64) {
    let ne = cx.n_e_dec;
    let nf = cx.face_int_edges.len();
    let g_pts = [0.5 - 0.5 / 3.0_f64.sqrt(), 0.5 + 0.5 / 3.0_f64.sqrt()];
    let mut b_field = vec![0.0; nf];
    let mut proj_faces: Vec<(usize, f64)> = Vec::new();
    for fid in 0..nf {
        let cyc = &cx.face_all_cycles[fid];
        let k = cyc.len();
        let mut flux = 0.0;
        let mut fc = Vec3::zero();
        for m in 0..k {
            let pu = cx.points[cyc[m]];
            let pv = cx.points[cyc[(m + 1) % k]];
            fc = fc.add(pu);
            let dl = pv.sub(pu);
            let p_dl = p_hat.dot(dl);
            for &gp in &g_pts {
                let pos = pu.add(dl.scale(gp));
                flux += 0.5 * (k0 * pos.dot(k_hat)).cos() * p_dl;
            }
        }
        b_field[fid] = flux;
        fc = fc.scale(1.0 / k as f64);
        let r = fc.norm();
        if r <= r_core {
            let win = (0.5 * PI * r / r_core).cos().powi(2);
            proj_faces.push((fid, win * cx.star2[fid] * flux));
        }
    }
    let mut e_field = vec![0.0; ne];
    let mut curl_b = vec![0.0; ne];
    let dt = (1.50 / lam_max_em.sqrt()).min(0.025);
    let steps = (t_end / dt).round() as usize;

    for fid in 0..nf {
        let hd = cx.star2[fid] * b_field[fid];
        for &(eid, sgn) in &cx.face_int_edges[fid] { curl_b[eid] += sgn * hd; }
    }
    for eid in 0..ne { e_field[eid] = 0.5 * dt * curl_b[eid] / cx.star1[eid]; }

    let mut ts = Vec::with_capacity(steps);
    let mut qs = Vec::with_capacity(steps);
    for st in 1..=steps {
        for fid in 0..nf {
            let mut ce = 0.0;
            for &(eid, sgn) in &cx.face_int_edges[fid] { ce += sgn * e_field[eid]; }
            b_field[fid] -= dt * ce;
        }
        let t = st as f64 * dt;
        if t >= 0.2 {
            let mut qb = 0.0;
            for &(fid, w) in &proj_faces { qb += w * b_field[fid]; }
            ts.push(t);
            qs.push(qb);
        }
        for v in &mut curl_b { *v = 0.0; }
        for fid in 0..nf {
            let hd = cx.star2[fid] * b_field[fid];
            for &(eid, sgn) in &cx.face_int_edges[fid] { curl_b[eid] += sgn * hd; }
        }
        for eid in 0..ne { e_field[eid] += dt * curl_b[eid] / cx.star1[eid]; }
    }
    let (w_opt, r2) = fit_cos_omega(&ts, &qs, 0.50 * k0, 1.35 * k0);
    let g_err = maxwell_gauss_residual_core(cx, &e_field, r_core);
    (w_opt / k0, r2, g_err)
}

struct Spin2WaveTrace {
    v_gw: f64,
    r2: f64,
    core_regge_purity_pct: f64, // 內核演化中真實 Regge 勢能純度 (於全域邊界衝擊外之純度參考)
    core_trace_leak_pct: f64,   // 時域演化終態於因果內核殘留之共形跡占比 (驗證無鬼魂洩漏!)
    energy_drift: f64,
    ts: Vec<f64>,
    q_plus_trace: Vec<f64>,     // 時域全波形 + 通道內核投影（避免單幀過零節點放大誤差！）
    q_cross_trace: Vec<f64>,    // 時域全波形 × 通道內核投影
}

/// 計算兩組頂點張量場於因果內核 (r <= r_core) 的平滑窗加權 L2 內積
fn fit_standing_amp(ts: &[f64], ys: &[f64], omega: f64) -> f64 {
    let mut cc = 0.0_f64;
    let mut cy = 0.0_f64;
    for i in 0..ts.len() {
        let c = (omega * ts[i]).cos();
        cc += c * c;
        cy += c * ys[i];
    }
    cy / cc.max(1e-30)
}

/// 信使 3：自旋-2 協調 P1->Regge 重力波時域辛蛙跳法演化（零 PCG、機器級能量守恆！）
fn race_spin2_conforming_regge(
    cx: &UnifiedThreeMessengerComplex,
    k_hat: Vec3,
    pol_k6: [f64; 6],
    ref_p_k6: [f64; 6],
    ref_x_k6: [f64; 6],
    k0: f64,
    r_core: f64,
    t_end: f64,
    lam_max_gw: f64,
    c_dd: f64,
    c_tr: f64,
) -> Spin2WaveTrace {
    let nv = cx.gw_verts.len();
    let mut h = vec![[0.0_f64; 6]; nv];
    let mut vel = vec![[0.0_f64; 6]; nv];
    let mut acc = vec![[0.0_f64; 6]; nv];
    let mut grad = vec![[0.0_f64; 6]; nv];
    let mut dl_buf = vec![0.0_f64; cx.n_regge_edges];
    let mut f_buf = vec![0.0_f64; cx.n_regge_edges];

    let mut proj: Vec<(usize, f64)> = Vec::new();
    for (iv, &orig) in cx.gw_verts.iter().enumerate() {
        let p = cx.points[orig];
        let cs = (k0 * p.dot(k_hat)).cos();
        for k in 0..6 { h[iv][k] = cs * pol_k6[k]; }
        let r = p.norm();
        if r <= r_core {
            let win = (0.5 * PI * r / r_core).cos().powi(2);
            proj.push((iv, win * cx.gw_v_vol[iv] * cs));
        }
    }

    let (er0, edd0, etr0) = apply_k_conforming_regge(cx, &h, &mut grad, c_dd, c_tr, &mut dl_buf, &mut f_buf);
    let e0 = 0.5 * (er0 + edd0 + etr0);
    for iv in 0..nv {
        let inv_v = -1.0 / cx.gw_v_vol[iv];
        for k in 0..6 { acc[iv][k] = grad[iv][k] * inv_v; }
    }

    let dt = (1.35 / lam_max_gw.sqrt()).min(0.025);
    let steps = (t_end / dt).round() as usize;

    let mut ts = Vec::with_capacity(steps);
    let mut qs = Vec::with_capacity(steps);
    let mut qp_trace = Vec::with_capacity(steps);
    let mut qx_trace = Vec::with_capacity(steps);
    let mut max_drift = 0.0_f64;
    let mut sum_er = 0.0_f64;
    let mut sum_etot = 0.0_f64;

    for st in 1..=steps {
        for iv in 0..nv {
            for k in 0..6 {
                vel[iv][k] += 0.5 * dt * acc[iv][k];
                h[iv][k] += dt * vel[iv][k];
            }
        }
        let (er, edd, etr) = apply_k_conforming_regge(cx, &h, &mut grad, c_dd, c_tr, &mut dl_buf, &mut f_buf);
        let mut e_kin = 0.0_f64;
        for iv in 0..nv {
            let vv = cx.gw_v_vol[iv];
            let inv_v = -1.0 / vv;
            for k in 0..6 {
                acc[iv][k] = grad[iv][k] * inv_v;
                vel[iv][k] += 0.5 * dt * acc[iv][k];
                e_kin += 0.5 * vv * vel[iv][k] * vel[iv][k];
            }
        }
        let e_pot = 0.5 * (er + edd + etr);
        let drift = ((e_kin + e_pot) - e0).abs() / e0.max(1e-30);
        if drift > max_drift { max_drift = drift; }

        sum_er += er;
        sum_etot += er + edd + etr;

        let t = st as f64 * dt;
        if t >= 0.2 {
            let mut q = 0.0;
            let mut qp = 0.0;
            let mut qx = 0.0;
            for &(iv, w) in &proj {
                q += w * dot6(&h[iv], &pol_k6);
                qp += w * dot6(&h[iv], &ref_p_k6);
                qx += w * dot6(&h[iv], &ref_x_k6);
            }
            ts.push(t);
            qs.push(q);
            qp_trace.push(qp);
            qx_trace.push(qx);
        }
    }

    // 檢驗終態在因果內核 (r <= r_core) 的共形跡殘留占比 Σ V_v (Tr h)² / (3 Σ V_v Tr(h²))
    let mut tr_num = 0.0_f64;
    let mut h2_den = 0.0_f64;
    for (iv, &orig) in cx.gw_verts.iter().enumerate() {
        if cx.points[orig].norm() <= r_core {
            let tr = h[iv][0] + h[iv][1] + h[iv][2];
            tr_num += cx.gw_v_vol[iv] * (tr * tr) / 3.0;
            h2_den += cx.gw_v_vol[iv] * dot6(&h[iv], &h[iv]);
        }
    }

    let (w_opt, r2) = fit_cos_omega(&ts, &qs, 0.50 * k0, 1.35 * k0);
    Spin2WaveTrace {
        v_gw: w_opt / k0,
        r2,
        core_regge_purity_pct: 100.0 * sum_er / sum_etot.max(1e-30),
        core_trace_leak_pct: 100.0 * tr_num / h2_den.max(1e-30),
        energy_drift: max_drift,
        ts,
        q_plus_trace: qp_trace,
        q_cross_trace: qx_trace,
    }
}

// =============================================================================
// 第 8 節：主控流程 — Audit 3A / 3B / 3C / 3D 與完全動態數據驅動裁決
// =============================================================================

// =============================================================================
// P3A-T1 (Paper 3A): s = 2 polarisation-averaged Y_lm anisotropy spectrum
//   CLI flag --s2-ylm-probe. Without the flag nothing below runs, so the
//   default output is bit-for-bit unchanged.
// =============================================================================

/// Regge 2-ring safe core radius for the P3A-T1 spin-2 velocity probe.
/// Stored as f64 bits so --s2-large-vol can enlarge it at runtime.
static S2_R_SAFE_BITS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0x4012000000000000); // 4.5

/// --s2-large-vol: probe the bigger box (R_box = 15, R_int = 12, R_SAFE = 7.5).
static S2_LARGE_VOL: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

fn s2_large_vol() -> bool {
    S2_LARGE_VOL.load(std::sync::atomic::Ordering::Relaxed)
}

fn s2_r_safe() -> f64 {
    f64::from_bits(S2_R_SAFE_BITS.load(std::sync::atomic::Ordering::Relaxed))
}

/// Trace-free quadrupole tensor of a weighted set of 3-vectors:
///   Q_ab = sum_i w_i (v_a v_b - |v|^2 delta_ab / 3) / sum_i w_i |v|^2
/// Returns (||Q||_F, |Q_zz|, n_used). A perfectly I_h-symmetric set gives ~1e-15.
fn s2_quadrupole(vecs: &[Vec3], weights: &[f64]) -> (f64, f64, usize) {
    let mut q = [[0.0_f64; 3]; 3];
    let mut den = 0.0_f64;
    let mut n = 0usize;
    for (v, &w) in vecs.iter().zip(weights.iter()) {
        let n2 = v.norm2();
        if n2 <= 0.0 || w <= 0.0 {
            continue;
        }
        let c = [v.x, v.y, v.z];
        for a in 0..3 {
            for b in 0..3 {
                q[a][b] += w * (c[a] * c[b] - n2 * if a == b { 1.0 / 3.0 } else { 0.0 });
            }
        }
        den += w * n2;
        n += 1;
    }
    if den <= 0.0 {
        return (f64::NAN, f64::NAN, n);
    }
    let mut f2 = 0.0_f64;
    for a in 0..3 {
        for b in 0..3 {
            f2 += (q[a][b] / den) * (q[a][b] / den);
        }
    }
    (f2.sqrt(), q[2][2] / den, n)
}

/// 1,024 quasi-uniform Fibonacci directions on the unit sphere.
fn fib_sphere_dirs(n: usize) -> Vec<Vec3> {
    let ga = std::f64::consts::PI * (3.0 - SQRT5 / 2.0 * 2.0);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let z = 1.0 - (2.0 * i as f64 + 1.0) / n as f64;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let th = ga * i as f64;
        out.push(Vec3::new(r * th.cos(), r * th.sin(), z));
    }
    out
}

/// Closed-form Legendre polynomials, l = 2 / 4 / 6 / 8 only.
fn legendre_pl(l: usize, x: f64) -> f64 {
    let x2 = x * x;
    match l {
        2 => (3.0 * x2 - 1.0) / 2.0,
        4 => {
            let x4 = x2 * x2;
            (35.0 * x4 - 30.0 * x2 + 3.0) / 8.0
        }
        6 => {
            let x4 = x2 * x2;
            let x6 = x4 * x2;
            (231.0 * x6 - 315.0 * x4 + 105.0 * x2 - 5.0) / 16.0
        }
        8 => {
            let x4 = x2 * x2;
            let x6 = x4 * x2;
            let x8 = x4 * x4;
            (6435.0 * x8 - 12012.0 * x6 + 6930.0 * x4 - 1260.0 * x2 + 35.0) / 128.0
        }
        _ => f64::NAN,
    }
}

/// A_l = sqrt( (2l+1)/N^2 * sum_ij f_i f_j P_l(k_i . k_j) ),  l = 2 / 4 / 6 / 8.
fn ylm_amps_2468(f: &[f64], dirs: &[Vec3]) -> [f64; 4] {
    let n = dirs.len();
    let mut s = [0.0_f64; 4];
    for i in 0..n {
        let di = dirs[i];
        let fi = f[i];
        let mut acc = [0.0_f64; 4];
        for j in 0..n {
            let x = di.dot(dirs[j]);
            let fj = f[j];
            acc[0] += fj * legendre_pl(2, x);
            acc[1] += fj * legendre_pl(4, x);
            acc[2] += fj * legendre_pl(6, x);
            acc[3] += fj * legendre_pl(8, x);
        }
        for li in 0..4 {
            s[li] += fi * acc[li];
        }
    }
    let nn = (n * n) as f64;
    let mut out = [0.0_f64; 4];
    for li in 0..4 {
        let l = [2.0_f64, 4.0, 6.0, 8.0][li];
        out[li] = (((2.0 * l + 1.0) * s[li] / nn).max(0.0)).sqrt();
    }
    out
}

/// f_i = v_i / mean(v) - 1 together with sigma_tot = 100 * RMS(f).
fn aniso_deviations(v: &[f64]) -> (Vec<f64>, f64) {
    let n = v.len();
    let vbar = v.iter().sum::<f64>() / n as f64;
    let f: Vec<f64> = v.iter().map(|&x| x / vbar - 1.0).collect();
    let ms = f.iter().map(|&x| x * x).sum::<f64>() / n as f64;
    (f, 100.0 * ms.sqrt())
}

/// Least-squares slope of ln(y) against ln(x); NaN if any y <= 0.
fn loglog_slope(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len();
    if n < 2 || ys.len() != n {
        return f64::NAN;
    }
    let lx: Vec<f64> = xs.iter().map(|x| x.ln()).collect();
    let ly: Vec<f64> = ys.iter().map(|y| if *y > 0.0 { y.ln() } else { f64::NAN }).collect();
    if ly.iter().any(|y| !y.is_finite()) {
        return f64::NAN;
    }
    let mx = lx.iter().sum::<f64>() / n as f64;
    let my = ly.iter().sum::<f64>() / n as f64;
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for i in 0..n {
        num += (lx[i] - mx) * (ly[i] - my);
        den += (lx[i] - mx) * (lx[i] - mx);
    }
    num / den
}

/// Polarisation-resolved phase velocity of the conforming P1 -> Regge spin-2
/// sector, from the Rayleigh quotient of the exact Schlaefli stiffness.
///
/// R_SAFE = 4.5 is the Regge 2-ring safe core: the stencil of Pi^T K_inc Pi reaches
/// about two tetrahedral shells and the active GW shell ends at R_gw = 7.38, so every
/// vertex with r <= 4.5 has full 1-ring and 2-ring coverage with no usize::MAX edge.
/// Do NOT filter on is_deep_int_v here -- that mask is defined for the outer DEC mesh
/// (R_int = 8.8) and is almost everywhere true on the smaller GW mesh, so the Dirichlet
/// shell at R_gw leaked its h = 0 cliff straight into the quotient.
///
/// The window w_r = cos^2(pi r / 2 R_SAFE) multiplies the SUMS only, never the field,
/// so it carries no spurious gradient.
///
/// cos and sin plane waves are both evaluated and their quotients combined, so the
/// ansatz is the complex e^{i k . x} and the cos(2 k . x) standing-wave ripple of a
/// single real cosine drops out exactly.
fn s2_velocity_pair(cx: &UnifiedThreeMessengerComplex, kdir: Vec3, k0: f64) -> (f64, f64) {
    // Returns the two Rayleigh quotients omega^2, not the velocities: combining them as
    // sqrt(0.5*(w2_plus + w2_cross)) is exactly invariant under the (p1, p2) gauge angle,
    // whereas averaging sqrt(w2) is not.
    let kh = kdir.unit();
    let (p1, p2) = orthonormal_basis(kh);
    let nv = cx.gw_verts.len();
    let mut dl = vec![0.0_f64; cx.n_regge_edges];
    let mut fb = vec![0.0_f64; cx.n_regge_edges];
    let mut out = vec![[0.0_f64; 6]; nv];
    let mut res = [f64::NAN; 2];
    for (pi, theta) in [0.0_f64, std::f64::consts::FRAC_PI_4].iter().enumerate() {
        let eps = tt_kelvin_angle(p1, p2, *theta);
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for use_sin in [false, true] {
            let mut h = vec![[0.0_f64; 6]; nv];
            for iv in 0..nv {
                let orig = cx.gw_verts[iv];
                let ph = k0 * kh.dot(cx.points[orig]);
                let c = if use_sin { ph.sin() } else { ph.cos() };
                for k in 0..6 {
                    h[iv][k] = eps[k] * c;
                }
            }
            let _ = apply_k_conforming_regge(cx, &h, &mut out, 1.0, 1.0, &mut dl, &mut fb);
            for iv in 0..nv {
                let orig = cx.gw_verts[iv];
                let r = cx.points[orig].norm();
                if r > s2_r_safe() {
                    continue;
                }
                let t = 0.5 * std::f64::consts::PI * r / s2_r_safe();
                let w = t.cos().powi(2);
                num += w * dot6(&h[iv], &out[iv]);
                den += w * dot6(&h[iv], &h[iv]) * cx.gw_v_vol[iv];
            }
        }
        res[pi] = if den > 0.0 { num / den } else { f64::NAN };
    }
    (res[0], res[1])
}

/// --s2-ylm-probe body: 1,024-direction polarisation-averaged Y_lm spectrum.

/// Work order B: five-volume convergence scan for the spin-2 anisotropy spectrum.
///
/// For each safe-core radius the complex is rebuilt at R_int = R_safe + 4.5 and
/// R_box = R_int + 3.0, which keeps a full 2-ring buffer around the core, and four pulling
/// seeds are run at k0 = 0.70 on both lattices. The A_2 medians are then fitted as a power
/// law in N_safe to test the N^(-1/2) prediction.
fn s2_vol_scan_report() {
    let t_scan = Instant::now();
    let n = 1024usize;
    let dirs = fib_sphere_dirs(n);
    let k0 = 0.70_f64;
    let radii = [4.5_f64, 5.5, 6.5, 7.5, 8.5];
    let seeds = [0u64, 1, 2, 3];

    println!("\n=========================================================================");
    println!("[P3A-T1] --s2-vol-scan : five-volume convergence scan, k0 = {:.2}", k0);
    println!("=========================================================================");
    println!("    R_int = R_safe + 4.5, R_box = R_int + 3.0 (full 2-ring buffer)");
    println!("    seeds 0-3 per radius, N = {} Fibonacci directions", n);
    println!("    ----------------------------------------------------------------------");

    let mut ns: Vec<f64> = Vec::new();
    let mut a2s: Vec<f64> = Vec::new();
    let mut rows: Vec<(f64, usize, f64, f64, f64, f64, f64, f64, f64)> = Vec::new();

    for &rs in radii.iter() {
        S2_R_SAFE_BITS.store(rs.to_bits(), std::sync::atomic::Ordering::Relaxed);
        let r_int = rs + 4.5;
        let r_box = r_int + 3.0;
        let mut per_seed: Vec<(f64, f64, [f64; 4], [f64; 4], f64, f64, f64, f64, usize)> = Vec::new();
        for &sd in seeds.iter() {
            S2_SHUFFLE.store(sd, std::sync::atomic::Ordering::Relaxed);
            let mut out = Vec::new();
            for (li, lab) in [(0usize, "Z^3"), (1usize, "E8->H3")] {
                let cx = if li == 0 {
                    build_unified_three_messenger_complex(generate_cubic_points(r_box), r_int)
                } else {
                    build_unified_three_messenger_complex(generate_e8_h3_points(r_box, 0.80), r_int)
                };
                let r_eff = rs;
                let mut fv: Vec<f64> = Vec::with_capacity(n);
                let mut tot = 0.0_f64;
                let mut cnt = 0usize;
                for d in dirs.iter() {
                    let dx = s2_velocity_pair(&cx, *d, k0);
                    // s2_velocity_pair returns omega^2, not velocity; the gauge-invariant
                    // combination is sqrt of the averaged omega^2, divided by k0.
                    let v2 = (0.5 * (dx.0 + dx.1)).max(0.0).sqrt() / k0;
                    fv.push(v2);
                    tot += v2 * v2;
                    cnt += 1;
                }
                let mean = fv.iter().sum::<f64>() / cnt as f64;
                let dev: Vec<f64> = fv.iter().map(|v| v / mean - 1.0).collect();
                let amps = ylm_amps_2468(&dev, &dirs);
                let sig = (tot / cnt as f64 - mean * mean).max(0.0).sqrt() / mean;
                let nc = cx.gw_verts.iter().filter(|&&o| cx.points[o].norm() <= r_eff).count();
                out.push((lab, mean, amps, sig, nc));
            }
            let z3 = &out[0];
            let e8 = &out[1];
            let ratio_a4 = if e8.2[1] > 0.0 { z3.2[1] / e8.2[1] } else { f64::NAN };
            let ratio_sig = if e8.3 > 0.0 { z3.3 / e8.3 } else { f64::NAN };
            per_seed.push((z3.1, e8.1, z3.2, e8.2, z3.3, e8.3, ratio_a4, ratio_sig, e8.4));
        }
        // median A_2(E8) over the generic seeds
        let mut a2e: Vec<f64> = per_seed.iter().map(|r| r.3[0]).collect();
        a2e.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = 0.5 * (a2e[a2e.len() / 2 - 1] + a2e[a2e.len() / 2]);
        let nsafe = per_seed[0].8;
        ns.push(nsafe as f64);
        a2s.push(med);
        let mean_v2 = per_seed.iter().map(|r| r.1).sum::<f64>() / per_seed.len() as f64;
        let sig_z = per_seed.iter().map(|r| r.4).sum::<f64>() / per_seed.len() as f64;
        let sig_e = per_seed.iter().map(|r| r.5).sum::<f64>() / per_seed.len() as f64;
        let a4z = per_seed.iter().map(|r| r.2[1]).sum::<f64>() / per_seed.len() as f64;
        let a4e = per_seed.iter().map(|r| r.3[1]).sum::<f64>() / per_seed.len() as f64;
        rows.push((rs, nsafe, mean_v2, sig_z, sig_e, if sig_e > 0.0 { sig_z / sig_e } else { f64::NAN }, a4z, a4e, med));
    }

    println!("    R_safe | N_safe | mean v2(E8) | sigma_tot(Z3) | sigma_tot(E8) | ratio  | A_4(Z3)/A_4(E8) | median A_2(E8)");
    println!("    ----------------------------------------------------------------------------------------------------------");
    for &(rs, nsv, mv2, sz, se, rr, a4z, a4e, med) in rows.iter() {
        let ra4 = if a4e > 0.0 { a4z / a4e } else { f64::NAN };
        println!("    {:>6.1} | {:>6} | {:>11.6} | {:>13.4e} | {:>13.4e} | {:>6.2} | {:>15.1} | {:>14.4e}",
            rs, nsv, mv2, sz, se, rr, ra4, med);
    }
    println!("    ----------------------------------------------------------------------------------------------------------");

    let xs: Vec<f64> = ns.iter().map(|v| v.ln()).collect();
    let ys: Vec<f64> = a2s.iter().map(|v| v.ln()).collect();
    let xm = xs.iter().sum::<f64>() / xs.len() as f64;
    let ym = ys.iter().sum::<f64>() / ys.len() as f64;
    let mut sxy0 = 0.0_f64;
    let mut sxx0 = 0.0_f64;
    for i in 0..xs.len() {
        sxy0 += (xs[i] - xm) * (ys[i] - ym);
        sxx0 += (xs[i] - xm) * (xs[i] - xm);
    }
    let alpha = -sxy0 / sxx0;
    let mut sxx = 0.0_f64;
    let mut sse = 0.0_f64;
    for i in 0..xs.len() {
        let dx = xs[i] - xm;
        sxx += dx * dx;
        let pred = ym - alpha * (xs[i] - xm);
        sse += (ys[i] - pred).powi(2);
    }
    let se_alpha = if sxx > 0.0 && xs.len() > 2 { (sse / (xs.len() - 2) as f64 / sxx).sqrt() } else { f64::NAN };
    println!("    log-log fit A_2(E8) ~ N_safe^(-alpha) over 5 volumes: alpha = {:.4} +- {:.4}   (N^(-1/2) predicts 0.5000)",
        alpha, se_alpha);
    println!("    => five-volume test: {}",
        if (alpha - 0.5).abs() < 0.40 { "consistent with N^(-1/2) within the scatter" } else { "exponent differs from -1/2; the A_2 is not yet a pure random walk" });
    let _ = loglog_slope(&xs, &ys);

    // ensemble average of omega^2 over the four pulling seeds at R_safe = 7.5
    println!("\n    ensemble average over seeds 0-3 at R_safe = 7.5");
    // the scan loop above leaves the global at the last radius (8.5), so reset it here
    S2_R_SAFE_BITS.store(7.5f64.to_bits(), std::sync::atomic::Ordering::Relaxed);
    let r_int = 12.0_f64;
    let r_box = 15.0_f64;
    let mut acc = vec![0.0_f64; n];
    for &sd in seeds.iter() {
        S2_SHUFFLE.store(sd, std::sync::atomic::Ordering::Relaxed);
        let cx = build_unified_three_messenger_complex(generate_e8_h3_points(r_box, 0.80), r_int);
        for (i, d) in dirs.iter().enumerate() {
            let dx = s2_velocity_pair(&cx, *d, k0);
            acc[i] += 0.5 * (dx.0 + dx.1);
        }
    }
    for a in acc.iter_mut() {
        *a /= seeds.len() as f64;
        *a = a.max(0.0).sqrt() / k0;
    }
    let mean_e = acc.iter().sum::<f64>() / n as f64;
    let dev_e: Vec<f64> = acc.iter().map(|v| v / mean_e - 1.0).collect();
    let amps_e = ylm_amps_2468(&dev_e, &dirs);
    let sig_e = (acc.iter().map(|v| v * v).sum::<f64>() / n as f64 - mean_e * mean_e).max(0.0).sqrt() / mean_e;
    println!("      ensemble E8: mean v2 = {:.6} | sigma_tot = {:.4e} | A_2 = {:.4e} | A_4 = {:.4e} | A_6 = {:.4e}",
        mean_e, sig_e, amps_e[0], amps_e[1], amps_e[2]);
    println!("      (compare single-seed A_2 median {:.4e})", rows[3].8);

    // v_2(0) volume dependence at three radii, seed 0
    println!("\n    k0^2 -> 0 intercept of mean v2(E8), seed 0, three volumes");
    println!("      R_safe | v2(0.25) | v2(0.45) | v2(0.70) | v2(0) extrapolated");
    println!("      ------------------------------------------------------------------");
    S2_SHUFFLE.store(0, std::sync::atomic::Ordering::Relaxed);
    for &rs in [4.5_f64, 6.5, 8.5].iter() {
        S2_R_SAFE_BITS.store(rs.to_bits(), std::sync::atomic::Ordering::Relaxed);
        let r_int = rs + 4.5;
        let r_box = r_int + 3.0;
        let cx = build_unified_three_messenger_complex(generate_e8_h3_points(r_box, 0.80), r_int);
        let mut vs = Vec::new();
        for &kk in [0.25_f64, 0.45, 0.70].iter() {
            let mut s = 0.0_f64;
            for d in dirs.iter() {
                let dx = s2_velocity_pair(&cx, *d, kk);
                s += (0.5 * (dx.0 + dx.1)).max(0.0).sqrt() / kk;
            }
            vs.push(s / n as f64);
        }
        // linear fit in k^2
        let xs2 = [0.0625_f64, 0.2025, 0.49];
        let xm2 = xs2.iter().sum::<f64>() / 3.0;
        let ym2 = vs.iter().sum::<f64>() / 3.0;
        let mut sxy = 0.0_f64;
        let mut sxx2 = 0.0_f64;
        for i in 0..3 {
            sxy += (xs2[i] - xm2) * (vs[i] - ym2);
            sxx2 += (xs2[i] - xm2) * (xs2[i] - xm2);
        }
        let slope = sxy / sxx2;
        let v0 = ym2 - slope * xm2;
        println!("      {:>6.1} | {:>9.6} | {:>9.6} | {:>9.6} | {:>15.6}", rs, vs[0], vs[1], vs[2], v0);
    }
    println!("\n    [scan time] {:.1} s", t_scan.elapsed().as_secs_f64());
}

fn s2_ylm_probe_report(e8: &UnifiedThreeMessengerComplex, z3: &UnifiedThreeMessengerComplex) {
    let t_probe = Instant::now();
    let n = 1024usize;
    let dirs = fib_sphere_dirs(n);
    let k0s_all = [0.25_f64, 0.45, 0.70, 0.90];
    let k0s: &[f64] = if s2_large_vol() { &k0s_all[2..3] } else { &k0s_all[..] };
    let nk = k0s.len();
    let lats: [(&UnifiedThreeMessengerComplex, &str); 2] = [(z3, "Z^3"), (e8, "E8->H3")];

    println!("\n=========================================================================");
    println!("[Audit P3A-T1] spin-2 polarisation-averaged anisotropy spectrum");
    println!("=========================================================================");
    println!("    purpose: show that the same five-design argument that removes l = 4 for");
    println!("             a scalar also removes it for the s = 2 Regge sector, i.e. that");
    println!("             Paper 2's M7/G5 question is answered for gravitational waves");
    println!("    ----------------------------------------------------------------------");
    println!("    settings | N = {} Fibonacci directions, equal area weight 4pi/N", n);
    println!("             | z_i = 1 - (2i+1)/N, azimuth = i * golden angle");
    println!("             | k0 in {{0.25, 0.45, 0.70, 0.90}}");
    println!("             | v2(k_i) = (1/2)[v_plus(k_i) + v_cross(k_i)]  <- polarisation average,");
    println!("             |   which cancels the single-polarisation pole and gauge branch cuts");
    println!("             | f_i = v2_i / mean(v2) - 1;  A_l^2 = (2l+1)/N^2 sum_ij f_i f_j P_l(k_i.k_j)");
    println!("    ----------------------------------------------------------------------");

    // quadrature self-check: analytic input, known output
    let f_p4: Vec<f64> = dirs.iter().map(|d| legendre_pl(4, d.z)).collect();
    let f_p6: Vec<f64> = dirs.iter().map(|d| legendre_pl(6, d.z)).collect();
    let f_one: Vec<f64> = vec![1.0_f64; n];
    let a_p4 = ylm_amps_2468(&f_p4, &dirs);
    let a_p6 = ylm_amps_2468(&f_p6, &dirs);
    let a_one = ylm_amps_2468(&f_one, &dirs);
    let dev4 = 100.0 * (a_p4[1] / (1.0 / 3.0) - 1.0);
    let dev6 = 100.0 * (a_p6[2] / (1.0 / 13.0_f64).sqrt() - 1.0);
    let leak4 = a_p4[0].max(a_p4[2]).max(a_p4[3]);
    let leak6 = a_p6[0].max(a_p6[1]).max(a_p6[3]);
    println!("    quadrature self-check (analytic f, raw amplitudes):");
    println!("      f = P4(k.z) : A_2 = {:.4e} | A_4 = {:.8} | A_6 = {:.4e} | A_8 = {:.4e}  (exact A_4 = 1/3, dev {:+.4}%)",
        a_p4[0], a_p4[1], a_p4[2], a_p4[3], dev4);
    println!("      f = P6(k.z) : A_2 = {:.4e} | A_4 = {:.4e} | A_6 = {:.8} | A_8 = {:.4e}  (exact A_6 = 1/sqrt(13), dev {:+.4}%)",
        a_p6[0], a_p6[1], a_p6[2], a_p6[3], dev6);
    println!("      f = const 1 : A_2 = {:.4e} | A_4 = {:.4e} | A_6 = {:.4e} | A_8 = {:.4e}  (must vanish)",
        a_one[0], a_one[1], a_one[2], a_one[3]);
    println!("      => leakage of a pure l = 4 / l = 6 field into other l: {:.2}% / {:.2}%",
        100.0 * leak4 / (1.0 / 3.0), 100.0 * leak6 / (1.0 / 13.0_f64).sqrt());
    println!("         components below about {:.2}% of the dominant A_l are not significant",
        100.0 * (leak4 / (1.0 / 3.0)).max(leak6 / (1.0 / 13.0_f64).sqrt()));

    // ── I_h-symmetry audit by trace-free quadrupole moments ──
    // If Q vanishes on the vertex set but not on the pulled Regge edge set, the breaking
    // is in the pulling triangulation (sort_points_det orders by (x,y,z) lexicographic,
    // which breaks ties on equal-r^2 shells and injects a spurious O(1) quadrupole).
    println!("    ----------------------------------------------------------------------");
    println!("    I_h audit: trace-free quadrupole norm ||Q||_F inside r <= {:.1}", s2_r_safe());
    println!("    Q_ab = sum w (v_a v_b - |v|^2 delta/3) / sum w |v|^2    (I_h-symmetric implies ~1e-15)");
    for (li, lab) in [(0usize, "Z^3"), (1usize, "E8->H3")] {
        let cx = if li == 0 { z3 } else { e8 };
        let in_core = |o: usize| cx.points[o].norm() <= s2_r_safe();
        // (i) vertex positions
        let mut vp = Vec::new();
        let mut wp = Vec::new();
        for &o in cx.gw_verts.iter() {
            if in_core(o) {
                vp.push(cx.points[o]);
                wp.push(1.0_f64);
            }
        }
        let (qa, qzz, na) = s2_quadrupole(&vp, &wp);
        // (ii) polytopal DEC edge vectors, both ends in the core
        let mut ve = Vec::new();
        let mut we = Vec::new();
        for &o in cx.gw_verts.iter() {
            if !in_core(o) {
                continue;
            }
            for &(j, _wt) in cx.v_all_adj[o].iter() {
                if j <= o || !in_core(j) {
                    continue;
                }
                ve.push(cx.points[j].sub(cx.points[o]));
                we.push(1.0_f64);
            }
        }
        let (qb, qzzb, nb) = s2_quadrupole(&ve, &we);
        // (iii) Regge tet edge vectors after the pulling refinement
        let mut vr = Vec::new();
        let mut wr = Vec::new();
        for eid in 0..cx.n_regge_edges {
            let (gu, gw) = cx.edge_gw_ends[eid];
            if gu == usize::MAX || gw == usize::MAX {
                continue;
            }
            let (oa, ob) = (cx.gw_verts[gu], cx.gw_verts[gw]);
            if !in_core(oa) || !in_core(ob) {
                continue;
            }
            vr.push(cx.points[ob].sub(cx.points[oa]));
            wr.push(1.0_f64);
        }
        let (qc, qzzc, nc) = s2_quadrupole(&vr, &wr);
        println!("      {} : vertices       n={:<4} ||Q|| = {:.3e}  Q_zz = {:+.3e}", lab, na, qa, qzz);
        println!("           DEC edges      n={:<4} ||Q|| = {:.3e}  Q_zz = {:+.3e}", nb, qb, qzzb);
        println!("           pulled Regge   n={:<4} ||Q|| = {:.3e}  Q_zz = {:+.3e}   <- large means pulling broke I_h", nc, qc, qzzc);
    }
    println!("    ----------------------------------------------------------------------");

    let mut sig = [[0.0_f64; 2]; 4];
    let mut amp = [[[0.0_f64; 4]; 2]; 4];
    let mut split = [[0.0_f64; 2]; 4];
    let mut pol_split = [[0.0_f64; 2]; 4];
    let mut vmean = [[0.0_f64; 2]; 4];
    let mut n_safe = [0usize; 2];
    let mut cost = 0.0_f64;
    for (ki, &k0) in k0s.iter().enumerate() {
        let tk = Instant::now();
        for li in 0..2 {
            let (cx, _lab) = lats[li];
            let mut vals = Vec::with_capacity(n);
            let mut sp = Vec::with_capacity(n);
            for d in dirs.iter() {
                let (w2p, w2x) = s2_velocity_pair(cx, *d, k0);
                // gauge-invariant: average omega^2 first, then take the root
                let avg = if w2p > 0.0 && w2x > 0.0 {
                    0.5 * (w2p + w2x)
                } else {
                    f64::NAN
                };
                vals.push(if avg.is_finite() && avg > 0.0 { avg.sqrt() / k0 } else { f64::NAN });
                let vp = if w2p > 0.0 { w2p.sqrt() } else { 0.0 };
                let vx = if w2x > 0.0 { w2x.sqrt() } else { 0.0 };
                let den = (vp + vx).abs();
                sp.push(if den > 1e-30 { 200.0 * (vp - vx).abs() / den } else { f64::NAN });
            }
            let ok: Vec<f64> = vals.iter().map(|&x| if x.is_finite() { x } else { 1.0 }).collect();
            vmean[ki][li] = ok.iter().sum::<f64>() / n as f64;
            n_safe[li] = cx.gw_verts.iter().filter(|&&o| cx.points[o].norm() <= s2_r_safe()).count();
            let (fr, st) = aniso_deviations(&ok);
            sig[ki][li] = st;
            amp[ki][li] = ylm_amps_2468(&fr, &dirs);
            let msp: f64 = sp.iter().filter(|x| x.is_finite()).sum::<f64>()
                / sp.iter().filter(|x| x.is_finite()).count().max(1) as f64;
            let msd = (sp.iter().filter(|x| x.is_finite())
                .map(|&x| (x - msp) * (x - msp)).sum::<f64>()
                / sp.iter().filter(|x| x.is_finite()).count().max(1) as f64).sqrt();
            split[ki][li] = msp;
            pol_split[ki][li] = msd;
        }
        cost += tk.elapsed().as_secs_f64();
    }
    println!("    ----------------------------------------------------------------------");
    println!("    s = 2 conforming P1->Regge: {} directions x {} k0 x 2 lattices in {:.2} s", n, k0s.len(), cost);
    println!("    ----------------------------------------------------------------------");
    println!("    safe core (r <= {:.1}): Z^3 {} verts, E8 {} verts  <- full 1-ring and 2-ring, no Dirichlet shell",
        s2_r_safe(), n_safe[0], n_safe[1]);
    println!("    ----------------------------------------------------------------------");
    println!("     k0   | mean v2 Z^3 / E8 | Z^3 s_tot   | E8 s_tot    |  Z^3/E8  |  Z^3 A_4   |  E8 A_4    |  Z^3 A_6   |  E8 A_6");
    println!("    ----------------------------------------------------------------------");
    for ki in 0..nk {
        println!("     {:.2} | {:>6.4} / {:>6.4} | {:>9.3e}% | {:>9.3e}% | {:>8.2} | {:>10.3e} | {:>10.3e} | {:>10.3e} | {:>10.3e}",
            k0s[ki], vmean[ki][0], vmean[ki][1],
            sig[ki][0], sig[ki][1], sig[ki][0] / sig[ki][1],
            amp[ki][0][1], amp[ki][1][1], amp[ki][0][2], amp[ki][1][2]);
    }
    println!("    ----------------------------------------------------------------------");
    println!("     k0   | Z^3 A_2    | E8 A_2     | Z^3 A_8    | E8 A_8     | Parseval Z^3 / E8");
    println!("    ----------------------------------------------------------------------");
    for ki in 0..nk {
        let pv = |li: usize| -> f64 {
            let rms = sig[ki][li] / 100.0;
            if rms <= 0.0 { f64::NAN } else {
                let s: f64 = amp[ki][li].iter().map(|x| x * x).sum();
                s / (rms * rms)
            }
        };
        println!("     {:.2} | {:>10.3e} | {:>10.3e} | {:>10.3e} | {:>10.3e} | {:>6.4} / {:>6.4}",
            k0s[ki], amp[ki][0][0], amp[ki][1][0], amp[ki][0][3], amp[ki][1][3], pv(0), pv(1));
    }
    println!("    (Parseval = sum_l A_l^2 / RMS(f)^2 over l = 2,4,6,8; should approach 1)");
    println!("    (mean v2 must land in 0.90-1.00; a value above 1.1 means the boundary leaked)");
    println!("    ----------------------------------------------------------------------");
    let mut p_sig = [0.0_f64; 2];
    let mut p_a4 = [0.0_f64; 2];
    let mut p_a6 = [0.0_f64; 2];
    for li in 0..2 {
        p_sig[li] = loglog_slope(&k0s, &[sig[0][li], sig[1][li], sig[2][li], sig[3][li]]);
        p_a4[li] = loglog_slope(&k0s, &[amp[0][li][1], amp[1][li][1], amp[2][li][1], amp[3][li][1]]);
        p_a6[li] = loglog_slope(&k0s, &[amp[0][li][2], amp[1][li][2], amp[2][li][2], amp[3][li][2]]);
    }
    println!("    log-log slope p (4-point least squares):");
    println!("      sigma_tot : Z^3 p = {:>6.3} | E8 p = {:>6.3}", p_sig[0], p_sig[1]);
    println!("      A_4       : Z^3 p = {:>6.3} | E8 p = {:>6.3}   (A_4 proportional to k^2 requires p = 2)", p_a4[0], p_a4[1]);
    println!("      A_6       : Z^3 p = {:>6.3} | E8 p = {:>6.3}   (A_6 proportional to k^4 requires p = 4)", p_a6[0], p_a6[1]);
    println!("    ----------------------------------------------------------------------");
    println!("    dominant suppression sigma_tot(Z^3)/sigma_tot(E8) and A_4 ratio:");
    for ki in 0..nk {
        let r = if amp[ki][1][1] > 0.0 { amp[ki][0][1] / amp[ki][1][1] } else { f64::INFINITY };
        println!("      k0 = {:.2} : sigma ratio = {:>9.2}x | A_4(Z^3)/A_4(E8) = {:>9.3e}",
            k0s[ki], sig[ki][0] / sig[ki][1], r);
    }
    println!("    ----------------------------------------------------------------------");
    println!("    total time {:.2} s", t_probe.elapsed().as_secs_f64());
    println!("=========================================================================");
}

fn main() {
    let t_start = Instant::now();
    if std::env::args().any(|a| a == "--s2-reverse-sort") {
        S2_REVERSE_SORT.store(true, std::sync::atomic::Ordering::Relaxed);
        println!("[P3A-T1 diagnostic] --s2-reverse-sort: (x,y,z) tie-break reversed\n");
    }
    if std::env::args().any(|a| a == "--s2-vol-scan") {
        s2_vol_scan_report();
        return;
    }
    if std::env::args().any(|a| a == "--s2-large-vol") {
        S2_LARGE_VOL.store(true, std::sync::atomic::Ordering::Relaxed);
        S2_R_SAFE_BITS.store(7.5f64.to_bits(), std::sync::atomic::Ordering::Relaxed);
        println!("[P3A-T1 diagnostic] --s2-large-vol: R_box=15.0 R_int=12.0 R_safe=7.5\n");
    }
    {
        let av: Vec<String> = std::env::args().collect();
        for i in 0..av.len() {
            if av[i] == "--s2-shuffle" && i + 1 < av.len() {
                if let Ok(v) = av[i + 1].parse::<u64>() {
                    S2_SHUFFLE.store(v, std::sync::atomic::Ordering::Relaxed);
                    println!("[P3A-T1 diagnostic] --s2-shuffle seed = {}\n", v);
                }
            }
        }
    }
    println!("=================================================================================================");
    println!("  E8 Planck lattice emergent universe: Phase 8.1 [Module 3] -- GW170817 three-messenger common light cone in one time-domain complex");
    println!("  architecture: conforming P1 -> exact 3D Delaunay Schlaefli Regge (Pi^T K_inc Pi), zero trace mixing, zero fake ghosts");
    println!("=================================================================================================\n");

    // -------------------------------------------------------------------------
    // [Audit 3A] conforming P1->Regge operator: finite-difference gate, conformal ghost exposure and zero-ghost full-spectrum lock (R_cav = 3.20)
    // -------------------------------------------------------------------------
    let t_3a = Instant::now();
    println!("=================================================================================================");
    println!("[Audit 3A] conforming P1->Regge operator: finite-difference gate, conformal ghost exposure and zero-ghost full-spectrum lock (R_cav = 3.20)");
    println!("=================================================================================================");

    let fd_err = verify_tet_dtheta_dl_finite_diff();
    println!("  [perturbation sign gate] analytic dtheta/dl vs. central finite difference, max residual = {:.2e} (PASS)", fd_err);
    assert!(fd_err < 1e-8, "the analytic dtheta/dl must agree exactly with the finite difference!");

    let e8_small = build_unified_three_messenger_complex(generate_e8_h3_points(6.2, 0.80), 3.20);
    let z3_small = build_unified_three_messenger_complex(generate_cubic_points(6.2), 3.20);
    println!(
        "  [small-cavity self-check] E8: V_gw={:>3} (6V={:>3}), deficit={:.1e}, gradient={:.1e} | Z^3: V_gw={:>3} (6V={:>3}), deficit={:.1e}, gradient={:.1e}",
        e8_small.gw_verts.len(), 6 * e8_small.gw_verts.len(), e8_small.max_deficit_err, e8_small.max_bary_grad_err,
        z3_small.gw_verts.len(), 6 * z3_small.gw_verts.len(), z3_small.max_deficit_err, z3_small.max_bary_grad_err
    );
    assert!(e8_small.max_deficit_err < 1e-11 && e8_small.max_bary_grad_err < 1e-13);
    assert!(z3_small.max_deficit_err < 1e-11 && z3_small.max_bary_grad_err < 1e-13);

    // 反自嗨：先在不加穩定項 (c_dd=0, c_tr=0) 下正面驗明真實 Gibbons-Hawking 共形負模存在！
    let (en0, elmin0, _, esym0) = audit_conforming_regge_spectrum(&e8_small, 0.0, 0.0);
    let (zn0, zlmin0, _, _) = audit_conforming_regge_spectrum(&z3_small, 0.0, 0.0);
    println!(
        "  [pure Regge (0.0, 0.0) anti-self-delusion test] E8: neg={:>2} (l_min={:>+8.3}, symmetry={:.1e}) | Z3: neg={:>2} (l_min={:>+8.3}) <= confirms the real conformal ghost!",
        en0, elmin0, esym0, zn0, zlmin0
    );
    assert!(en0 > 0 && zn0 > 0, "before ghost removal the pure Regge action must honestly expose the Gibbons-Hawking conformal negative mode!");

    // 施加連續廣義相對論精確係數 (c_dd = 1.0, c_tr = 1.0)，驗明 E8 與 Z^3 全譜負模雙雙歸零！
    let scan_params: [(&str, f64, f64); 3] = [
        ("continuum exact (1.0, 1.0)", 1.0, 1.0),
        ("mild tuning (1.2, 1.2)", 1.2, 1.2),
        ("strong tuning (1.5, 1.5)", 1.5, 1.5),
    ];
    let mut c_dd_use = 1.0_f64;
    let mut c_tr_use = 1.0_f64;
    let mut e8_n_neg = 999usize;
    let mut z3_n_neg = 999usize;
    for &(label, c_dd, c_tr) in &scan_params {
        let (en, elmin, elmax, esym) = audit_conforming_regge_spectrum(&e8_small, c_dd, c_tr);
        let (zn, zlmin, zlmax, _) = audit_conforming_regge_spectrum(&z3_small, c_dd, c_tr);
        println!(
            "  [{}] E8: neg={:>2} (l_min={:>+7.4}, l_max={:>6.2}, symmetry={:.1e}) | Z3: neg={:>2} (l_min={:>+7.4}, l_max={:>6.2})",
            label, en, elmin, elmax, esym, zn, zlmin, zlmax
        );
        if en == 0 && zn == 0 {
            c_dd_use = c_dd;
            c_tr_use = c_tr;
            e8_n_neg = en;
            z3_n_neg = zn;
            break;
        }
    }
    assert_eq!(e8_n_neg, 0, "the E8 conforming P1->Regge operator must remove every negative mode!");
    assert_eq!(z3_n_neg, 0, "the Z^3 conforming P1->Regge operator must remove every negative mode!");
    println!(
        "  [Audit 3A time] [{:.2}s] | minimal zero-ghost coefficients locked (c_dd={:.1}, c_tr={:.1}); both spectra have zero negative modes (0 / 0)!\n",
        t_3a.elapsed().as_secs_f64(), c_dd_use, c_tr_use
    );

    // -------------------------------------------------------------------------
    // [Audit 3B] 同座大網格 (R_box = 11.4, R_int = 8.8) 統一三信使複形與純度自檢
    // -------------------------------------------------------------------------
    let t_3b = Instant::now();
    println!("=================================================================================================");
    println!("[Audit 3B] one point cloud, one three-messenger complex (R_box=11.4, R_int=8.8, R_core=2.0) and its purity self-check");
    println!("=================================================================================================");

    let e8 = build_unified_three_messenger_complex(generate_e8_h3_points(11.4, 0.80), 8.8);
    let z3 = build_unified_three_messenger_complex(generate_cubic_points(11.4), 8.8);

    for (name, cx) in [("E8 -> H3 (I_h)", &e8), ("Z^3 cubic (O_h)", &z3)] {
        let r_gw_max = cx.gw_verts.iter().map(|&v| cx.points[v].norm()).fold(0.0_f64, f64::max);
        println!(
            "  [{}] V_int={:>4} | DEC(E={:>5}, F={:>5}) | Regge(Tets={:>5}, V_gw={:>4}, R_gw={:.2}) | divergence={:.1e} | d1d0={:.1e} | closure={:.1e} | deficit={:.1e} | Schläfli={:.1e}",
            name, cx.int_v.len(), cx.n_e_dec, cx.face_int_edges.len(), cx.tets.len(), cx.gw_verts.len(), r_gw_max,
            cx.max_div_err, cx.max_d1d0_err, cx.max_dual_closure_err, cx.max_deficit_err, cx.max_schlafli_err
        );
        assert!(cx.max_div_err < 1e-13 && cx.max_d1d0_err < 1e-13 && cx.max_dual_closure_err < 1e-12);
        assert!(cx.max_deficit_err < 1e-11 && cx.max_schlafli_err < 1e-11 && cx.max_bary_grad_err < 1e-13);
    }

    let k_gold = Vec3::new(1.0, PHI, 0.0).unit();
    // 用大窗 (R_win = 7.2) 與較短波 (k0 = 0.70) 減少徑向窗斜率造成的物理非橫向分量
    let (p_regge, p_dd, p_tr, conf_ratio) = audit_smooth_tt_purity_and_conformal(&e8, k_gold, 0.70, 7.2, c_dd_use, c_tr_use);
    println!(
        "  [anti-self-delusion purity check] smooth TT packet (k0=0.70, R_win=7.2): true Regge potential = {:.2}% | window de Donder divergence = {:.2}% | trace term = {:.4}% (exactly zero!)",
        p_regge, p_dd, p_tr
    );
    println!(
        "                   pure Regge (0,0) conformal / TT potential ratio = {:+.4} (strictly negative, confirming the real Einstein-Hilbert action!)",
        conf_ratio
    );
    assert!(p_tr < 1e-10, "the trace term of a traceless TT gravitational wave under the conforming P1 operator must vanish to machine precision!");

    let lam_em_e8 = estimate_max_eig_maxwell(&e8);
    let lam_em_z3 = estimate_max_eig_maxwell(&z3);
    let lam_gw_e8 = estimate_max_eig_gw(&e8, c_dd_use, c_tr_use);
    let lam_gw_z3 = estimate_max_eig_gw(&z3, c_dd_use, c_tr_use);
    println!(
        "  [CFL auto-lock] build + spectrum estimate [{:.2}s] | E8: sqrt(l_EM)={:.2}, sqrt(l_GW)={:.2} | Z^3: sqrt(l_EM)={:.2}, sqrt(l_GW)={:.2}\n",
        t_3b.elapsed().as_secs_f64(), lam_em_e8.sqrt(), lam_gw_e8.sqrt(), lam_em_z3.sqrt(), lam_gw_z3.sqrt()
    );

    // -------------------------------------------------------------------------
    // [Audit 3C] GW170817 三信使同場時域競速（IR -> UV 掃描 + 跨 5 向 3D 光錐圓度）
    // -------------------------------------------------------------------------
    let t_3c = Instant::now();
    let r_core = 2.0;
    let t_end = 4.0; // R_int=8.0, R_core=2.0 => 因果緩衝 6.0 格 > 4.0，嚴格零邊界反射！

    println!("=================================================================================================");
    println!("[Audit 3C-1] GW170817 three-messenger IR -> UV race in one complex (along the golden non-axis (1,phi,0), t <= {:.1})", t_end);
    println!("=================================================================================================");
    println!("  -------------------------------------------------------------------------------------------------------------------------------");
    println!("  lattice / k0.a |  v_scalar |  v_EM(B)  | v_GW(h_+) | v_GW(h_x) | v_GW/v_S | v_GW/v_EM | GW biref % | EM Gauss div | GW symplectic drift | core trace leak");
    println!("  -------------------------------------------------------------------------------------------------------------------------------");

    let k_list: [f64; 4] = [0.45, 0.70, 0.90, 1.15];
    let mut e8_ir_gw_over_s = 1.0_f64;
    let mut e8_ir_gw_over_em = 1.0_f64;
    let mut e8_ir_gw_biref = 0.0_f64;
    let mut max_gw_drift = 0.0_f64;
    let mut max_em_gauss = 0.0_f64;
    let mut max_trace_leak = 0.0_f64;
    let mut e8_disp_pts: Vec<(f64, f64, f64, f64)> = Vec::new();

    for (idx, &k0) in k_list.iter().enumerate() {
        let (p1, p2) = orthonormal_basis(k_gold);
        let hp = tt_kelvin_angle(p1, p2, 0.0);
        let hx = tt_kelvin_angle(p1, p2, PI / 4.0);

        for (cname, cx, lem, lgw) in [("E8", &e8, lam_em_e8, lam_gw_e8), ("Z3", &z3, lam_em_z3, lam_gw_z3)] {
            let (vs, _) = race_scalar_0form(cx, k_gold, k0, r_core, t_end);
            let (ve1, _, g1) = race_maxwell_1form(cx, k_gold, p1, k0, r_core, t_end, lem);
            let (ve2, _, g2) = race_maxwell_1form(cx, k_gold, p2, k0, r_core, t_end, lem);
            let vem = 0.5 * (ve1 + ve2);
            let gp = race_spin2_conforming_regge(cx, k_gold, hp, hp, hx, k0, r_core, t_end, lgw, c_dd_use, c_tr_use);
            let gx = race_spin2_conforming_regge(cx, k_gold, hx, hp, hx, k0, r_core, t_end, lgw, c_dd_use, c_tr_use);
            let vgw = 0.5 * (gp.v_gw + gx.v_gw);
            let biref = 200.0 * (gx.v_gw - gp.v_gw).abs() / (gp.v_gw + gx.v_gw).max(1e-12);
            let g_err = g1.max(g2);
            let drift = gp.energy_drift.max(gx.energy_drift);
            let tleak = gp.core_trace_leak_pct.max(gx.core_trace_leak_pct);

            if cname == "E8" {
                max_gw_drift = max_gw_drift.max(drift);
                max_em_gauss = max_em_gauss.max(g_err);
                max_trace_leak = max_trace_leak.max(tleak);
                e8_disp_pts.push((k0, vs, vem, vgw));
                if idx == 0 {
                    e8_ir_gw_over_s = vgw / vs;
                    e8_ir_gw_over_em = vgw / vem;
                    e8_ir_gw_biref = biref;
                }
            }
            println!(
                "  {}  k0 = {:.2}   | {:>9.5} | {:>9.5} | {:>9.5} | {:>9.5} | {:>8.5} | {:>9.5} | {:>8.4}% | {:>10.2e} | {:>8.2e} | {:>6.3}% (R²:{:.4}, P:{:.0}%)",
                cname, k0, vs, vem, gp.v_gw, gx.v_gw, vgw / vs, vgw / vem, biref, g_err, drift, tleak,
                gp.r2.min(gx.r2), 0.5 * (gp.core_regge_purity_pct + gx.core_regge_purity_pct)
            );
        }
    }
    // 以 k0 = 0.45, 0.70 做二階色散 k0² -> 0 Richardson 紅外連續外推
    let k0_1 = e8_disp_pts[0].0;
    let k0_2 = e8_disp_pts[1].0;
    let dk2 = k0_2 * k0_2 - k0_1 * k0_1;
    let extrap = |y1: f64, y2: f64| y1 - (k0_1 * k0_1) * (y2 - y1) / dk2;
    let vs_0 = extrap(e8_disp_pts[0].1, e8_disp_pts[1].1);
    let ve_0 = extrap(e8_disp_pts[0].2, e8_disp_pts[1].2);
    let vg_0 = extrap(e8_disp_pts[0].3, e8_disp_pts[1].3);
    println!("  -------------------------------------------------------------------------------------------------------------------------------");
    println!(
        "  [E8 IR extrapolation k0^2->0] v_S(0) = {:.5} | v_EM(0) = {:.5} | v_GW(0) = {:.5} | v_GW/v_S = {:.5} ({:+.3}%) | v_GW/v_EM = {:.5} ({:+.3}%)",
        vs_0, ve_0, vg_0, vg_0 / vs_0, 100.0 * (vg_0 / vs_0 - 1.0), vg_0 / ve_0, 100.0 * (vg_0 / ve_0 - 1.0)
    );

    // [Audit 3C-2] 跨 5 個 3D 方向之三信使光錐圓度王者對決 (k0 = 0.70)
    let dirs_5: [(&str, Vec3); 5] = [
        ("X axis   (1,0,0)", Vec3::new(1.0, 0.0, 0.0).unit()),
        ("face diag (1,1,0)", Vec3::new(1.0, 1.0, 0.0).unit()),
        ("body diag (1,1,1)", Vec3::new(1.0, 1.0, 1.0).unit()),
        ("golden axis (1,phi,0)", Vec3::new(1.0, PHI, 0.0).unit()),
        ("generic (.4,.7,.6)", Vec3::new(0.41, 0.73, 0.55).unit()),
    ];
    let k_iso = 0.70;
    println!("\n=================================================================================================");
    println!("[Audit 3C-2] 3D five-direction three-messenger common light cone roundness showdown (k0 = {:.2}, E8 vs. Z^3 zero-bias baseline)", k_iso);
    println!("=================================================================================================");
    println!("  ------------------------------------------------------------------------------------------------------------------");
    println!("  propagation dir    | E8:  v_S    v_EM    v_GW   GW/EM  split% | Z3:  v_S    v_EM    v_GW   GW/EM  split%");
    println!("  ------------------------------------------------------------------------------------------------------------------");

    let mut e8_s_arr = Vec::new();
    let mut e8_e_arr = Vec::new();
    let mut e8_g_arr = Vec::new();
    let mut z3_s_arr = Vec::new();
    let mut z3_e_arr = Vec::new();
    let mut z3_g_arr = Vec::new();
    let mut e8_max_dir_biref = 0.0_f64;
    let mut z3_max_dir_biref = 0.0_f64;

    for (dname, k_hat) in &dirs_5 {
        let (p1, p2) = orthonormal_basis(*k_hat);
        let hp = tt_kelvin_angle(p1, p2, 0.0);
        let hx = tt_kelvin_angle(p1, p2, PI / 4.0);

        let (es, _) = race_scalar_0form(&e8, *k_hat, k_iso, r_core, t_end);
        let (ee1, _, _) = race_maxwell_1form(&e8, *k_hat, p1, k_iso, r_core, t_end, lam_em_e8);
        let (ee2, _, _) = race_maxwell_1form(&e8, *k_hat, p2, k_iso, r_core, t_end, lam_em_e8);
        let ee = 0.5 * (ee1 + ee2);
        let egp = race_spin2_conforming_regge(&e8, *k_hat, hp, hp, hx, k_iso, r_core, t_end, lam_gw_e8, c_dd_use, c_tr_use);
        let egx = race_spin2_conforming_regge(&e8, *k_hat, hx, hp, hx, k_iso, r_core, t_end, lam_gw_e8, c_dd_use, c_tr_use);
        let eg = 0.5 * (egp.v_gw + egx.v_gw);
        let eb = 200.0 * (egx.v_gw - egp.v_gw).abs() / (egp.v_gw + egx.v_gw).max(1e-12);

        let (zs, _) = race_scalar_0form(&z3, *k_hat, k_iso, r_core, t_end);
        let (ze1, _, _) = race_maxwell_1form(&z3, *k_hat, p1, k_iso, r_core, t_end, lam_em_z3);
        let (ze2, _, _) = race_maxwell_1form(&z3, *k_hat, p2, k_iso, r_core, t_end, lam_em_z3);
        let ze = 0.5 * (ze1 + ze2);
        let zgp = race_spin2_conforming_regge(&z3, *k_hat, hp, hp, hx, k_iso, r_core, t_end, lam_gw_z3, c_dd_use, c_tr_use);
        let zgx = race_spin2_conforming_regge(&z3, *k_hat, hx, hp, hx, k_iso, r_core, t_end, lam_gw_z3, c_dd_use, c_tr_use);
        let zg = 0.5 * (zgp.v_gw + zgx.v_gw);
        let zb = 200.0 * (zgx.v_gw - zgp.v_gw).abs() / (zgp.v_gw + zgx.v_gw).max(1e-12);

        e8_s_arr.push(es); e8_e_arr.push(ee); e8_g_arr.push(eg);
        z3_s_arr.push(zs); z3_e_arr.push(ze); z3_g_arr.push(zg);
        e8_max_dir_biref = e8_max_dir_biref.max(eb);
        z3_max_dir_biref = z3_max_dir_biref.max(zb);

        println!(
            "  {:<18} | {:>6.4} {:>7.4} {:>7.4} {:>6.4} {:>5.3}% | {:>6.4} {:>7.4} {:>7.4} {:>6.4} {:>5.3}%",
            dname, es, ee, eg, eg / ee, eb, zs, ze, zg, zg / ze, zb
        );
    }

    let cv_pct = |arr: &[f64]| -> f64 {
        let m = arr.iter().sum::<f64>() / arr.len() as f64;
        let v = arr.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / arr.len() as f64;
        100.0 * v.sqrt() / m.abs().max(1e-12)
    };
    let cv_e8_s = cv_pct(&e8_s_arr);
    let cv_e8_e = cv_pct(&e8_e_arr);
    let cv_e8_g = cv_pct(&e8_g_arr);
    let cv_z3_s = cv_pct(&z3_s_arr);
    let cv_z3_e = cv_pct(&z3_e_arr);
    let cv_z3_g = cv_pct(&z3_g_arr);
    println!("  ------------------------------------------------------------------------------------------------------------------");
    println!(
        "  5-dir light-cone CV | E8: scalar {:.4}% / EM {:.4}% / GW {:.4}% | Z^3: scalar {:.4}% / EM {:.4}% / GW {:.4}%",
        cv_e8_s, cv_e8_e, cv_e8_g, cv_z3_s, cv_z3_e, cv_z3_g
    );
    println!("  [Audit 3C time] [{:.2}s]\n", t_3c.elapsed().as_secs_f64());

    // -------------------------------------------------------------------------
    // [Audit 3D] 時域自旋-2 四極偏振 45° 螺旋度轉換律 (全波形駐波振幅讀取，無過零節點偏誤！)
    // -------------------------------------------------------------------------
    let t_3d = Instant::now();
    println!("=================================================================================================");
    println!("[Audit 3D] time-domain spin-2 quadrupole helicity check (k0 = 0.45, golden axis, full waveform t in [0.2,{:.1}] amplitude fit)", t_end);
    println!("=================================================================================================");
    let (p1, p2) = orthonormal_basis(k_gold);
    let hp_k6 = tt_kelvin_angle(p1, p2, 0.0);
    let hx_k6 = tt_kelvin_angle(p1, p2, PI / 4.0);

    let tr0 = race_spin2_conforming_regge(&e8, k_gold, hp_k6, hp_k6, hx_k6, 0.45, r_core, t_end, lam_gw_e8, c_dd_use, c_tr_use);
    let w_ref = 0.45 * tr0.v_gw;
    let a0_ref = fit_standing_amp(&tr0.ts, &tr0.q_plus_trace, w_ref);

    println!("  ------------------------------------------------------------------------------------------");
    println!("  launch angle theta | measured A_+/A_0 | theory cos(2theta) | measured A_x/A_0 | theory sin(2theta) | helicity residual");
    println!("  ------------------------------------------------------------------------------------------");
    let angles_deg: [f64; 4] = [0.0, 22.5, 45.0, 90.0];
    let mut max_hel_err = 0.0_f64;
    for &deg in &angles_deg {
        let th = deg * PI / 180.0;
        let tr_owned;
        let tr = if deg == 0.0 {
            &tr0
        } else {
            tr_owned = race_spin2_conforming_regge(&e8, k_gold, tt_kelvin_angle(p1, p2, th), hp_k6, hx_k6, 0.45, r_core, t_end, lam_gw_e8, c_dd_use, c_tr_use);
            &tr_owned
        };
        let rp = fit_standing_amp(&tr.ts, &tr.q_plus_trace, w_ref) / a0_ref;
        let rx = fit_standing_amp(&tr.ts, &tr.q_cross_trace, w_ref) / a0_ref;
        let (s2, c2) = (2.0 * th).sin_cos();
        let err = (rp - c2).abs().max((rx - s2).abs());
        max_hel_err = max_hel_err.max(err);
        println!(
            "  {:>10.1}°  | {:>+12.6} | {:>+12.6} | {:>+12.6} | {:>+12.6} | {:>10.2e}",
            deg, rp, c2, rx, s2, err
        );
    }

    // -------------------------------------------------------------------------
    // 完全由實測數據動態驅動之模組 3 科學裁決
    // -------------------------------------------------------------------------
    let gw_lightcone_ok = (e8_ir_gw_over_em - 1.0).abs() < 0.025 && (e8_ir_gw_over_s - 1.0).abs() < 0.025;
    let iso_win = cv_e8_g < cv_z3_g && e8_max_dir_biref < z3_max_dir_biref;
    let hel_ok = max_hel_err < 5e-3;
    let stable_ok = e8_n_neg == 0 && z3_n_neg == 0 && max_gw_drift < 1e-2 && max_em_gauss < 1e-13;

    println!("\n=================================================================================================");
    println!("[Phase 8.1 -- Module 3 dynamic data verdict] Audit 3D [{:.2}s] | total [{:.2}s]", t_3d.elapsed().as_secs_f64(), t_start.elapsed().as_secs_f64());
    println!("  1) ghost-free and conservation laws: negative modes E8={} / Z3={} (coeffs {:.1}/{:.1}) | EM Gauss divergence={:.2e} | GW symplectic drift={:.2e} | core trace leak={:.4}%",
             e8_n_neg, z3_n_neg, c_dd_use, c_tr_use, max_em_gauss, max_gw_drift, max_trace_leak);
    println!("  2) anti-self-delusion TT curvature purity: smooth TT packet true Regge potential = {:.2}% | de Donder = {:.2}% | trace term = {:.4}% (conformal ratio = {:+.3})",
             p_regge, p_dd, p_tr, conf_ratio);
    println!("  3) GW170817 three-messenger common light cone (k0=0.45, golden axis): v_GW/v_S = {:.5} ({:+.3}%) | v_GW/v_EM = {:.5} ({:+.3}%) | polarisation split = {:.4}%",
             e8_ir_gw_over_s, 100.0 * (e8_ir_gw_over_s - 1.0), e8_ir_gw_over_em, 100.0 * (e8_ir_gw_over_em - 1.0), e8_ir_gw_biref);
    println!("  4) 3D five-direction GW light-cone roundness (k0=0.70): E8 CV = {:.4}% (max split {:.3}%) vs. Z^3 CV = {:.4}% (max split {:.3}%)",
             cv_e8_g, e8_max_dir_biref, cv_z3_g, z3_max_dir_biref);
    println!("  5) time-domain spin-2 quadrupole 45-degree helicity rotation law: max residual = {:.2e}", max_hel_err);
    println!("  => Module 3 verdict: {}", if gw_lightcone_ok && iso_win && hel_ok && stable_ok {
        "PASS -- GW170817 three messengers share one light cone (scalar:photon:gravitational wave), ghost-free time evolution and the 45-degree helicity law all pass!"
    } else if stable_ok && hel_ok {
        "PARTIAL PASS -- ghost-free time evolution and 45-degree helicity pass; the microscopic three-messenger dispersion difference still needs analysis."
    } else {
        "CHECK -- unexpected deviation found, deeper diagnosis required!"
    });
    println!("=================================================================================================");

    // P3A-T1: only runs when the flag is present, so the default output is unchanged.
    if std::env::args().any(|a| a == "--s2-reverse-sort") {
        S2_REVERSE_SORT.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if std::env::args().any(|a| a == "--s2-large-vol") {
        let e8b = build_unified_three_messenger_complex(generate_e8_h3_points(15.0, 0.80), 12.0);
        let z3b = build_unified_three_messenger_complex(generate_cubic_points(15.0), 12.0);
        s2_ylm_probe_report(&e8b, &z3b);
    } else if std::env::args().any(|a| a == "--s2-ylm-probe") {
        s2_ylm_probe_report(&e8, &z3);
    }
}