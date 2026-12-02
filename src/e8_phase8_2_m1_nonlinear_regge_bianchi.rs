// =============================================================================
// E8 普朗克晶格湧現宇宙：Phase 8.2 [模組 1] — 古典非線性 Regge 曲率、
//   有限振幅微分同胚、二階 Isaacson 有效能量與強場鬼魂復活臨界振幅 h_crit
// -----------------------------------------------------------------------------
// 全零外部依賴單檔 Rust 引擎（與 Phase 8.1 模組 3 嚴格同源之共形 3D Delaunay 複形）
// 編譯執行：rustc -O e8_phase8_2_m1_nonlinear_regge_bianchi.rs -o e8_phase8_2_m1 && ./e8_phase8_2_m1
//
// 核心防自嗨設計：
//   1. 純內稟 Cayley-Menger Cholesky 四面體求解器：直接由 6 條彎曲邊長精確計算
//      真實體積 V_t、二面角 θ_a 與解析 Schläfli 導數 ∂θ_a/∂l_b；一旦任何四面體
//      出現主子式 <= 0 (體積翻轉) 立即回傳 None，絕不以 max(0) 掩蓋奇異點！
//   2. [Audit 1A] 有限振幅 (ε = 1e-3..0.10) 非線性 Schläfli 恆等式、含 GHY 邊界項
//      之全域 Regge 作用量變分驗證，以及有限振幅非線性微分同胚 (ε = 0.05..0.10)
//      赤字角機器精度歸零檢驗。
//   3. [Audit 1B] 直接由真實有限振幅非線性赤字角萃取二階曲率 G^(2)[h^TT, h^TT]
//      與無量綱 Isaacson 能量密度 E_Isaacson = -2 S_Regge+GHY(h^TT)，零調參對標
//      連續 GR 精確積分 ¼∫(|∇h|² - 2|∇·h|²) d³x，檢驗 A² / k² 標度律與 E8 vs Z^3 圓度。
//   4. [Audit 1C] 彎曲強場 TT 背景切空間完整 Hessian（含背景曲率幾何剛度項
//      +4 Σ (ε_e/l_e) Π_e^T Π_e，經中央有限差分把關 < 1e-8）＋ 廣義協變協調 P1
//      穩定項（鎖死連續 GR 精確係數 (1.0, 1.0) 絕不調參），掃描並二分鎖定 h_crit！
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

const TET_EDGE_PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
const TET_EDGE_OPP: [usize; 6] = [5, 4, 3, 2, 1, 0];

// =============================================================================
// 第 1 節：基礎 3D 向量、對稱 3x3 矩陣與精確 Z[φ] E8 -> H3 / Z^3 點雲生成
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
    #[inline]
    fn to_arr(self) -> [f64; 3] { [self.x, self.y, self.z] }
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

fn sort_points_det(pts: &mut [Vec3]) {
    pts.sort_by(|a, b| {
        a.norm2()
            .partial_cmp(&b.norm2())
            .unwrap()
            .then_with(|| a.x.partial_cmp(&b.x).unwrap())
            .then_with(|| a.y.partial_cmp(&b.y).unwrap())
            .then_with(|| a.z.partial_cmp(&b.z).unwrap())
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
    pts
}

#[inline]
fn dot6(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
}

#[inline]
fn kelvin_to_mat3(k: [f64; 6]) -> [[f64; 3]; 3] {
    [
        [k[0], INV_SQRT2 * k[5], INV_SQRT2 * k[4]],
        [INV_SQRT2 * k[5], k[1], INV_SQRT2 * k[3]],
        [INV_SQRT2 * k[4], INV_SQRT2 * k[3], k[2]],
    ]
}

#[inline]
fn mat3_to_kelvin(m: [[f64; 3]; 3]) -> [f64; 6] {
    [
        m[0][0],
        m[1][1],
        m[2][2],
        SQRT2 * 0.5 * (m[1][2] + m[2][1]),
        SQRT2 * 0.5 * (m[2][0] + m[0][2]),
        SQRT2 * 0.5 * (m[0][1] + m[1][0]),
    ]
}

/// 精確檢查 3x3 對稱矩陣正定性並回傳 (det, inv)
fn inv_spd_3x3(g: [[f64; 3]; 3]) -> Option<(f64, [[f64; 3]; 3])> {
    if g[0][0] <= 1e-14 { return None; }
    let m2 = g[0][0] * g[1][1] - g[0][1] * g[1][0];
    if m2 <= 1e-14 { return None; }
    let c00 = g[1][1] * g[2][2] - g[1][2] * g[2][1];
    let c01 = g[1][2] * g[2][0] - g[1][0] * g[2][2];
    let c02 = g[1][0] * g[2][1] - g[1][1] * g[2][0];
    let det = g[0][0] * c00 + g[0][1] * c01 + g[0][2] * c02;
    if det <= 1e-14 { return None; }
    let inv_det = 1.0 / det;
    let c11 = g[0][0] * g[2][2] - g[0][2] * g[2][0];
    let c12 = g[0][2] * g[1][0] - g[0][0] * g[1][2];
    let c22 = g[0][0] * g[1][1] - g[0][1] * g[1][0];
    let inv = [
        [c00 * inv_det, c01 * inv_det, c02 * inv_det],
        [c01 * inv_det, c11 * inv_det, c12 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ];
    Some((det, inv))
}

fn orthonormal_basis(k_hat: Vec3) -> (Vec3, Vec3) {
    let ref_v = if k_hat.x.abs() < 0.8 { Vec3::new(1.0, 0.0, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
    let p1 = k_hat.cross(ref_v).unit();
    let p2 = k_hat.cross(p1).unit();
    (p1, p2)
}

fn tt_kelvin_angle(p1: Vec3, p2: Vec3, theta: f64) -> [f64; 6] {
    let a = p1.to_arr();
    let b = p2.to_arr();
    let (s2t, c2t) = (2.0 * theta).sin_cos();
    let mut m = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let hp = INV_SQRT2 * (a[i] * a[j] - b[i] * b[j]);
            let hx = INV_SQRT2 * (a[i] * b[j] + b[i] * a[j]);
            m[i][j] = c2t * hp + s2t * hx;
        }
    }
    mat3_to_kelvin(m)
}

// =============================================================================
// 第 2 節：精確 3D 凸多面體裁切與共形拉引四面體化 (Pulling Triangulation)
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
                    if clipped.last().map_or(true, |p| p.sub(va).norm2() > 1e-20) { clipped.push(va); }
                    if da.abs() <= EPS { cap_pts.push(va); }
                }
                if in_a != in_b {
                    let t = da / (da - db);
                    let vh = va.add(vb.sub(va).scale(t));
                    if clipped.last().map_or(true, |p| p.sub(vh).norm2() > 1e-20) { clipped.push(vh); }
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

    fn extract_face_verts(&self) -> Vec<Vec<Vec3>> {
        let mut out = Vec::with_capacity(self.faces.len());
        for f in &self.faces {
            if f.verts.len() >= 3 {
                out.push(f.verts.clone());
            }
        }
        out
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

fn canonical_edge(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

fn canonical_tri(a: usize, b: usize, c: usize) -> [usize; 3] {
    let mut t = [a, b, c];
    t.sort();
    t
}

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

// =============================================================================
// 第 3 節：純內稟非線性四面體幾何求解器 (Cayley-Menger Cholesky + 解析 ∂θ/∂l)
// =============================================================================

fn invert_6x6(mut a: [[f64; 6]; 6]) -> Option<[[f64; 6]; 6]> {
    let mut inv = [[0.0_f64; 6]; 6];
    for i in 0..6 { inv[i][i] = 1.0; }
    for col in 0..6 {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for r in (col + 1)..6 {
            if a[r][col].abs() > max_v { max_v = a[r][col].abs(); piv = r; }
        }
        if max_v <= 1e-14 { return None; }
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
    Some(inv)
}

/// 由純內稟 6 條邊長 l = [l01, l02, l03, l12, l13, l23] 經精確 Cayley-Menger Cholesky
/// 檢查嚴格正體積並重建局域歐氏四面體頂點；一旦任一主子式 <= 0 立即回傳 None！
#[inline]
fn realize_intrinsic_tet(l: [f64; 6]) -> Option<([Vec3; 4], f64)> {
    for &x in &l {
        if !x.is_finite() || x <= 1e-12 { return None; }
    }
    let l0_2 = l[0] * l[0];
    let l1_2 = l[1] * l[1];
    let l2_2 = l[2] * l[2];
    let g00 = l0_2;
    let g11 = l1_2;
    let g22 = l2_2;
    let g01 = 0.5 * (l0_2 + l1_2 - l[3] * l[3]);
    let g02 = 0.5 * (l0_2 + l2_2 - l[4] * l[4]);
    let g12 = 0.5 * (l1_2 + l2_2 - l[5] * l[5]);

    if g00 <= 1e-16 { return None; }
    let r00 = g00.sqrt();
    let r10 = g01 / r00;
    let d1 = g11 - r10 * r10;
    if d1 <= 1e-16 { return None; }
    let r11 = d1.sqrt();
    let r20 = g02 / r00;
    let r21 = (g12 - r20 * r10) / r11;
    let d2 = g22 - r20 * r20 - r21 * r21;
    if d2 <= 1e-16 { return None; }
    let r22 = d2.sqrt();

    let vol = (r00 * r11 * r22) / 6.0;
    let p = [
        Vec3::zero(),
        Vec3::new(r00, 0.0, 0.0),
        Vec3::new(r10, r11, 0.0),
        Vec3::new(r20, r21, r22),
    ];
    Some((p, vol))
}

/// 快速純內稟評估：由 6 條邊長直接求 (vol, theta[6])（用於大規模非線性赤字角掃描）
#[inline]
fn intrinsic_tet_vol_and_angles(l: [f64; 6]) -> Option<(f64, [f64; 6])> {
    let (p, vol) = realize_intrinsic_tet(l)?;
    let mut n_hat = [Vec3::zero(); 4];
    for f in 0..4 {
        let mut o = [0usize; 3];
        let mut idx = 0;
        for v in 0..4 { if v != f { o[idx] = v; idx += 1; } }
        let cr = p[o[1]].sub(p[o[0]]).cross(p[o[2]].sub(p[o[0]]));
        let cn = cr.norm();
        if cn <= 1e-14 { return None; }
        let mut nh = cr.scale(1.0 / cn);
        if nh.dot(p[f].sub(p[o[0]])) > 0.0 { nh = nh.scale(-1.0); }
        n_hat[f] = nh;
    }
    let mut theta = [0.0_f64; 6];
    for a in 0..6 {
        let (f0, f1) = TET_EDGE_PAIRS[TET_EDGE_OPP[a]];
        theta[a] = (-n_hat[f0].dot(n_hat[f1])).clamp(-1.0, 1.0).acos();
    }
    Some((vol, theta))
}

struct IntrinsicTetDerivs {
    vol: f64,
    theta: [f64; 6],
    dtheta_dl: [[f64; 6]; 6],
    schlafli_err: f64,
}

/// 完整純內稟四面體解析導數（適用於任意有限振幅彎曲邊長）
fn intrinsic_tet_full_derivs(l: [f64; 6]) -> Option<IntrinsicTetDerivs> {
    let (p, vol) = realize_intrinsic_tet(l)?;
    let mut n_hat = [Vec3::zero(); 4];
    let mut face_area = [0.0_f64; 4];
    for f in 0..4 {
        let mut o = [0usize; 3];
        let mut idx = 0;
        for v in 0..4 { if v != f { o[idx] = v; idx += 1; } }
        let cr = p[o[1]].sub(p[o[0]]).cross(p[o[2]].sub(p[o[0]]));
        let area = 0.5 * cr.norm();
        if area <= 1e-14 { return None; }
        let mut nh = cr.scale(1.0 / (2.0 * area));
        if nh.dot(p[f].sub(p[o[0]])) > 0.0 { nh = nh.scale(-1.0); }
        n_hat[f] = nh;
        face_area[f] = area;
    }

    let mut theta = [0.0_f64; 6];
    for a in 0..6 {
        let (f0, f1) = TET_EDGE_PAIRS[TET_EDGE_OPP[a]];
        theta[a] = (-n_hat[f0].dot(n_hat[f1])).clamp(-1.0, 1.0).acos();
        if theta[a].sin() <= 1e-12 { return None; }
    }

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
            let mut o = [0usize; 3];
            let mut idx = 0;
            for v in 0..4 { if v != f_id { o[idx] = v; idx += 1; } }
            let (vb, vc) = if o[0] == v_id { (o[1], o[2]) } else if o[1] == v_id { (o[2], o[0]) } else { (o[0], o[1]) };
            let opp_edge = p[vc].sub(p[vb]);
            let cr_orig = p[o[1]].sub(p[o[0]]).cross(p[o[2]].sub(p[o[0]]));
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
    let g6_inv = invert_6x6(g6)?;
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

    Some(IntrinsicTetDerivs { vol, theta, dtheta_dl, schlafli_err })
}

fn compute_flat_bary_grads(p: [Vec3; 4]) -> (f64, [Vec3; 4]) {
    let vol = p[1].sub(p[0]).cross(p[2].sub(p[0])).dot(p[3].sub(p[0])).abs() / 6.0;
    let mut grad_lam = [Vec3::zero(); 4];
    for f in 0..4 {
        let mut o = [0usize; 3];
        let mut idx = 0;
        for v in 0..4 { if v != f { o[idx] = v; idx += 1; } }
        let cr = p[o[1]].sub(p[o[0]]).cross(p[o[2]].sub(p[o[0]]));
        let area = 0.5 * cr.norm();
        let mut nh = cr.scale(1.0 / (2.0 * area));
        if nh.dot(p[f].sub(p[o[0]])) > 0.0 { nh = nh.scale(-1.0); }
        grad_lam[f] = nh.scale(-area / (3.0 * vol));
    }
    (vol, grad_lam)
}

// =============================================================================
// 第 4 節：共形 3D Delaunay 非線性 Regge 複形建構
// =============================================================================

struct ReggeTetTopo {
    verts: [usize; 4],
    v_gw: [usize; 4],
    e_global: [usize; 6],
    vol0: f64,
    centroid: Vec3,
    grad_lam0: [Vec3; 4],
}

struct NonlinearReggeComplex {
    points: Vec<Vec3>,
    tets: Vec<ReggeTetTopo>,
    edges: Vec<(usize, usize)>,
    edge_len0: Vec<f64>,
    edge_dx0: Vec<Vec3>,
    edge_mid0: Vec<Vec3>,
    edge_is_bdry: Vec<bool>,
    edge_theta_ref0: Vec<f64>, // 內邊 = 2π，外邊界邊 = 平直參考總二面角 (GHY 邊界項精確目標！)
    edge_gw_ends: Vec<(usize, usize)>,
    gw_verts: Vec<usize>,
    max_flat_deficit_err: f64,
    max_flat_schlafli_err: f64,
}

fn build_nonlinear_regge_complex(points: Vec<Vec3>, r_int: f64) -> NonlinearReggeComplex {
    let n_pts = points.len();
    let is_int_v: Vec<bool> = points.iter().map(|p| p.norm() <= r_int).collect();
    let int_v: Vec<usize> = (0..n_pts).filter(|&i| is_int_v[i]).collect();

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
                out.push((i, poly.extract_face_verts()));
            }
            out
        }));
    }

    let mut v_merger = VertexMerger::new(1e-8);
    let mut voro_vert_witness: HashMap<usize, usize> = HashMap::new();
    for h in handles {
        for (i, faces) in h.join().unwrap() {
            for fv in faces {
                for p in fv {
                    let vid = v_merger.get_or_insert(p);
                    voro_vert_witness.entry(vid).or_insert(i);
                }
            }
        }
    }
    let points = Arc::try_unwrap(pts_arc).unwrap();

    let grid_h = 1.5_f64;
    let mut pt_grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    for (idx, &p) in points.iter().enumerate() {
        let key = ((p.x / grid_h).floor() as i64, (p.y / grid_h).floor() as i64, (p.z / grid_h).floor() as i64);
        pt_grid.entry(key).or_default().push(idx);
    }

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
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut tet_verts_set: HashSet<usize> = HashSet::new();

    let mut get_edge_id = |u: usize, w: usize| -> usize {
        let key = canonical_edge(u, w);
        if let Some(&id) = edge_to_id.get(&key) {
            id
        } else {
            let id = edges.len();
            edges.push(key);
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

    let mut is_bdry_v: HashSet<usize> = HashSet::new();
    let mut edge_is_bdry = vec![false; edges.len()];
    for (&tri, owners) in &tri_to_tets {
        assert!(owners.len() == 1 || owners.len() == 2, "non-manifold tetrahedron boundary!");
        if owners.len() == 1 {
            for &v in &tri { is_bdry_v.insert(v); }
            edge_is_bdry[edge_to_id[&canonical_edge(tri[0], tri[1])]] = true;
            edge_is_bdry[edge_to_id[&canonical_edge(tri[1], tri[2])]] = true;
            edge_is_bdry[edge_to_id[&canonical_edge(tri[2], tri[0])]] = true;
        }
    }

    let mut gw_verts: Vec<usize> = tet_verts_set.into_iter().filter(|v| !is_bdry_v.contains(v)).collect();
    gw_verts.sort();
    let mut v_to_gw = vec![usize::MAX; n_pts];
    for (ig, &v) in gw_verts.iter().enumerate() { v_to_gw[v] = ig; }

    let mut edge_len0 = Vec::with_capacity(edges.len());
    let mut edge_dx0 = Vec::with_capacity(edges.len());
    let mut edge_mid0 = Vec::with_capacity(edges.len());
    let mut edge_gw_ends = Vec::with_capacity(edges.len());
    for &(u, w) in &edges {
        let d = points[w].sub(points[u]);
        edge_dx0.push(d);
        edge_len0.push(d.norm());
        edge_mid0.push(points[u].add(points[w]).scale(0.5));
        edge_gw_ends.push((v_to_gw[u], v_to_gw[w]));
    }

    let mut tets = Vec::with_capacity(raw_tets.len());
    let mut edge_theta_sum0 = vec![0.0_f64; edges.len()];
    let mut max_flat_schlafli_err = 0.0_f64;

    for (tid, &tv) in raw_tets.iter().enumerate() {
        let eg = tet_e_globals[tid];
        let p4 = [points[tv[0]], points[tv[1]], points[tv[2]], points[tv[3]]];
        let (vol0, grad_lam0) = compute_flat_bary_grads(p4);
        let mut l0 = [0.0_f64; 6];
        for a in 0..6 { l0[a] = edge_len0[eg[a]]; }
        let derivs = intrinsic_tet_full_derivs(l0).expect("a flat Delaunay tetrahedron must not degenerate!");
        max_flat_schlafli_err = max_flat_schlafli_err.max(derivs.schlafli_err);
        for a in 0..6 { edge_theta_sum0[eg[a]] += derivs.theta[a]; }
        let centroid = p4[0].add(p4[1]).add(p4[2]).add(p4[3]).scale(0.25);
        tets.push(ReggeTetTopo {
            verts: tv,
            v_gw: [v_to_gw[tv[0]], v_to_gw[tv[1]], v_to_gw[tv[2]], v_to_gw[tv[3]]],
            e_global: eg,
            vol0,
            centroid,
            grad_lam0,
        });
    }

    let mut edge_theta_ref0 = vec![0.0_f64; edges.len()];
    let mut max_flat_deficit_err = 0.0_f64;
    for eid in 0..edges.len() {
        if edge_is_bdry[eid] {
            edge_theta_ref0[eid] = edge_theta_sum0[eid];
        } else {
            edge_theta_ref0[eid] = 2.0 * PI;
            max_flat_deficit_err = max_flat_deficit_err.max((2.0 * PI - edge_theta_sum0[eid]).abs());
        }
    }

    NonlinearReggeComplex {
        points,
        tets,
        edges,
        edge_len0,
        edge_dx0,
        edge_mid0,
        edge_is_bdry,
        edge_theta_ref0,
        edge_gw_ends,
        gw_verts,
        max_flat_deficit_err,
        max_flat_schlafli_err,
    }
}

// =============================================================================
// 第 5 節：非線性 Regge 作用量評估（含 GHY 邊界項與四面體正體積全程監控）
// =============================================================================

struct NonlinearEval {
    s_regge_ghy: f64,
    deficits: Vec<f64>, // 內邊 = 2π - Σθ；邊界邊 = θ_ref0 - Σθ
    min_vol_ratio: f64,
    max_int_deficit: f64,
}

fn eval_nonlinear_regge(cx: &NonlinearReggeComplex, lengths: &[f64]) -> Option<NonlinearEval> {
    let ne = cx.edges.len();
    let mut theta_sum = vec![0.0_f64; ne];
    let mut min_vol_ratio = f64::INFINITY;

    for t in &cx.tets {
        let mut lt = [0.0_f64; 6];
        for a in 0..6 { lt[a] = lengths[t.e_global[a]]; }
        let (vol, th) = intrinsic_tet_vol_and_angles(lt)?;
        let vr = vol / t.vol0;
        if vr < min_vol_ratio { min_vol_ratio = vr; }
        for a in 0..6 { theta_sum[t.e_global[a]] += th[a]; }
    }

    let mut deficits = vec![0.0_f64; ne];
    let mut s_regge_ghy = 0.0_f64;
    let mut max_int_deficit = 0.0_f64;
    for eid in 0..ne {
        let def = cx.edge_theta_ref0[eid] - theta_sum[eid];
        deficits[eid] = def;
        s_regge_ghy += lengths[eid] * def;
        if !cx.edge_is_bdry[eid] {
            max_int_deficit = max_int_deficit.max(def.abs());
        }
    }

    Some(NonlinearEval { s_regge_ghy, deficits, min_vol_ratio, max_int_deficit })
}

// =============================================================================
// 第 6 節：[Audit 1A] 非線性 Schläfli 恆等式與有限振幅微分同胚不變性
// =============================================================================

struct Audit1ARow {
    eps: f64,
    max_dl_rel_pct: f64,
    max_int_def_curved: f64,
    schlafli_tet_err: f64,
    var_ds_rel_err: f64,
    diffeo_dl_rel_pct: f64,
    diffeo_max_def: f64,
    diffeo_action: f64,
    diffeo_min_vol_ratio: f64,
}

fn run_audit_1a(cx: &NonlinearReggeComplex, r_supp: f64) -> Vec<Audit1ARow> {
    let ne = cx.edges.len();
    let eps_list = [1e-3, 0.01, 0.05, 0.10];

    // 固定單位範數內域測試向量 v（混合光滑場與偽隨機高頻微擾，防止白雜訊放大 f^(5) 與偶然抵銷）
    let mut v_dir = vec![0.0_f64; ne];
    let mut seed: u64 = 0x8201_CAFE_BEEF_9999;
    let mut v_norm2 = 0.0_f64;
    for eid in 0..ne {
        if !cx.edge_is_bdry[eid] {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let p = cx.edge_mid0[eid];
            let r = p.norm();
            if r < r_supp {
                let w = (0.5 * PI * r / r_supp).cos().powi(2);
                let rnd = ((seed >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
                let smooth = 0.6 + 0.5 * (0.7 * p.x).sin() * (0.6 * p.y).cos() + 0.4 * (0.5 * p.z).cos();
                let val = w * (smooth + 0.35 * rnd);
                v_dir[eid] = val;
                v_norm2 += val * val;
            }
        }
    }
    let inv_vn = 1.0 / v_norm2.sqrt().max(1e-30);
    for v in &mut v_dir { *v *= inv_vn; }

    let mut rows = Vec::new();
    for &eps in &eps_list {
        // 1) 非平坦光滑有限振幅邊長形變 (產生真實非零內稟曲率 ε_e != 0)
        let mut l_curv = cx.edge_len0.clone();
        let mut max_dl_rel = 0.0_f64;
        for eid in 0..ne {
            if !cx.edge_is_bdry[eid] {
                let p = cx.edge_mid0[eid];
                let r = p.norm();
                if r < r_supp {
                    let w = (0.5 * PI * r / r_supp).cos().powi(2);
                    let f = w * (0.9 * p.x).sin() * (0.8 * p.y).cos() + 0.5 * w * (0.7 * p.z).cos();
                    let rel = eps * f;
                    l_curv[eid] = cx.edge_len0[eid] * (1.0 + rel);
                    max_dl_rel = max_dl_rel.max(rel.abs());
                }
            }
        }
        let ev_curv = eval_nonlinear_regge(cx, &l_curv).expect("the Audit 1A curvature test must not flip!");

        // 逐四面體驗證有限振幅下的非線性 Schläfli 恆等式 Σ l_a ∂θ_a/∂l_b == 0
        let mut schlafli_tet_err = 0.0_f64;
        for t in &cx.tets {
            let mut lt = [0.0_f64; 6];
            for a in 0..6 { lt[a] = l_curv[t.e_global[a]]; }
            let d = intrinsic_tet_full_derivs(lt).expect("curved tetrahedron derivative failed!");
            schlafli_tet_err = schlafli_tet_err.max(d.schlafli_err);
        }

        // 以 4 階 Richardson 中心差分驗證全域變分 dS_{Regge+GHY}/dλ == Σ_{e∈int} ε_e v_e
        // (單位 L2 範數方向下 h = 3.0e-3 同時將 O(h^4) 截斷與 f64 捨入誤差壓至 ~1e-12)
        let h_fd = 3.0e-3;
        let eval_s_shift = |step: f64| -> f64 {
            let mut l_tmp = l_curv.clone();
            for eid in 0..ne { l_tmp[eid] += step * v_dir[eid]; }
            eval_nonlinear_regge(cx, &l_tmp).unwrap().s_regge_ghy
        };
        let ds_fd = (-eval_s_shift(2.0 * h_fd) + 8.0 * eval_s_shift(h_fd) - 8.0 * eval_s_shift(-h_fd) + eval_s_shift(-2.0 * h_fd))
            / (12.0 * h_fd);
        let mut ds_ana = 0.0_f64;
        for eid in 0..ne {
            if !cx.edge_is_bdry[eid] { ds_ana += ev_curv.deficits[eid] * v_dir[eid]; }
        }
        let var_ds_rel_err = (ds_fd - ds_ana).abs() / ds_ana.abs().max(1e-12);

        // 2) 有限振幅非線性微分同胚 x_i -> x_i + ε ξ(x_i)
        let mut pts_def = cx.points.clone();
        for &orig in &cx.gw_verts {
            let p = cx.points[orig];
            let r = p.norm();
            if r < r_supp {
                let w = (0.5 * PI * r / r_supp).cos().powi(2);
                let xi = Vec3::new(
                    (0.9 * p.y).sin() + 0.4 * (0.8 * p.z).cos(),
                    (0.7 * p.z).cos() - 0.5 * (0.9 * p.x).sin(),
                    (0.8 * p.x + 0.6 * p.y).sin(),
                );
                pts_def[orig] = p.add(xi.scale(eps * w));
            }
        }
        let mut l_diff = vec![0.0_f64; ne];
        let mut diffeo_dl_rel = 0.0_f64;
        for (eid, &(u, w)) in cx.edges.iter().enumerate() {
            let ln = pts_def[w].sub(pts_def[u]).norm();
            l_diff[eid] = ln;
            diffeo_dl_rel = diffeo_dl_rel.max((ln - cx.edge_len0[eid]).abs() / cx.edge_len0[eid]);
        }
        let ev_diff = eval_nonlinear_regge(cx, &l_diff).expect("a finite-amplitude diffeomorphism must not flip!");

        rows.push(Audit1ARow {
            eps,
            max_dl_rel_pct: 100.0 * max_dl_rel,
            max_int_def_curved: ev_curv.max_int_deficit,
            schlafli_tet_err,
            var_ds_rel_err,
            diffeo_dl_rel_pct: 100.0 * diffeo_dl_rel,
            diffeo_max_def: ev_diff.max_int_deficit,
            diffeo_action: ev_diff.s_regge_ghy.abs(),
            diffeo_min_vol_ratio: ev_diff.min_vol_ratio,
        });
    }
    rows
}

// =============================================================================
// 第 7 節：[Audit 1B] 二階愛因斯坦張量 G^(2)[h^TT, h^TT] 與 Isaacson 有效能量
// =============================================================================

/// 光滑緊支集 TT 重力波場 h_ij(x) = A * w(r) * cos(k·x) * e_ij，其中 w(r) = cos^3(π r / (2 R_win))
/// 採用 C^2 緩降 cos^3 窗：值、一階、二階導數在 r = R_win 連續歸零，且大幅降低包絡梯度 k_win！
#[inline]
fn eval_windowed_tt_and_grad(
    p: Vec3,
    k_hat: Vec3,
    k0: f64,
    r_win: f64,
    pol_m: &[[f64; 3]; 3],
    amp: f64,
) -> (f64, Vec3) {
    let r = p.norm();
    if r >= r_win {
        return (0.0, Vec3::zero());
    }
    let u = 0.5 * PI * r / r_win;
    let (su, cu) = u.sin_cos();
    let w = cu.powi(3);
    let dw_dr = -3.0 * cu.powi(2) * su * (0.5 * PI / r_win);
    let grad_w = if r > 1e-12 { p.scale(dw_dr / r) } else { Vec3::zero() };

    let phase = k0 * p.dot(k_hat);
    let (sp, cp) = phase.sin_cos();
    let f = amp * w * cp;
    let grad_f = grad_w.scale(amp * cp).add(k_hat.scale(-amp * w * k0 * sp));
    let _ = pol_m;
    (f, grad_f)
}

/// 由光滑有限振幅 TT 波包計算每條邊的精確非線性測地線長（2 點高斯積分沿邊長）
fn build_curved_tt_edge_lengths(
    cx: &NonlinearReggeComplex,
    k_hat: Vec3,
    k0: f64,
    r_win: f64,
    pol_k6: [f64; 6],
    amp: f64,
) -> Option<Vec<f64>> {
    let pol_m = kelvin_to_mat3(pol_k6);
    let g_pts = [0.5 - 0.5 / 3.0_f64.sqrt(), 0.5 + 0.5 / 3.0_f64.sqrt()];
    let mut lengths = Vec::with_capacity(cx.edges.len());
    for (eid, &(u, _w)) in cx.edges.iter().enumerate() {
        let pu = cx.points[u];
        let dx = cx.edge_dx0[eid];
        let d_arr = dx.to_arr();
        // 預先算 Δx^T e_pol Δx
        let mut q_pol = 0.0;
        for i in 0..3 {
            for j in 0..3 { q_pol += d_arr[i] * pol_m[i][j] * d_arr[j]; }
        }
        let l0_2 = dx.norm2();
        let mut l_tot = 0.0;
        for &gp in &g_pts {
            let pos = pu.add(dx.scale(gp));
            let (f, _) = eval_windowed_tt_and_grad(pos, k_hat, k0, r_win, &pol_m, amp);
            let ds2 = l0_2 + f * q_pol;
            if ds2 <= 1e-14 { return None; }
            l_tot += 0.5 * ds2.sqrt();
        }
        lengths.push(l_tot);
    }
    Some(lengths)
}

/// 連續廣義相對論精確值：E_GR = ¼ ∫ (|∇h_ij|² - 2 |∇·h|²) d³x 與真實有效波數 k_eff = √(∫|∇f|² / ∫f²)
fn compute_exact_gr_isaacson_energy(
    cx: &NonlinearReggeComplex,
    k_hat: Vec3,
    k0: f64,
    r_win: f64,
    pol_k6: [f64; 6],
    amp: f64,
) -> (f64, f64) {
    let pol_m = kelvin_to_mat3(pol_k6);
    // 3D 四面體 2 階精確 4 點對稱高斯求積重心座標
    let alpha = (5.0 + 3.0 * SQRT5) / 20.0;
    let beta = (5.0 - SQRT5) / 20.0;
    let bary = [
        [alpha, beta, beta, beta],
        [beta, alpha, beta, beta],
        [beta, beta, alpha, beta],
        [beta, beta, beta, alpha],
    ];

    let mut e_gr = 0.0_f64;
    let mut int_f2 = 0.0_f64;
    let mut int_gf2 = 0.0_f64;
    for t in &cx.tets {
        if t.centroid.norm() > r_win + 1.8 { continue; }
        let p = [
            cx.points[t.verts[0]],
            cx.points[t.verts[1]],
            cx.points[t.verts[2]],
            cx.points[t.verts[3]],
        ];
        let mut tet_val = 0.0;
        let mut tet_f2 = 0.0;
        let mut tet_gf2 = 0.0;
        for b in &bary {
            let q = p[0].scale(b[0]).add(p[1].scale(b[1])).add(p[2].scale(b[2])).add(p[3].scale(b[3]));
            let (f, gf) = eval_windowed_tt_and_grad(q, k_hat, k0, r_win, &pol_m, amp);
            let g_arr = gf.to_arr();
            // 因 ||pol_m||_F = 1，|∇h_ij|² = |∇f|²
            let grad_h2 = gf.norm2();
            tet_f2 += f * f;
            tet_gf2 += grad_h2;
            // (∇·h)_i = pol_m[i][j] * ∂_j f
            let mut div_h2 = 0.0;
            for i in 0..3 {
                let mut di = 0.0;
                for j in 0..3 { di += pol_m[i][j] * g_arr[j]; }
                div_h2 += di * di;
            }
            tet_val += 0.25 * (grad_h2 - 2.0 * div_h2);
        }
        e_gr += (0.25 * t.vol0) * tet_val;
        int_f2 += (0.25 * t.vol0) * tet_f2;
        int_gf2 += (0.25 * t.vol0) * tet_gf2;
    }
    let k_eff = (int_gf2 / int_f2.max(1e-30)).sqrt();
    (e_gr, k_eff)
}

struct IsaacsonSample {
    e_regge: f64,       // -2 S_Regge+GHY^even(A) = -(S(+A) + S(-A))
    e_g2_proj: f64,     // Σ l_0 * G^(2)[h, h] * A^2 (純二階赤字角投影，由 Schläfli 應等於 E_Isaacson!)
    e_gr_exact: f64,
    k_eff: f64,         // 真實物理有效波數 √(∫|∇f|² / ∫f²)（含緊支集包絡梯度）
    ratio_regge_gr: f64,
    max_g1: f64,
    max_g2: f64,
    min_vol_ratio: f64,
}

fn measure_isaacson_energy(
    cx: &NonlinearReggeComplex,
    k_hat: Vec3,
    k0: f64,
    r_win: f64,
    pol_k6: [f64; 6],
    amp: f64,
) -> IsaacsonSample {
    let lp = build_curved_tt_edge_lengths(cx, k_hat, k0, r_win, pol_k6, amp).unwrap();
    let lm = build_curved_tt_edge_lengths(cx, k_hat, k0, r_win, pol_k6, -amp).unwrap();
    let evp = eval_nonlinear_regge(cx, &lp).unwrap();
    let evm = eval_nonlinear_regge(cx, &lm).unwrap();

    // E_Isaacson^Regge = -2 * 0.5 * (S(+A) + S(-A)) = -(S(+A) + S(-A))
    let e_regge = -(evp.s_regge_ghy + evm.s_regge_ghy);

    // 同步由純二階赤字角 G^(2)_e = (ε(+A) + ε(-A)) / A^2 計算正定投影 Σ l_0 * (A^2 G^(2)_e)
    let mut e_g2_proj = 0.0_f64;
    let mut max_g1 = 0.0_f64;
    let mut max_g2 = 0.0_f64;
    for eid in 0..cx.edges.len() {
        let g1 = (evp.deficits[eid] - evm.deficits[eid]) / (2.0 * amp);
        let g2 = (evp.deficits[eid] + evm.deficits[eid]) / (amp * amp);
        e_g2_proj += cx.edge_len0[eid] * (amp * amp * g2);
        if !cx.edge_is_bdry[eid] {
            max_g1 = max_g1.max(g1.abs());
            max_g2 = max_g2.max(g2.abs());
        }
    }
    let (e_gr_exact, k_eff) = compute_exact_gr_isaacson_energy(cx, k_hat, k0, r_win, pol_k6, amp);

    IsaacsonSample {
        e_regge,
        e_g2_proj,
        e_gr_exact,
        k_eff,
        ratio_regge_gr: e_regge / e_gr_exact.max(1e-30),
        max_g1,
        max_g2,
        min_vol_ratio: evp.min_vol_ratio.min(evm.min_vol_ratio),
    }
}

// =============================================================================
// 第 8 節：[Audit 1C] 強場彎曲背景切空間 Hessian、共形鬼魂復活與臨界振幅 h_crit
// =============================================================================

fn symmetric_eigen_values(a_in: &[f64], n: usize) -> Vec<f64> {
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

/// 強場彎曲背景狀態：由頂點張量場 h_bg (6D Kelvin) 生成非線性邊長 l_e = √(Δx^T (I + h_mid) Δx)
struct CurvedBgState {
    lengths: Vec<f64>,
    deficits: Vec<f64>,
    edge_b_curved: Vec<[f64; 6]>, // 彎曲切空間嵌入向量 ∂l_e / ∂h_mid = (1/(2 l_e)) (dx², dy², dz², ...)
    tet_derivs: Vec<IntrinsicTetDerivs>,
    tet_g: Vec<[[f64; 3]; 3]>,
    tet_ginv: Vec<[[f64; 3]; 3]>,
    gw_v_vol: Vec<f64>,
    min_vol_ratio: f64,
    max_int_deficit: f64,
    max_schlafli_err: f64,
    s_regge_ghy: f64,
}

fn build_curved_bg_from_vertex_h(cx: &NonlinearReggeComplex, h_bg: &[[f64; 6]]) -> Option<CurvedBgState> {
    let ne = cx.edges.len();
    let nv = cx.gw_verts.len();
    let mut lengths = Vec::with_capacity(ne);
    let mut edge_b_curved = Vec::with_capacity(ne);

    for eid in 0..ne {
        let (gu, gw) = cx.edge_gw_ends[eid];
        let mut h_mid = [0.0_f64; 6];
        if gu != usize::MAX { for k in 0..6 { h_mid[k] += 0.5 * h_bg[gu][k]; } }
        if gw != usize::MAX { for k in 0..6 { h_mid[k] += 0.5 * h_bg[gw][k]; } }
        let d = cx.edge_dx0[eid];
        let b_raw = [
            d.x * d.x,
            d.y * d.y,
            d.z * d.z,
            SQRT2 * d.y * d.z,
            SQRT2 * d.z * d.x,
            SQRT2 * d.x * d.y,
        ];
        let q = d.norm2() + dot6(&b_raw, &h_mid);
        if q <= 1e-14 { return None; }
        let l = q.sqrt();
        lengths.push(l);
        let inv_2l = 0.5 / l;
        edge_b_curved.push([
            b_raw[0] * inv_2l, b_raw[1] * inv_2l, b_raw[2] * inv_2l,
            b_raw[3] * inv_2l, b_raw[4] * inv_2l, b_raw[5] * inv_2l,
        ]);
    }

    let mut tet_derivs = Vec::with_capacity(cx.tets.len());
    let mut tet_g = Vec::with_capacity(cx.tets.len());
    let mut tet_ginv = Vec::with_capacity(cx.tets.len());
    let mut theta_sum = vec![0.0_f64; ne];
    let mut gw_v_vol = vec![0.0_f64; nv];
    let mut min_vol_ratio = f64::INFINITY;
    let mut max_schlafli_err = 0.0_f64;

    for t in &cx.tets {
        let mut lt = [0.0_f64; 6];
        for a in 0..6 { lt[a] = lengths[t.e_global[a]]; }
        let td = intrinsic_tet_full_derivs(lt)?;
        let vr = td.vol / t.vol0;
        if vr < min_vol_ratio { min_vol_ratio = vr; }
        max_schlafli_err = max_schlafli_err.max(td.schlafli_err);
        for a in 0..6 { theta_sum[t.e_global[a]] += td.theta[a]; }
        for &vg in &t.v_gw {
            if vg != usize::MAX { gw_v_vol[vg] += 0.25 * td.vol; }
        }

        // 四面體平均彎曲度規 g_t = I + ¼ Σ h_v，並嚴格檢查正定性
        let mut h_avg = [0.0_f64; 6];
        for &vg in &t.v_gw {
            if vg != usize::MAX { for k in 0..6 { h_avg[k] += 0.25 * h_bg[vg][k]; } }
        }
        let hm = kelvin_to_mat3(h_avg);
        let gt = [
            [1.0 + hm[0][0], hm[0][1], hm[0][2]],
            [hm[1][0], 1.0 + hm[1][1], hm[1][2]],
            [hm[2][0], hm[2][1], 1.0 + hm[2][2]],
        ];
        let (_, ginv) = inv_spd_3x3(gt)?;

        tet_derivs.push(td);
        tet_g.push(gt);
        tet_ginv.push(ginv);
    }

    let mut deficits = vec![0.0_f64; ne];
    let mut s_regge_ghy = 0.0_f64;
    let mut max_int_deficit = 0.0_f64;
    for eid in 0..ne {
        let def = cx.edge_theta_ref0[eid] - theta_sum[eid];
        deficits[eid] = def;
        s_regge_ghy += lengths[eid] * def;
        if !cx.edge_is_bdry[eid] {
            max_int_deficit = max_int_deficit.max(def.abs());
        }
    }

    Some(CurvedBgState {
        lengths,
        deficits,
        edge_b_curved,
        tet_derivs,
        tet_g,
        tet_ginv,
        gw_v_vol,
        min_vol_ratio,
        max_int_deficit,
        max_schlafli_err,
        s_regge_ghy,
    })
}

/// 作用完整彎曲背景切空間 Hessian：
///   H_curved(bg) = -4 ∂²S_{Regge+GHY}/∂h²  +  2 c_dd K_dD^(cov)  +  0.5 c_tr L_tr^(cov)
///                = Π^T K_inc(bg) Π  +  4 Σ_e (ε_e / l_e) Π_e^T Π_e  +  廣義協變 P1 穩定項
fn apply_curved_tangent_hessian(
    cx: &NonlinearReggeComplex,
    bg: &CurvedBgState,
    dh: &[[f64; 6]],
    out: &mut [[f64; 6]],
    c_dd: f64,
    c_tr: f64,
    dl_buf: &mut [f64],
    f_edge_buf: &mut [f64],
) {
    for v in out.iter_mut() { *v = [0.0; 6]; }
    let ne = cx.edges.len();

    // 1) 正向切空間邊長變分 δl = Π(bg) δh
    for eid in 0..ne {
        let (gu, gw) = cx.edge_gw_ends[eid];
        if gu == usize::MAX && gw == usize::MAX {
            dl_buf[eid] = 0.0;
            continue;
        }
        let b = &bg.edge_b_curved[eid];
        let mut s = 0.0;
        if gu != usize::MAX { s += 0.5 * dot6(b, &dh[gu]); }
        if gw != usize::MAX { s += 0.5 * dot6(b, &dh[gw]); }
        dl_buf[eid] = s;
    }

    // 2) 真實彎曲背景 Schläfli Hessian (4 Σ_t ∂θ/∂l) ＋ 背景曲率幾何剛度項 (+4 (ε_e / l_e) δl_e)
    for eid in 0..ne {
        f_edge_buf[eid] = 4.0 * (bg.deficits[eid] / bg.lengths[eid]) * dl_buf[eid];
    }
    for (tid, t) in cx.tets.iter().enumerate() {
        let mut dl_t = [0.0_f64; 6];
        let mut any = false;
        for a in 0..6 {
            let v = dl_buf[t.e_global[a]];
            dl_t[a] = v;
            if v != 0.0 { any = true; }
        }
        if !any { continue; }
        let dth = &bg.tet_derivs[tid].dtheta_dl;
        for a in 0..6 {
            let mut s = 0.0;
            for b in 0..6 { s += 4.0 * dth[a][b] * dl_t[b]; }
            f_edge_buf[t.e_global[a]] += s;
        }
    }

    // 3) 伴隨拉回至頂點 out += Π(bg)^T f
    for eid in 0..ne {
        let f = f_edge_buf[eid];
        if f == 0.0 { continue; }
        let (gu, gw) = cx.edge_gw_ends[eid];
        let b = &bg.edge_b_curved[eid];
        let hf = 0.5 * f;
        if gu != usize::MAX { for k in 0..6 { out[gu][k] += hf * b[k]; } }
        if gw != usize::MAX { for k in 0..6 { out[gw][k] += hf * b[k]; } }
    }

    // 4) 廣義協變協調 P1 de Donder 與跡梯度穩定項 (A = 0 時精確還原 Phase 8.1 模組 3)
    if c_dd > 0.0 || c_tr > 0.0 {
        for (tid, t) in cx.tets.iter().enumerate() {
            let mut any_v = false;
            for &vg in &t.v_gw { if vg != usize::MAX { any_v = true; break; } }
            if !any_v { continue; }

            let gt = &bg.tet_g[tid];
            let ginv = &bg.tet_ginv[tid];
            let vol_t = bg.tet_derivs[tid].vol;
            let ginv_k = mat3_to_kelvin(*ginv);

            let mut div_hbar = [0.0_f64; 3]; // D_i = g^{ab} ∂_a δh̄_{bi}
            let mut grad_tr = [0.0_f64; 3];  // G_a = ∂_a (g^{ij} δh_{ij})

            for a in 0..4 {
                let vg = t.v_gw[a];
                if vg == usize::MAX { continue; }
                let ga = t.grad_lam0[a].to_arr();
                let tr_g = dot6(&ginv_k, &dh[vg]);
                if c_tr > 0.0 {
                    for p in 0..3 { grad_tr[p] += tr_g * ga[p]; }
                }
                if c_dd > 0.0 {
                    let dm = kelvin_to_mat3(dh[vg]);
                    // 對每個頂點算 g^{ab} ∂_a λ_v
                    let mut ga_up = [0.0_f64; 3];
                    for b in 0..3 {
                        for p in 0..3 { ga_up[b] += ginv[b][p] * ga[p]; }
                    }
                    for i in 0..3 {
                        for b in 0..3 {
                            let hbar_bi = dm[b][i] - 0.5 * gt[b][i] * tr_g;
                            div_hbar[i] += hbar_bi * ga_up[b];
                        }
                    }
                }
            }

            if c_dd > 0.0 {
                // w^i = 2 c_dd V_t g^{ij} D_j
                let mut w_up = [0.0_f64; 3];
                for i in 0..3 {
                    let mut s = 0.0;
                    for j in 0..3 { s += ginv[i][j] * div_hbar[j]; }
                    w_up[i] = 2.0 * c_dd * vol_t * s;
                }
                for a in 0..4 {
                    let vg = t.v_gw[a];
                    if vg == usize::MAX { continue; }
                    let ga = t.grad_lam0[a].to_arr();
                    let mut ga_up = [0.0_f64; 3];
                    for b in 0..3 {
                        for p in 0..3 { ga_up[b] += ginv[b][p] * ga[p]; }
                    }
                    // δE = Σ w^i ga_up^b (δh_{bi} - 0.5 g_{bi} g^{pq} δh_{pq})
                    let mut s_mat = [[0.0_f64; 3]; 3];
                    let mut wg_dot = 0.0;
                    for b in 0..3 {
                        for i in 0..3 {
                            s_mat[b][i] = 0.5 * (w_up[i] * ga_up[b] + w_up[b] * ga_up[i]);
                            wg_dot += gt[b][i] * w_up[i] * ga_up[b];
                        }
                    }
                    let sk = mat3_to_kelvin(s_mat);
                    for k in 0..6 {
                        out[vg][k] += sk[k] - 0.5 * wg_dot * ginv_k[k];
                    }
                }
            }

            if c_tr > 0.0 {
                // u^a = 0.5 c_tr V_t g^{ab} G_b
                let mut u_up = [0.0_f64; 3];
                for p in 0..3 {
                    let mut s = 0.0;
                    for q in 0..3 { s += ginv[p][q] * grad_tr[q]; }
                    u_up[p] = 0.5 * c_tr * vol_t * s;
                }
                for a in 0..4 {
                    let vg = t.v_gw[a];
                    if vg == usize::MAX { continue; }
                    let ga = t.grad_lam0[a].to_arr();
                    let u_dot_g = u_up[0] * ga[0] + u_up[1] * ga[1] + u_up[2] * ga[2];
                    for k in 0..6 { out[vg][k] += u_dot_g * ginv_k[k]; }
                }
            }
        }
    }
}

/// 獨立中央有限差分把關：驗證彎曲背景 (A = 0.10) 下完整切空間 Hessian -4 ∂²S/∂h² 精確無誤！
fn verify_curved_tangent_hessian_fd(
    cx: &NonlinearReggeComplex,
    h_bg: &[[f64; 6]],
) -> f64 {
    let nv = cx.gw_verts.len();
    let bg = build_curved_bg_from_vertex_h(cx, h_bg).expect("the FD curved-background test failed!");
    let mut dh = vec![[0.0_f64; 6]; nv];
    let mut seed: u64 = 0xDEAD_BEEF_8201_1234;
    let mut dh_norm2 = 0.0_f64;
    for iv in 0..nv {
        for k in 0..6 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let val = ((seed >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
            dh[iv][k] = val;
            dh_norm2 += val * val;
        }
    }
    let inv_dhn = 1.0 / dh_norm2.sqrt().max(1e-30);
    for iv in 0..nv {
        for k in 0..6 { dh[iv][k] *= inv_dhn; }
    }
    let mut out = vec![[0.0_f64; 6]; nv];
    let mut dl_buf = vec![0.0_f64; cx.edges.len()];
    let mut f_buf = vec![0.0_f64; cx.edges.len()];
    apply_curved_tangent_hessian(cx, &bg, &dh, &mut out, 0.0, 0.0, &mut dl_buf, &mut f_buf);
    let mut q_ana = 0.0_f64;
    for iv in 0..nv { q_ana += dot6(&dh[iv], &out[iv]); }

    // 4 階中心二階差分（單位範數方向下步長 eps = 2.0e-3 兼顧 O(eps^4) 與低捨入）
    let eps = 2.0e-3;
    let eval_s = |step: f64| -> f64 {
        let mut h_tmp = h_bg.to_vec();
        for iv in 0..nv { for k in 0..6 { h_tmp[iv][k] += step * dh[iv][k]; } }
        build_curved_bg_from_vertex_h(cx, &h_tmp).unwrap().s_regge_ghy
    };
    let s0 = bg.s_regge_ghy;
    let d2s_fd = (-eval_s(2.0 * eps) + 16.0 * eval_s(eps) - 30.0 * s0 + 16.0 * eval_s(-eps) - eval_s(-2.0 * eps))
        / (12.0 * eps * eps);
    let q_fd = -4.0 * d2s_fd;
    (q_fd - q_ana).abs() / q_ana.abs().max(1e-12)
}

struct StrongFieldSpectrum {
    valid_geom: bool,
    min_vol_ratio: f64,
    max_int_deficit: f64,
    max_schlafli_err: f64,
    n_neg_raw: usize,
    n_neg_stab: usize,
    lam_min_stab: f64,
    lam_max_stab: f64,
    sym_err: f64,
}

fn build_strong_field_bg_h(
    cx: &NonlinearReggeComplex,
    k_hat: Vec3,
    k0: f64,
    r_bg: f64,
    pol_k6: [f64; 6],
    amp: f64,
) -> Vec<[f64; 6]> {
    let nv = cx.gw_verts.len();
    let mut h_bg = vec![[0.0_f64; 6]; nv];
    for (iv, &orig) in cx.gw_verts.iter().enumerate() {
        let p = cx.points[orig];
        let r = p.norm();
        if r < r_bg {
            let w = (0.5 * PI * r / r_bg).cos().powi(2);
            let f = amp * w * (k0 * p.dot(k_hat)).cos();
            for k in 0..6 { h_bg[iv][k] = f * pol_k6[k]; }
        }
    }
    h_bg
}

fn audit_strong_field_at_amp(
    cx: &NonlinearReggeComplex,
    k_hat: Vec3,
    k0: f64,
    r_bg: f64,
    pol_k6: [f64; 6],
    amp: f64,
    eval_raw: bool,
) -> StrongFieldSpectrum {
    let h_bg = build_strong_field_bg_h(cx, k_hat, k0, r_bg, pol_k6, amp);
    let bg = match build_curved_bg_from_vertex_h(cx, &h_bg) {
        Some(b) => b,
        None => {
            return StrongFieldSpectrum {
                valid_geom: false,
                min_vol_ratio: 0.0,
                max_int_deficit: f64::INFINITY,
                max_schlafli_err: f64::INFINITY,
                n_neg_raw: usize::MAX,
                n_neg_stab: usize::MAX,
                lam_min_stab: f64::NEG_INFINITY,
                lam_max_stab: f64::INFINITY,
                sym_err: 0.0,
            };
        }
    };

    let nv = cx.gw_verts.len();
    let dim = 6 * nv;
    let eval_spec = |c_dd: f64, c_tr: f64| -> (usize, f64, f64, f64) {
        let mut k_dense = vec![0.0_f64; dim * dim];
        let mut x = vec![[0.0_f64; 6]; nv];
        let mut y = vec![[0.0_f64; 6]; nv];
        let mut dl_buf = vec![0.0_f64; cx.edges.len()];
        let mut f_buf = vec![0.0_f64; cx.edges.len()];

        for col in 0..dim {
            let iv = col / 6;
            let ic = col % 6;
            x[iv][ic] = 1.0;
            apply_curved_tangent_hessian(cx, &bg, &x, &mut y, c_dd, c_tr, &mut dl_buf, &mut f_buf);
            for rv in 0..nv {
                for rc in 0..6 {
                    k_dense[(rv * 6 + rc) * dim + col] = y[rv][rc];
                }
            }
            x[iv][ic] = 0.0;
        }

        let mut inv_sqrt_v = vec![0.0_f64; dim];
        for iv in 0..nv {
            let ivs = 1.0 / bg.gw_v_vol[iv].sqrt();
            for k in 0..6 { inv_sqrt_v[iv * 6 + k] = ivs; }
        }
        let mut sym_err = 0.0_f64;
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
        let evals = symmetric_eigen_values(&k_dense, dim);
        let n_neg = evals.iter().filter(|&&v| v < -1e-9).count();
        (n_neg, evals[0], evals[dim - 1], sym_err)
    };

    let n_neg_raw = if eval_raw { eval_spec(0.0, 0.0).0 } else { 0 };
    let (n_neg_stab, lam_min, lam_max, sym_err) = eval_spec(1.0, 1.0);

    StrongFieldSpectrum {
        valid_geom: true,
        min_vol_ratio: bg.min_vol_ratio,
        max_int_deficit: bg.max_int_deficit,
        max_schlafli_err: bg.max_schlafli_err,
        n_neg_raw,
        n_neg_stab,
        lam_min_stab: lam_min,
        lam_max_stab: lam_max,
        sym_err,
    }
}

/// 二分法精確鎖定強場安全域上界 h_crit (第一個出現鬼魂 λ_min < 0 或四面體體積翻轉之振幅)
fn bisect_h_crit(
    cx: &NonlinearReggeComplex,
    k_hat: Vec3,
    k0: f64,
    r_bg: f64,
    pol_k6: [f64; 6],
) -> (f64, &'static str) {
    let mut lo = 0.0_f64;
    let mut hi = 0.05_f64;
    let mut reason: &'static str = "unknown";
    while hi <= 2.0 {
        let sp = audit_strong_field_at_amp(cx, k_hat, k0, r_bg, pol_k6, hi, false);
        if !sp.valid_geom {
            reason = "tetrahedron flip / singular metric";
            break;
        }
        if sp.n_neg_stab > 0 {
            reason = "conformal / strong-field ghost revival";
            break;
        }
        lo = hi;
        hi += 0.05;
    }
    for _ in 0..14 {
        let mid = 0.5 * (lo + hi);
        let sp = audit_strong_field_at_amp(cx, k_hat, k0, r_bg, pol_k6, mid, false);
        if !sp.valid_geom {
            hi = mid;
            reason = "tetrahedron flip / singular metric";
        } else if sp.n_neg_stab > 0 {
            hi = mid;
            reason = "conformal / strong-field ghost revival";
        } else {
            lo = mid;
        }
    }
    (0.5 * (lo + hi), reason)
}

// =============================================================================
// 第 9 節：主控流程與完全動態數據驅動裁決
// =============================================================================

fn cv_pct(arr: &[f64]) -> f64 {
    let m = arr.iter().sum::<f64>() / arr.len() as f64;
    let v = arr.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / arr.len() as f64;
    100.0 * v.sqrt() / m.abs().max(1e-12)
}

fn main() {
    let t_start = Instant::now();
    println!("=================================================================================================");
    println!("  E8 Planck lattice emergent universe: Phase 8.2 [Module 1] -- classical nonlinear Regge curvature, diffeomorphism and strong-field criticality audit");
    println!("  architecture: purely intrinsic Cayley-Menger Cholesky tetrahedron solver + conforming P1->Regge tangent-space Hessian");
    println!("=================================================================================================\n");

    // -------------------------------------------------------------------------
    // [Audit 1A] 有限振幅非線性 Schläfli 恆等式與微分同胚不變性 (R_cav = 3.20)
    // -------------------------------------------------------------------------
    let t_1a = Instant::now();
    println!("=================================================================================================");
    println!("[Audit 1A] finite-amplitude nonlinear Schlaefli identity, GHY variation self-check and nonlinear diffeomorphism invariance (R_cav = 3.20)");
    println!("=================================================================================================");

    let e8_cav = build_nonlinear_regge_complex(generate_e8_h3_points(6.2, 0.80), 3.20);
    let z3_cav = build_nonlinear_regge_complex(generate_cubic_points(6.2), 3.20);
    for (name, cx) in [("E8 cavity", &e8_cav), ("Z3 cavity", &z3_cav)] {
        println!(
            "  [{}] Tets={:>4} | Edges={:>4} | V_gw={:>3} (6V={:>3}) | flat deficit={:.1e} | flat Schlaefli={:.1e}",
            name, cx.tets.len(), cx.edges.len(), cx.gw_verts.len(), 6 * cx.gw_verts.len(),
            cx.max_flat_deficit_err, cx.max_flat_schlafli_err
        );
        assert!(cx.max_flat_deficit_err < 1e-12 && cx.max_flat_schlafli_err < 1e-12);
    }

    let r_supp_cav = 2.65;
    let rows_e8 = run_audit_1a(&e8_cav, r_supp_cav);
    let rows_z3 = run_audit_1a(&z3_cav, r_supp_cav);

    println!("\n  -----------------------------------------------------------------------------------------------------------------");
    println!("  lattice / amplitude e | curved max|dl/l| | curved max|e_e| | nonlinear Schlaefli | global dS variation err | diffeo |dl/l| | diffeo max|e| | volume ratio Vmin");
    println!("  -----------------------------------------------------------------------------------------------------------------");
    let mut max_schlafli_1a = 0.0_f64;
    let mut max_var_err_1a = 0.0_f64;
    let mut max_diffeo_def_1a = 0.0_f64;
    let mut max_diffeo_act_1a = 0.0_f64;
    for (re, rz) in rows_e8.iter().zip(rows_z3.iter()) {
        max_schlafli_1a = max_schlafli_1a.max(re.schlafli_tet_err).max(rz.schlafli_tet_err);
        max_var_err_1a = max_var_err_1a.max(re.var_ds_rel_err).max(rz.var_ds_rel_err);
        max_diffeo_def_1a = max_diffeo_def_1a.max(re.diffeo_max_def).max(rz.diffeo_max_def);
        max_diffeo_act_1a = max_diffeo_act_1a.max(re.diffeo_action).max(rz.diffeo_action);
        println!(
            "  E8 ε={:<6.3} | {:>11.2}% | {:>12.5} | {:>14.2e} | {:>12.2e} | {:>13.2}% | {:>14.2e} | {:>9.4}",
            re.eps, re.max_dl_rel_pct, re.max_int_def_curved, re.schlafli_tet_err,
            re.var_ds_rel_err, re.diffeo_dl_rel_pct, re.diffeo_max_def, re.diffeo_min_vol_ratio
        );
        println!(
            "  Z3 ε={:<6.3} | {:>11.2}% | {:>12.5} | {:>14.2e} | {:>12.2e} | {:>13.2}% | {:>14.2e} | {:>9.4}",
            rz.eps, rz.max_dl_rel_pct, rz.max_int_def_curved, rz.schlafli_tet_err,
            rz.var_ds_rel_err, rz.diffeo_dl_rel_pct, rz.diffeo_max_def, rz.diffeo_min_vol_ratio
        );
    }
    assert!(max_schlafli_1a < 1e-12, "the finite-amplitude nonlinear Schlaefli identity must reach machine precision!");
    assert!(max_var_err_1a < 1e-7, "the global variation dS/dlambda including the GHY boundary term must equal sum e_e v_e exactly!");
    assert!(max_diffeo_def_1a < 1e-11 && max_diffeo_act_1a < 1e-11, "finite-amplitude nonlinear diffeomorphism deficit and action must vanish exactly!");
    println!(
        "  [Audit 1A time] {:.2} s | finite amplitude up to e=0.10 (~10% edge deformation): nonlinear Schlaefli <= {:.2e}, variation err <= {:.2e}, diffeo |e| <= {:.2e} (|S| <= {:.2e})!\n",
        t_1a.elapsed().as_secs_f64(), max_schlafli_1a, max_var_err_1a, max_diffeo_def_1a, max_diffeo_act_1a
    );

    // -------------------------------------------------------------------------
    // [Audit 1B] 大網格二階愛因斯坦張量 G^(2)[h^TT, h^TT] 與 Isaacson 有效能量
    // -------------------------------------------------------------------------
    let t_1b = Instant::now();
    println!("=================================================================================================");
    println!("[Audit 1B] second-order nonlinear curvature G^(2)[h^TT, h^TT] and the Isaacson effective energy (R_box=9.8, R_int=7.4, R_win=6.2)");
    println!("=================================================================================================");

    let e8_big = build_nonlinear_regge_complex(generate_e8_h3_points(9.8, 0.80), 7.4);
    let z3_big = build_nonlinear_regge_complex(generate_cubic_points(9.8), 7.4);
    println!(
        "  [large complex ready] E8: Tets={:>5}, Edges={:>5}, V_gw={:>4} (deficit {:.1e}) | Z3: Tets={:>5}, Edges={:>5}, V_gw={:>4} (deficit {:.1e})",
        e8_big.tets.len(), e8_big.edges.len(), e8_big.gw_verts.len(), e8_big.max_flat_deficit_err,
        z3_big.tets.len(), z3_big.edges.len(), z3_big.gw_verts.len(), z3_big.max_flat_deficit_err
    );
    assert!(e8_big.max_flat_deficit_err < 1e-11 && z3_big.max_flat_deficit_err < 1e-11);

    let r_win = 6.2;
    let k_gold = Vec3::new(1.0, PHI, 0.0).unit();
    let (p1_g, p2_g) = orthonormal_basis(k_gold);
    let hp_g = tt_kelvin_angle(p1_g, p2_g, 0.0);

    // 1B-1：振幅標度律 A² 與四點引力子頂點 O(A⁴) 偏差掃描 (k0 = 0.70)
    let amps = [0.005, 0.01, 0.02, 0.04, 0.08];
    println!("\n  [1B-1] E8 amplitude scaling test (k0 = 0.70, golden axis h_+) -- zero-parameter calibration against the exact continuum GR integral:");
    println!("  ------------------------------------------------------------------------------------------------------------------");
    println!("  amplitude A | E_Regge(A) | E_GR(A) | E_Regge/A^2 | Regge/GR | G^(2) proj/Regge | max|G^(1)| | max|G^(2)| | min volume ratio");
    println!("  ------------------------------------------------------------------------------------------------------------------");
    let mut e_over_a2_list = Vec::new();
    let mut e8_amp_ratio_ir = 1.0_f64;
    for (idx, &a) in amps.iter().enumerate() {
        let s = measure_isaacson_energy(&e8_big, k_gold, 0.70, r_win, hp_g, a);
        let ea2 = s.e_regge / (a * a);
        e_over_a2_list.push(ea2);
        if idx == 0 { e8_amp_ratio_ir = s.ratio_regge_gr; }
        println!(
            "  {:>6.3} | {:>10.5} | {:>10.5} | {:>10.4} | {:>8.5} | {:>15.5} | {:>10.4} | {:>10.4} | {:>10.4}",
            a, s.e_regge, s.e_gr_exact, ea2, s.ratio_regge_gr, s.e_g2_proj / s.e_regge.max(1e-30),
            s.max_g1, s.max_g2, s.min_vol_ratio
        );
        assert!(s.e_regge > 0.0, "the Isaacson effective GW energy density must be strictly positive!");
    }
    // 計算實測振幅冪次 α (ln E vs ln A) 與四點頂點相對修正 (A=0.08 vs A=0.005)
    let alpha_amp = (e_over_a2_list[2] * 0.02_f64.powi(2)).ln() - (e_over_a2_list[0] * 0.005_f64.powi(2)).ln();
    let alpha_amp = alpha_amp / (0.02_f64 / 0.005).ln();
    let o_a4_shift_pct = 100.0 * (e_over_a2_list[4] - e_over_a2_list[0]) / e_over_a2_list[0];
    println!(
        "  [1B-1 diagnostic] weak-field scaling exponent E ~ A^{:.5} (theory 2.00000) | strong-field A=0.08 four-point vertex O(A^4) correction = {:+.3}%",
        alpha_amp, o_a4_shift_pct
    );

    // 1B-2：波數標度律與真實有效波數 k_eff² -> 0 Richardson 紅外外推 (A = 0.01)
    let k_scan = [0.25, 0.45, 0.65, 0.85, 1.05];
    println!("\n  [1B-2] E8 wavenumber scaling test (A = 0.01, golden axis h_+, with the true effective wavenumber k_eff reported alongside):");
    println!("  ------------------------------------------------------------------------------------------");
    println!("  wavenumber k0 | true k_eff | E_Regge / A^2 | E_GR / A^2 | Regge / GR | G^(2) proj/Regge | dispersion deviation %");
    println!("  ------------------------------------------------------------------------------------------");
    let mut k_ratios = Vec::new();
    for &k0 in &k_scan {
        let s = measure_isaacson_energy(&e8_big, k_gold, k0, r_win, hp_g, 0.01);
        k_ratios.push((s.k_eff, s.ratio_regge_gr));
        println!(
            "  {:>7.2} | {:>10.4} | {:>12.4} | {:>12.4} | {:>10.5} | {:>15.5} | {:>+8.3}%",
            k0, s.k_eff, s.e_regge / 1e-4, s.e_gr_exact / 1e-4, s.ratio_regge_gr,
            s.e_g2_proj / s.e_regge.max(1e-30), 100.0 * (s.ratio_regge_gr - 1.0)
        );
    }
    let dk2 = k_ratios[1].0.powi(2) - k_ratios[0].0.powi(2);
    let ratio_k0_extrap = k_ratios[0].1 - k_ratios[0].0.powi(2) * (k_ratios[1].1 - k_ratios[0].1) / dk2;
    println!("  [1B-2 infrared extrapolation k_eff^2 -> 0] E_Isaacson^Regge / E_Isaacson^GR (0) = {:.5} ({:+.3}%)",
             ratio_k0_extrap, 100.0 * (ratio_k0_extrap - 1.0));

    // 1B-3：跨 5 個 3D 方向與 h_+ / h_× 偏振之非線性 Isaacson 能量圓度對決 (E8 vs. Z^3, k0 = 0.75, A = 0.02)
    let dirs_5: [(&str, Vec3); 5] = [
        ("X axis   (1,0,0)", Vec3::new(1.0, 0.0, 0.0).unit()),
        ("face diag (1,1,0)", Vec3::new(1.0, 1.0, 0.0).unit()),
        ("body diag (1,1,1)", Vec3::new(1.0, 1.0, 1.0).unit()),
        ("golden axis (1,phi,0)", Vec3::new(1.0, PHI, 0.0).unit()),
        ("generic (.4,.7,.6)", Vec3::new(0.41, 0.73, 0.55).unit()),
    ];
    let k_iso = 0.75;
    let a_iso = 0.02;
    println!("\n  [1B-3] five-direction isotropy showdown of the nonlinear Isaacson energy for h_+ / h_x (k0 = {:.2}, A = {:.2}):", k_iso, a_iso);
    println!("  ------------------------------------------------------------------------------------------------------------------");
    println!("  propagation dir    | E8:  E_+/GR   E_x/GR   mean/GR  pol split% | Z3:  E_+/GR   E_x/GR   mean/GR  pol split%");
    println!("  ------------------------------------------------------------------------------------------------------------------");

    let mut e8_dir_r = Vec::new();
    let mut z3_dir_r = Vec::new();
    let mut e8_max_pol_split = 0.0_f64;
    let mut z3_max_pol_split = 0.0_f64;
    for (dname, kh) in &dirs_5 {
        let (p1, p2) = orthonormal_basis(*kh);
        let hp = tt_kelvin_angle(p1, p2, 0.0);
        let hx = tt_kelvin_angle(p1, p2, PI / 4.0);

        let ep = measure_isaacson_energy(&e8_big, *kh, k_iso, r_win, hp, a_iso);
        let ex = measure_isaacson_energy(&e8_big, *kh, k_iso, r_win, hx, a_iso);
        let em = 0.5 * (ep.ratio_regge_gr + ex.ratio_regge_gr);
        let esplit = 200.0 * (ex.ratio_regge_gr - ep.ratio_regge_gr).abs() / (ep.ratio_regge_gr + ex.ratio_regge_gr);
        e8_dir_r.push(em);
        e8_max_pol_split = e8_max_pol_split.max(esplit);

        let zp = measure_isaacson_energy(&z3_big, *kh, k_iso, r_win, hp, a_iso);
        let zx = measure_isaacson_energy(&z3_big, *kh, k_iso, r_win, hx, a_iso);
        let zm = 0.5 * (zp.ratio_regge_gr + zx.ratio_regge_gr);
        let zsplit = 200.0 * (zx.ratio_regge_gr - zp.ratio_regge_gr).abs() / (zp.ratio_regge_gr + zx.ratio_regge_gr);
        z3_dir_r.push(zm);
        z3_max_pol_split = z3_max_pol_split.max(zsplit);

        println!(
            "  {:<18} | {:>8.5} {:>8.5} {:>8.5} {:>9.4}% | {:>8.5} {:>8.5} {:>8.5} {:>9.4}%",
            dname, ep.ratio_regge_gr, ex.ratio_regge_gr, em, esplit,
            zp.ratio_regge_gr, zx.ratio_regge_gr, zm, zsplit
        );
    }
    let cv_e8_isaacson = cv_pct(&e8_dir_r);
    let cv_z3_isaacson = cv_pct(&z3_dir_r);
    println!("  ------------------------------------------------------------------------------------------------------------------");
    println!(
        "  [Audit 1B time] {:.2} s | five-direction Isaacson energy roundness CV: E8 = {:.4}% (max pol split {:.4}%) vs Z3 = {:.4}% (max pol split {:.4}%)!\n",
        t_1b.elapsed().as_secs_f64(), cv_e8_isaacson, e8_max_pol_split, cv_z3_isaacson, z3_max_pol_split
    );

    // -------------------------------------------------------------------------
    // [Audit 1C] 強場彎曲背景切空間 Hessian、共形鬼魂復活與臨界振幅 h_crit
    // -------------------------------------------------------------------------
    let t_1c = Instant::now();
    println!("=================================================================================================");
    println!("[Audit 1C] strong-field TT-background tangent-space Hessian (continuum-exact coefficients 1.0/1.0, zero parameters) and the critical amplitude h_crit");
    println!("=================================================================================================");

    let r_bg_cav = 2.65;
    let k0_bg = 0.65;
    // 先在真實彎曲強場 (A = 0.10) 下以中央有限差分把關完整彎曲 Hessian (含幾何剛度項)!
    let h_fd_test = build_strong_field_bg_h(&e8_cav, k_gold, k0_bg, r_bg_cav, hp_g, 0.10);
    let hess_fd_err = verify_curved_tangent_hessian_fd(&e8_cav, &h_fd_test);
    println!("  [curved tangent-space Hessian gate (A=0.10)] analytic -4 d2S/dh2 (including the curvature stiffness term) vs. central finite difference err = {:.2e} (PASS)", hess_fd_err);
    assert!(hess_fd_err < 1e-7, "the curved-background tangent-space Hessian must agree exactly with the finite difference!");

    let amp_scan = [0.00, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50];
    println!("\n  ------------------------------------------------------------------------------------------------------------------");
    println!("  strong amplitude A | E8: geom  Vmin/V0  max|e|  raw neg  stable neg  l_min(1,1) | Z3: geom  Vmin/V0  max|e|  raw neg  stable neg  l_min(1,1)");
    println!("  ------------------------------------------------------------------------------------------------------------------");

    let mut e8_neg0 = 999usize;
    let mut z3_neg0 = 999usize;
    let mut e8_raw_neg0 = 0usize;
    let mut z3_raw_neg0 = 0usize;
    let mut max_curved_schlafli_1c = 0.0_f64;
    let mut max_curved_sym_1c = 0.0_f64;
    let mut max_curved_lam_max_1c = 0.0_f64;
    for (idx, &a) in amp_scan.iter().enumerate() {
        let eval_raw = a <= 0.20;
        let se = audit_strong_field_at_amp(&e8_cav, k_gold, k0_bg, r_bg_cav, hp_g, a, eval_raw);
        let sz = audit_strong_field_at_amp(&z3_cav, k_gold, k0_bg, r_bg_cav, hp_g, a, eval_raw);
        if se.valid_geom {
            max_curved_schlafli_1c = max_curved_schlafli_1c.max(se.max_schlafli_err);
            max_curved_sym_1c = max_curved_sym_1c.max(se.sym_err);
            max_curved_lam_max_1c = max_curved_lam_max_1c.max(se.lam_max_stab);
        }
        if sz.valid_geom {
            max_curved_schlafli_1c = max_curved_schlafli_1c.max(sz.max_schlafli_err);
            max_curved_sym_1c = max_curved_sym_1c.max(sz.sym_err);
        }
        if idx == 0 {
            e8_neg0 = se.n_neg_stab;
            z3_neg0 = sz.n_neg_stab;
            e8_raw_neg0 = se.n_neg_raw;
            z3_raw_neg0 = sz.n_neg_raw;
        }
        let fmt_sp = |s: &StrongFieldSpectrum, show_raw: bool| -> String {
            if !s.valid_geom {
                "FLIP!   0.0000    INF      -      -         -   ".to_string()
            } else {
                let raw_s = if show_raw { format!("{:>6}", s.n_neg_raw) } else { "     -".to_string() };
                format!(
                    "OK    {:>6.4} {:>7.4} {} {:>6} {:>+11.4}",
                    s.min_vol_ratio, s.max_int_deficit, raw_s, s.n_neg_stab, s.lam_min_stab
                )
            }
        };
        println!(
            "  A = {:>5.2}  | {} | {}",
            a, fmt_sp(&se, eval_raw), fmt_sp(&sz, eval_raw)
        );
    }
    assert!(e8_raw_neg0 > 0 && z3_raw_neg0 > 0, "at A=0 the un-ghost-removed pure Regge action must honestly expose the Gibbons-Hawking conformal ghost!");
    assert_eq!(e8_neg0, 0, "at A=0 the E8 (1.0, 1.0) operator must be strictly ghost-free!");
    assert_eq!(z3_neg0, 0, "at A=0 the Z3 (1.0, 1.0) operator must be strictly ghost-free!");
    assert!(max_curved_schlafli_1c < 1e-11 && max_curved_sym_1c < 1e-11, "strong-field curved-background Schlaefli and Hessian symmetry must reach machine precision!");

    let (h_crit_e8, reason_e8) = bisect_h_crit(&e8_cav, k_gold, k0_bg, r_bg_cav, hp_g);
    let (h_crit_z3, reason_z3) = bisect_h_crit(&z3_cav, k_gold, k0_bg, r_bg_cav, hp_g);
    println!("  ------------------------------------------------------------------------------------------------------------------");
    println!(
        "  [strong-field critical line, bisection] E8: h_crit = {:.4} ({}) | Z^3: h_crit = {:.4} ({}) | strong Schlaefli={:.1e}, symmetry={:.1e}, l_max={:.1} | time {:.2} s",
        h_crit_e8, reason_e8, h_crit_z3, reason_z3, max_curved_schlafli_1c, max_curved_sym_1c, max_curved_lam_max_1c, t_1c.elapsed().as_secs_f64()
    );

    // -------------------------------------------------------------------------
    // 完全動態數據驅動裁決
    // -------------------------------------------------------------------------
    let a1_ok = max_schlafli_1a < 1e-12 && max_var_err_1a < 1e-7 && max_diffeo_def_1a < 1e-11;
    let a2_ok = (alpha_amp - 2.0).abs() < 0.02
        && (ratio_k0_extrap - 1.0).abs() < 0.03
        && cv_e8_isaacson < cv_z3_isaacson
        && e8_max_pol_split < z3_max_pol_split;
    let a3_ok = hess_fd_err < 1e-7 && e8_neg0 == 0 && z3_neg0 == 0 && h_crit_e8 > 0.15;

    println!("\n=================================================================================================");
    println!("[Phase 8.2 -- Module 1 dynamic data verdict] total time {:.2} s", t_start.elapsed().as_secs_f64());
    println!("  1) [Audit 1A] finite-amplitude nonlinear invariants (e<=0.10): Schlaefli <= {:.2e} | GHY variation err <= {:.2e} | nonlinear diffeo deficit <= {:.2e}",
             max_schlafli_1a, max_var_err_1a, max_diffeo_def_1a);
    println!("  2) [Audit 1B] Isaacson effective energy: E ~ A^{:.5} | k0=0.70 weak-field Regge/GR = {:.5} (k_eff^2->0 extrapolation {:.5}) | A=0.08 four-point term = {:+.3}%",
             alpha_amp, e8_amp_ratio_ir, ratio_k0_extrap, o_a4_shift_pct);
    println!("                five-direction isotropy roundness: E8 CV = {:.4}% (max pol split {:.4}%) vs Z3 CV = {:.4}% (max pol split {:.4}%)",
             cv_e8_isaacson, e8_max_pol_split, cv_z3_isaacson, z3_max_pol_split);
    println!("  3) [Audit 1C] strong-field tangent-space Hessian (FD err {:.2e}): A=0 negative modes E8={}/Z3={} (pure Regge {}/{}) | safety ceiling h_crit: E8={:.4} ({}) vs Z3={:.4} ({})",
             hess_fd_err, e8_neg0, z3_neg0, e8_raw_neg0, z3_raw_neg0, h_crit_e8, reason_e8, h_crit_z3, reason_z3);
    println!("  => Module 1 verdict: {}", if a1_ok && a2_ok && a3_ok {
        "PASS -- nonlinear Schlaefli, finite-amplitude diffeomorphism, second-order Isaacson energy (E8 roundness beats Z3 outright) and the strong-field ghost-free safety domain all pass!"
    } else if a1_ok && a3_ok {
        "PARTIAL PASS -- nonlinear identities and the strong-field safety domain pass; the Audit 1B numerical deviation still needs review."
    } else {
        "CHECK -- unexpected deviation found, deeper diagnosis required!"
    });
    println!("=================================================================================================");
}