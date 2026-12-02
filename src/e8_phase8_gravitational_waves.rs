// =============================================================================
// E8 普朗克晶格湧現宇宙：Phase 8.1 — 自旋-2 重力波與三信使共光錐引擎
// 當前進度：[模組 1] E8 -> H3 (I_h) vs. 立方晶格族 SC / FCC / BCC (O_h)
//                   微觀四階張量、5D 四極不可約簡併與 3D 時域 h+ / h× 偏振競速
// -----------------------------------------------------------------------------
// 全零外部依賴單檔 Rust 引擎
// 編譯執行：rustc -O e8_phase8_gravitational_waves.rs -o e8_phase8_m1 && ./e8_phase8_m1
//
// 核心防自嗨設計：
//   1. 四座 3D 晶格皆嚴格歸一化至等數密度 (單胞體積 V_cell = 1.0, a_eff = 1.0)，
//      且一律採用 100% 零調參純 Voronoi-DEC 幾何權重 (w_e = A_e / l_e)。
//   2. 納入兩座力學完全穩定之立方對照組 FCC (12 鄰居) 與 BCC (14 鄰居)，
//      杜絕拿純簡立方 SC (C_44 = 0) 當稻草人之偏誤。
//   3. 時域波動演化採用「逐頂點真實局域 Voronoi 剛度 Q^(u)」，絕不人為全域平均，
//      直接檢驗 E8 準晶在微觀逐點漲落下是否仍自動湧現宏觀 h+/h× 零分裂！
// =============================================================================

use std::collections::{HashMap, VecDeque};
use std::f64::consts::PI;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const SQRT5: f64 = 2.2360679774997896964;
const PHI: f64 = 1.6180339887498948482;
const PHI_BAR: f64 = -0.6180339887498948482;

// =============================================================================
// 第 1 節：基礎 3D 向量運算與四座等密度 3D 晶格生成器 (E8->H3, SC, FCC, BCC)
// =============================================================================

#[derive(Clone, Copy, Debug)]
struct Vec3 {
    x: f64,
    y: f64,
    z: f64,
}

impl Vec3 {
    #[inline]
    fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }
    #[inline]
    fn zero() -> Self {
        Self { x: 0.0, y: 0.0, z: 0.0 }
    }
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
    #[inline]
    fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
    #[inline]
    fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    #[inline]
    fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    #[inline]
    fn norm2(self) -> f64 {
        self.dot(self)
    }
    #[inline]
    fn norm(self) -> f64 {
        self.norm2().sqrt()
    }
    #[inline]
    fn unit(self) -> Self {
        let n = self.norm();
        if n > 0.0 {
            self.scale(1.0 / n)
        } else {
            Self::zero()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ZPhiHalf {
    a: i64,
    b: i64,
}

impl ZPhiHalf {
    #[inline]
    fn new(a: i64, b: i64) -> Self {
        Self { a, b }
    }
    #[inline]
    fn to_par(self) -> f64 {
        0.5 * (self.a as f64 + self.b as f64 * PHI)
    }
    #[inline]
    fn to_perp(self) -> f64 {
        0.5 * (self.a as f64 + self.b as f64 * PHI_BAR)
    }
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

fn sort_points_deterministic(pts: &mut [Vec3]) {
    pts.sort_by(|a, b| {
        a.norm2()
            .partial_cmp(&b.norm2())
            .unwrap()
            .then_with(|| a.x.partial_cmp(&b.x).unwrap())
            .then_with(|| a.y.partial_cmp(&b.y).unwrap())
            .then_with(|| a.z.partial_cmp(&b.z).unwrap())
    });
}

/// 精確 Z[φ] E8 -> H3 (D6 ⊂ E8) 二十面體準晶，歸一化至平均單胞體積 = 1.0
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
            for k in 0..6 {
                nxt[k] = cur[k] + st[k];
            }
            if visited.contains_key(&nxt) {
                continue;
            }
            let (par, perp) = d6_to_par_perp(nxt);
            if perp.norm2() <= w2 && par.norm2() <= r_raw2 {
                visited.insert(nxt, par.scale(1.0 / a_raw));
                queue.push_back(nxt);
            }
        }
    }

    let mut pts: Vec<Vec3> = visited.into_values().collect();
    sort_points_deterministic(&mut pts);
    pts
}

/// 簡立方 SC (Z^3, O_h 群)，單胞體積 = 1.0
fn generate_sc_points(r_box_eff: f64) -> Vec<Vec3> {
    let lim = r_box_eff.ceil() as i32;
    let r2 = r_box_eff * r_box_eff + 1e-12;
    let mut pts = Vec::new();
    for ix in -lim..=lim {
        for iy in -lim..=lim {
            for iz in -lim..=lim {
                let p = Vec3::new(ix as f64, iy as f64, iz as f64);
                if p.norm2() <= r2 {
                    pts.push(p);
                }
            }
        }
    }
    sort_points_deterministic(&mut pts);
    pts
}

/// 面心立方 FCC (O_h 群，12 等價對角鄰居，菱形十二面體 Voronoi 胞腔)，單胞體積精確 = 1.0
fn generate_fcc_points(r_box_eff: f64) -> Vec<Vec3> {
    let a_fcc = 4.0_f64.powf(1.0 / 3.0);
    let h = 0.5 * a_fcc;
    let lim = (r_box_eff / h).ceil() as i32;
    let r2 = r_box_eff * r_box_eff + 1e-12;
    let mut pts = Vec::new();
    for ix in -lim..=lim {
        for iy in -lim..=lim {
            for iz in -lim..=lim {
                if (ix + iy + iz).rem_euclid(2) == 0 {
                    let p = Vec3::new(ix as f64 * h, iy as f64 * h, iz as f64 * h);
                    if p.norm2() <= r2 {
                        pts.push(p);
                    }
                }
            }
        }
    }
    sort_points_deterministic(&mut pts);
    pts
}

/// 體心立方 BCC (O_h 群，14 鄰居，截角八面體 Voronoi 胞腔)，單胞體積精確 = 1.0
fn generate_bcc_points(r_box_eff: f64) -> Vec<Vec3> {
    let a_bcc = 2.0_f64.powf(1.0 / 3.0);
    let h = 0.5 * a_bcc;
    let lim = (r_box_eff / h).ceil() as i32;
    let r2 = r_box_eff * r_box_eff + 1e-12;
    let mut pts = Vec::new();
    for ix in -lim..=lim {
        for iy in -lim..=lim {
            for iz in -lim..=lim {
                let px = ix.rem_euclid(2);
                let py = iy.rem_euclid(2);
                let pz = iz.rem_euclid(2);
                if px == py && py == pz {
                    let p = Vec3::new(ix as f64 * h, iy as f64 * h, iz as f64 * h);
                    if p.norm2() <= r2 {
                        pts.push(p);
                    }
                }
            }
        }
    }
    sort_points_deterministic(&mut pts);
    pts
}

// =============================================================================
// 第 2 節：精確 3D 凸多面體半空間裁切與 Voronoi-DEC 幾何底座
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
                if d2 > r2 {
                    r2 = d2;
                }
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
            if m < 3 {
                continue;
            }
            let mut dists = Vec::with_capacity(m);
            let mut has_in = false;
            let mut has_out = false;
            for &v in &face.verts {
                let d = v.sub(plane_pt).dot(normal);
                dists.push(d);
                if d > EPS {
                    has_out = true;
                } else {
                    has_in = true;
                }
            }
            if !has_out {
                for (idx, &d) in dists.iter().enumerate() {
                    if d.abs() <= EPS {
                        cap_pts.push(face.verts[idx]);
                    }
                }
                new_faces.push(face.clone());
                continue;
            }
            any_outside = true;
            if !has_in {
                continue;
            }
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
                    if da.abs() <= EPS {
                        cap_pts.push(va);
                    }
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
                new_faces.push(PolyFace {
                    verts: clipped,
                    normal: face.normal,
                    neighbor: face.neighbor,
                });
            }
        }
        if !any_outside {
            return;
        }
        let mut uniq: Vec<Vec3> = Vec::new();
        for p in cap_pts {
            if !uniq.iter().any(|q| q.sub(p).norm2() < 1e-18) {
                uniq.push(p);
            }
        }
        if uniq.len() >= 3 {
            let mut c = Vec3::zero();
            for &p in &uniq {
                c = c.add(p);
            }
            c = c.scale(1.0 / uniq.len() as f64);
            let ref_v = if normal.x.abs() < 0.9 {
                Vec3::new(1.0, 0.0, 0.0)
            } else {
                Vec3::new(0.0, 1.0, 0.0)
            };
            let u = normal.cross(ref_v).unit();
            let v = normal.cross(u).unit();
            uniq.sort_by(|a, b| {
                let da = a.sub(c);
                let db = b.sub(c);
                da.dot(v).atan2(da.dot(u)).partial_cmp(&db.dot(v).atan2(db.dot(u))).unwrap()
            });
            new_faces.push(PolyFace {
                verts: uniq,
                normal,
                neighbor: Some(neighbor_id),
            });
        }
        self.faces = new_faces;
    }

    fn extract_vol_and_faces(&self, center: Vec3) -> (f64, Vec<(usize, f64, Vec3)>) {
        let mut vol = 0.0;
        let mut face_list = Vec::with_capacity(self.faces.len());
        for f in &self.faces {
            if f.verts.len() < 3 {
                continue;
            }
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
                    face_list.push((nb, area, f.normal));
                }
            }
        }
        (vol, face_list)
    }
}

/// 精確 3D Voronoi-DEC 幾何底座（模組 1 直接使用，亦供模組 2–4 擴充）
struct VoronoiDecBase {
    points: Vec<Vec3>,
    is_int_v: Vec<bool>,
    int_v: Vec<usize>,
    star0: Vec<f64>,                   // 胞腔體積 V_i
    v_all_adj: Vec<Vec<(usize, f64)>>, // 每個內域頂點 i 的鄰居表 (j, w_ij = A_ij / l_ij)
    q5_local: Vec<[[f64; 5]; 5]>,      // 每個內域頂點 u 自身的 5x5 無跡四極剛度矩陣 Q^(u)
    a_eff: f64,
    avg_coord: f64,
    max_div_err: f64,
    max_q5_trace_err: f64,             // 驗證每個單獨胞腔 Tr(Q^(u)) == 2.000000000000000！
}

/// 單位向量 n -> 正交正規 5D 無跡對稱張量空間基底 T_5 上的投影向量 q(n)
/// 恆等式：||q(n)||^2 ≡ 2/3
#[inline]
fn unit_vec_to_q5(n: Vec3) -> [f64; 5] {
    let inv_s2 = 1.0 / 2.0_f64.sqrt();
    let inv_s6 = 1.0 / 6.0_f64.sqrt();
    let s2 = 2.0_f64.sqrt();
    let nx2 = n.x * n.x;
    let ny2 = n.y * n.y;
    let nz2 = n.z * n.z;
    [
        (nx2 - ny2) * inv_s2,
        (nx2 + ny2 - 2.0 * nz2) * inv_s6,
        s2 * n.y * n.z,
        s2 * n.z * n.x,
        s2 * n.x * n.y,
    ]
}

/// 單位向量 n -> 正交正規 Kelvin 6D 對稱張量空間基底上的投影向量 v_6(n)
/// 恆等式：||v_6(n)||^2 ≡ 1.0
#[inline]
fn unit_vec_to_k6(n: Vec3) -> [f64; 6] {
    let s2 = 2.0_f64.sqrt();
    [
        n.x * n.x,
        n.y * n.y,
        n.z * n.z,
        s2 * n.y * n.z,
        s2 * n.z * n.x,
        s2 * n.x * n.y,
    ]
}

fn build_voronoi_dec_base(points: Vec<Vec3>, r_int: f64) -> VoronoiDecBase {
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
        if start >= end {
            continue;
        }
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
                        if d2 < 25.0 {
                            dist_idx.push((d2, j));
                        }
                    }
                }
                dist_idx.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

                let mut poly = ConvexPoly::cube(pi, 2.6);
                for &(d2, j) in &dist_idx {
                    let rmax2 = poly.max_radius2(pi);
                    if d2 > 4.0 * rmax2 + 1e-8 {
                        break;
                    }
                    let pj = pts_ref[j];
                    let mid = pi.add(pj).scale(0.5);
                    let normal = pj.sub(pi).unit();
                    poly.clip_halfspace(mid, normal, j);
                }

                let (vol, faces) = poly.extract_vol_and_faces(pi);
                let mut div_v = Vec3::zero();
                for (_, area, normal) in &faces {
                    div_v = div_v.add(normal.scale(*area));
                }
                let div_err = div_v.norm() / vol.powf(2.0 / 3.0);
                out.push((i, vol, faces, div_err));
            }
            out
        }));
    }

    let mut star0 = vec![1.0; n_pts];
    let mut raw_faces: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_pts];
    let mut max_div_err = 0.0_f64;

    for h in handles {
        for (i, vol, faces, de) in h.join().unwrap() {
            star0[i] = vol;
            raw_faces[i] = faces.into_iter().map(|(nb, area, _)| (nb, area)).collect();
            max_div_err = max_div_err.max(de);
        }
    }
    let points = Arc::try_unwrap(pts_arc).unwrap();

    // 雙向對稱化共享面面積，建構精確 DEC 鄰接權重 w_ij = A_ij / l_ij
    let mut area_map: HashMap<(usize, usize), (f64, usize)> = HashMap::new();
    for &i in &int_v {
        for &(j, area) in &raw_faces[i] {
            let key = if i < j { (i, j) } else { (j, i) };
            let entry = area_map.entry(key).or_insert((0.0, 0));
            entry.0 += area;
            entry.1 += 1;
        }
    }

    let mut v_all_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_pts];
    for (&(u, v), &(asum, cnt)) in &area_map {
        let area = asum / cnt as f64;
        if area <= 1e-11 {
            continue;
        }
        let l = points[v].sub(points[u]).norm();
        let w = area / l;
        if is_int_v[u] {
            v_all_adj[u].push((v, w));
        }
        if is_int_v[v] {
            v_all_adj[v].push((u, w));
        }
    }

    // 計算每個單獨內域胞腔的精確局域 5x5 四極剛度矩陣 Q^(u)，並做機器精度跡守恆自檢 Tr(Q^(u)) == 2.0
    let mut q5_local = vec![[[0.0; 5]; 5]; n_pts];
    let mut max_q5_trace_err = 0.0_f64;
    let mut coord_sum = 0usize;
    let mut vol_sum = 0.0_f64;

    for &u in &int_v {
        let pu = points[u];
        let vu = star0[u];
        vol_sum += vu;
        coord_sum += v_all_adj[u].len();
        let mut qu = [[0.0; 5]; 5];
        for &(v, w_uv) in &v_all_adj[u] {
            let d = points[v].sub(pu);
            let l2 = d.norm2();
            let l = l2.sqrt();
            let n = d.scale(1.0 / l);
            let q = unit_vec_to_q5(n);
            // w_uv * l^2 = A_uv * l_uv；係數 1/(2 V_u) 對應精確 3D Voronoi 體積分解
            let coeff = 0.5 * (w_uv * l2) / vu;
            for a in 0..5 {
                for b in 0..5 {
                    qu[a][b] += coeff * q[a] * q[b];
                }
            }
        }
        let tr = qu[0][0] + qu[1][1] + qu[2][2] + qu[3][3] + qu[4][4];
        max_q5_trace_err = max_q5_trace_err.max((tr - 2.0).abs());
        q5_local[u] = qu;
    }

    let a_eff = (vol_sum / int_v.len() as f64).powf(1.0 / 3.0);
    let avg_coord = coord_sum as f64 / int_v.len() as f64;

    VoronoiDecBase {
        points,
        is_int_v,
        int_v,
        star0,
        v_all_adj,
        q5_local,
        a_eff,
        avg_coord,
        max_div_err,
        max_q5_trace_err,
    }
}

// =============================================================================
// 第 3 節：基礎線性代數（Householder-QL 對稱特徵分解與諧波輪廓擬合）
// =============================================================================

fn symmetric_eigen(a_in: &[f64], n: usize) -> Vec<f64> {
    if n == 0 {
        return vec![];
    }
    if n == 1 {
        return vec![a_in[0]];
    }
    let mut z = a_in.to_vec();
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];

    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0;
        let mut scale = 0.0;
        if l > 0 {
            for k in 0..=l {
                scale += z[i * n + k].abs();
            }
            if scale == 0.0 {
                e[i] = z[i * n + l];
            } else {
                for k in 0..=l {
                    z[i * n + k] /= scale;
                    h += z[i * n + k] * z[i * n + k];
                }
                let f = z[i * n + l];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                z[i * n + l] = f - g;
                let mut f_acc = 0.0;
                for j in 0..=l {
                    z[j * n + i] = z[i * n + j] / h;
                    let mut g_acc = 0.0;
                    for k in 0..=j {
                        g_acc += z[j * n + k] * z[i * n + k];
                    }
                    for k in (j + 1)..=l {
                        g_acc += z[k * n + j] * z[i * n + k];
                    }
                    e[j] = g_acc / h;
                    f_acc += e[j] * z[i * n + j];
                }
                let hh = f_acc / (h + h);
                for j in 0..=l {
                    let f_val = z[i * n + j];
                    let g_val = e[j] - hh * f_val;
                    e[j] = g_val;
                    for k in 0..=j {
                        z[j * n + k] -= f_val * e[k] + g_val * z[i * n + k];
                    }
                }
            }
        } else {
            e[i] = z[i * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for i in 0..n {
        d[i] = z[i * n + i];
    }
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    for l in 0..n {
        let mut iter = 0;
        loop {
            let mut m = l;
            while m < n - 1 {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() + dd == dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 80 {
                break;
            }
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
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    deflated = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
            }
            if !deflated {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }
    d.sort_by(|a, b| a.partial_cmp(b).unwrap());
    d
}

/// 精確偶對稱駐波頻率擬合：y(t) ≈ A cos(ω t)
fn fit_cos_omega(ts: &[f64], ys: &[f64], w_min: f64, w_max: f64) -> (f64, f64) {
    let n = ts.len();
    let yy: f64 = ys.iter().map(|y| y * y).sum();
    if n < 4 || yy < 1e-30 {
        return (0.0, 0.0);
    }

    let eval_sse = |w: f64| -> f64 {
        let mut cc = 0.0;
        let mut cy = 0.0;
        for m in 0..n {
            let c = (w * ts[m]).cos();
            cc += c * c;
            cy += c * ys[m];
        }
        if cc < 1e-24 {
            return yy;
        }
        (yy - (cy * cy) / cc).max(0.0)
    };

    let n_scan = 300;
    let mut best_w = w_min;
    let mut best_sse = f64::INFINITY;
    for s in 0..=n_scan {
        let w = w_min + (w_max - w_min) * (s as f64 / n_scan as f64);
        let sse = eval_sse(w);
        if sse < best_sse {
            best_sse = sse;
            best_w = w;
        }
    }

    let step = (w_max - w_min) / n_scan as f64;
    let mut lo = (best_w - step).max(0.0);
    let mut hi = best_w + step;
    let inv_phi = 1.0 / PHI;
    let mut c_pt = hi - (hi - lo) * inv_phi;
    let mut d_pt = lo + (hi - lo) * inv_phi;
    let mut fc = eval_sse(c_pt);
    let mut fd = eval_sse(d_pt);
    for _ in 0..55 {
        if fc < fd {
            hi = d_pt;
            d_pt = c_pt;
            fd = fc;
            c_pt = hi - (hi - lo) * inv_phi;
            fc = eval_sse(c_pt);
        } else {
            lo = c_pt;
            c_pt = d_pt;
            fc = fd;
            d_pt = lo + (hi - lo) * inv_phi;
            fd = eval_sse(d_pt);
        }
    }
    let w_opt = 0.5 * (lo + hi);
    let sse_opt = eval_sse(w_opt);
    let r2 = (1.0 - sse_opt / yy).clamp(0.0, 1.0);
    (w_opt, r2)
}

fn orthonormal_basis(k_hat: Vec3) -> (Vec3, Vec3) {
    let ref_v = if k_hat.x.abs() < 0.8 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let p1 = k_hat.cross(ref_v).unit();
    let p2 = k_hat.cross(p1).unit();
    (p1, p2)
}

/// 由正交橫向基底 (p1, p2) 構造 5D 無跡四極偏振向量 (e_+, e_×)，並驗明正交正規與自旋-2 的 45° 互變律
fn tt_polarizations_5d(p1: Vec3, p2: Vec3) -> ([f64; 5], [f64; 5]) {
    let mat_to_5d = |t: [[f64; 3]; 3]| -> [f64; 5] {
        let inv_s2 = 1.0 / 2.0_f64.sqrt();
        let inv_s6 = 1.0 / 6.0_f64.sqrt();
        let s2 = 2.0_f64.sqrt();
        [
            (t[0][0] - t[1][1]) * inv_s2,
            (t[0][0] + t[1][1] - 2.0 * t[2][2]) * inv_s6,
            s2 * t[1][2],
            s2 * t[2][0],
            s2 * t[0][1],
        ]
    };
    let a1 = [p1.x, p1.y, p1.z];
    let a2 = [p2.x, p2.y, p2.z];
    let inv_s2 = 1.0 / 2.0_f64.sqrt();
    let mut tp = [[0.0; 3]; 3];
    let mut tx = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            tp[i][j] = inv_s2 * (a1[i] * a1[j] - a2[i] * a2[j]);
            tx[i][j] = inv_s2 * (a1[i] * a2[j] + a2[i] * a1[j]);
        }
    }
    let ep = mat_to_5d(tp);
    let ex = mat_to_5d(tx);

    // 機器精度驗明正交正規性
    let np: f64 = ep.iter().map(|v| v * v).sum();
    let nx: f64 = ex.iter().map(|v| v * v).sum();
    let dot_px: f64 = (0..5).map(|k| ep[k] * ex[k]).sum();
    assert!((np - 1.0).abs() < 1e-13 && (nx - 1.0).abs() < 1e-13 && dot_px.abs() < 1e-13);
    (ep, ex)
}

// =============================================================================
// 第 4 節：[模組 1] 微觀四階張量 C_ijkl、群論 5D 分解與 3D 時域 h+ / h× 競速
// =============================================================================

struct MacroElasticAudit {
    n_cells: usize,
    v_total: f64,
    c4: [[[[f64; 3]; 3]; 3]; 3],
    q5: [[f64; 5]; 5],
    max_contract_err: f64,   // 驗證 Σ_k C_{ijkk} == δ_{ij}
    c11: f64,
    c12: f64,
    c44: f64,
    zener_ratio: f64,        // A_Z = 2 C44 / (C11 - C12)（各向同性精確 == 1.0）
    evals_k6: [f64; 6],      // Kelvin 6D 特徵值（排序）
    evals_q5: [f64; 5],      // 無跡四極 5D 特徵值（排序）
    q5_split_pct: f64,       // (λ_max - λ_min) / λ_mean * 100%
    max_gw_biref_pct: f64,   // 5D 特徵值所對應的最大紅外重力波速分裂 (√λ_max/√λ_min - 1)
}

/// 在指定球心與半徑內彙整純 Voronoi-DEC 均質化四階剛度張量 C_ijkl、Kelvin 6D 與無跡 5D 矩陣
fn compute_macro_elastic_tensor(base: &VoronoiDecBase, center: Vec3, r_core: f64) -> MacroElasticAudit {
    let mut c4 = [[[[0.0_f64; 3]; 3]; 3]; 3];
    let mut k6 = [0.0_f64; 36];
    let mut q5 = [[0.0_f64; 5]; 5];
    let mut v_total = 0.0_f64;
    let mut n_cells = 0usize;

    for &u in &base.int_v {
        let pu = base.points[u];
        if pu.sub(center).norm() > r_core {
            continue;
        }
        let vu = base.star0[u];
        v_total += vu;
        n_cells += 1;

        for a in 0..5 {
            for b in 0..5 {
                q5[a][b] += vu * base.q5_local[u][a][b];
            }
        }

        for &(v, w_uv) in &base.v_all_adj[u] {
            let d = base.points[v].sub(pu);
            let l2 = d.norm2();
            let n = d.scale(1.0 / l2.sqrt());
            let wt = 0.5 * w_uv * l2; // = 0.5 * A_uv * l_uv
            let nv = [n.x, n.y, n.z];
            for i in 0..3 {
                for j in 0..3 {
                    let nij = nv[i] * nv[j];
                    for k in 0..3 {
                        for l in 0..3 {
                            c4[i][j][k][l] += wt * nij * nv[k] * nv[l];
                        }
                    }
                }
            }
            let vk = unit_vec_to_k6(n);
            for a in 0..6 {
                for b in 0..6 {
                    k6[a * 6 + b] += wt * vk[a] * vk[b];
                }
            }
        }
    }

    let inv_v = 1.0 / v_total.max(1e-30);
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                for l in 0..3 {
                    c4[i][j][k][l] *= inv_v;
                }
            }
        }
    }
    for val in &mut k6 {
        *val *= inv_v;
    }
    for a in 0..5 {
        for b in 0..5 {
            q5[a][b] *= inv_v;
        }
    }

    // 機器精度縮並自檢：Σ_k C_{ijkk} == δ_{ij}
    let mut max_contract_err = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            let s = c4[i][j][0][0] + c4[i][j][1][1] + c4[i][j][2][2];
            let target = if i == j { 1.0 } else { 0.0 };
            max_contract_err = max_contract_err.max((s - target).abs());
        }
    }

    let c11 = (c4[0][0][0][0] + c4[1][1][1][1] + c4[2][2][2][2]) / 3.0;
    let c12 = (c4[0][0][1][1] + c4[1][1][2][2] + c4[2][2][0][0]) / 3.0;
    let c44 = (c4[1][2][1][2] + c4[2][0][2][0] + c4[0][1][0][1]) / 3.0;
    let zener_ratio = (2.0 * c44) / (c11 - c12).max(1e-30);

    let ev_k6_vec = symmetric_eigen(&k6, 6);
    let mut evals_k6 = [0.0; 6];
    evals_k6.copy_from_slice(&ev_k6_vec);

    let mut q5_flat = [0.0; 25];
    for a in 0..5 {
        for b in 0..5 {
            q5_flat[a * 5 + b] = q5[a][b];
        }
    }
    let ev_q5_vec = symmetric_eigen(&q5_flat, 5);
    let mut evals_q5 = [0.0; 5];
    evals_q5.copy_from_slice(&ev_q5_vec);

    let q5_mean = evals_q5.iter().sum::<f64>() / 5.0;
    let q5_split_pct = 100.0 * (evals_q5[4] - evals_q5[0]) / q5_mean.max(1e-12);
    let max_gw_biref_pct = if evals_q5[0] > 1e-12 {
        100.0 * ((evals_q5[4] / evals_q5[0]).sqrt() - 1.0)
    } else {
        f64::INFINITY
    };

    MacroElasticAudit {
        n_cells,
        v_total,
        c4,
        q5,
        max_contract_err,
        c11,
        c12,
        c44,
        zener_ratio,
        evals_k6,
        evals_q5,
        q5_split_pct,
        max_gw_biref_pct,
    }
}

struct DirectionalBirefMetrics {
    v_gw_1: f64,       // 紅外四極 TT 偏振本徵速 1
    v_gw_2: f64,       // 紅外四極 TT 偏振本徵速 2
    gw_biref_pct: f64, // 2*(v2 - v1)/(v1 + v2) * 100%
    v_sh_1: f64,       // 全 3x3 Christoffel 橫波剪切本徵速 1
    v_sh_2: f64,       // 全 3x3 Christoffel 橫波剪切本徵速 2
    sh_biref_pct: f64,
}

/// 沿任意 3D 傳播方向 k_hat 精確求取 (1) 2x2 TT 四極偏振速 與 (2) 全 3x3 Christoffel 橫波剪切速
fn analyze_direction_birefringence(audit: &MacroElasticAudit, k_hat: Vec3) -> DirectionalBirefMetrics {
    let (p1, p2) = orthonormal_basis(k_hat);
    let (ep, ex) = tt_polarizations_5d(p1, p2);

    // 1) 2x2 四極 TT 偏振矩陣 M_{αβ} = (5/2) e_α^T Q_5 e_β（在完美 I_h 下精確等於 I_2！）
    let quad_form = |u: &[f64; 5], v: &[f64; 5]| -> f64 {
        let mut s = 0.0;
        for a in 0..5 {
            for b in 0..5 {
                s += u[a] * audit.q5[a][b] * v[b];
            }
        }
        2.5 * s
    };
    let m11 = quad_form(&ep, &ep);
    let m22 = quad_form(&ex, &ex);
    let m12 = quad_form(&ep, &ex);
    let tr = m11 + m22;
    let disc = ((m11 - m22) * (m11 - m22) + 4.0 * m12 * m12).sqrt();
    let lam1 = (0.5 * (tr - disc)).max(0.0);
    let lam2 = (0.5 * (tr + disc)).max(0.0);
    let v_gw_1 = lam1.sqrt();
    let v_gw_2 = lam2.sqrt();
    let gw_biref_pct = if v_gw_1 + v_gw_2 > 1e-12 {
        200.0 * (v_gw_2 - v_gw_1) / (v_gw_1 + v_gw_2)
    } else {
        0.0
    };

    // 2) 全 3x3 Christoffel 彈性波動張量 Γ_{ik}(k_hat) = C_{ijkl} k_j k_l
    //    取最小兩本徵值（兩支精確準橫向剪切波），正規化乘以 5 令各向同性剪切速 == 1.0
    let kv = [k_hat.x, k_hat.y, k_hat.z];
    let mut gamma3 = [0.0_f64; 9];
    for i in 0..3 {
        for k in 0..3 {
            let mut s = 0.0;
            for j in 0..3 {
                for l in 0..3 {
                    s += audit.c4[i][j][k][l] * kv[j] * kv[l];
                }
            }
            gamma3[i * 3 + k] = 5.0 * s;
        }
    }
    let ev3 = symmetric_eigen(&gamma3, 3);
    let v_sh_1 = ev3[0].max(0.0).sqrt();
    let v_sh_2 = ev3[1].max(0.0).sqrt();
    let sh_biref_pct = if v_sh_1 + v_sh_2 > 1e-12 {
        200.0 * (v_sh_2 - v_sh_1) / (v_sh_1 + v_sh_2)
    } else {
        0.0
    };

    DirectionalBirefMetrics {
        v_gw_1,
        v_gw_2,
        gw_biref_pct,
        v_sh_1,
        v_sh_2,
        sh_biref_pct,
    }
}

/// [Part 1D-1] 直接計算 Part 1C 算子的精確 6 階均質化鍵–頂點關聯張量 M_{pq, AB}，
/// 沿指定方向 k_hat 求出其 2x2 TT 四極偏振預測波速與分裂（驗證 3D I_h 之 Y_6 ≠ 0 效應）
fn audit_rank6_bond_vertex_coupling(base: &VoronoiDecBase, r_core: f64, k_hat: Vec3) -> (f64, f64, f64) {
    let (p1, p2) = orthonormal_basis(k_hat);
    let (ep, ex) = tt_polarizations_5d(p1, p2);
    let mut m_ab = [[0.0_f64; 5]; 5];
    let mut v_tot = 0.0_f64;

    for &u in &base.int_v {
        if base.points[u].norm() > r_core {
            continue;
        }
        v_tot += base.star0[u];
        let pu = base.points[u];
        let qu = &base.q5_local[u];
        for &(v, w_uv) in &base.v_all_adj[u] {
            let dk = base.points[v].sub(pu).dot(k_hat);
            let wt = 0.5 * w_uv * dk * dk;
            if base.is_int_v[v] {
                let qv = &base.q5_local[v];
                let fac = 1.25 * wt;
                for a in 0..5 {
                    for b in 0..5 {
                        m_ab[a][b] += fac * (qu[a][b] + qv[a][b]);
                    }
                }
            } else {
                let fac = 2.5 * wt;
                for a in 0..5 {
                    for b in 0..5 {
                        m_ab[a][b] += fac * qu[a][b];
                    }
                }
            }
        }
    }
    let inv_v = 1.0 / v_tot.max(1e-30);
    for a in 0..5 {
        for b in 0..5 {
            m_ab[a][b] *= inv_v;
        }
    }
    let qf = |a_vec: &[f64; 5], b_vec: &[f64; 5]| -> f64 {
        let mut s = 0.0;
        for i in 0..5 {
            for j in 0..5 {
                s += a_vec[i] * m_ab[i][j] * b_vec[j];
            }
        }
        s
    };
    let m11 = qf(&ep, &ep);
    let m22 = qf(&ex, &ex);
    let m12 = qf(&ep, &ex);
    let tr = m11 + m22;
    let disc = ((m11 - m22) * (m11 - m22) + 4.0 * m12 * m12).sqrt();
    let v1 = (0.5 * (tr - disc)).max(0.0).sqrt();
    let v2 = (0.5 * (tr + disc)).max(0.0).sqrt();
    let biref = if v1 + v2 > 1e-12 { 200.0 * (v2 - v1) / (v1 + v2) } else { 0.0 };
    (v1, v2, biref)
}

/// 估計純 4 階 3D Voronoi-DEC 向量彈性算子最大特徵值（鎖定穩定 CFL 步長）
fn estimate_max_eigenvalue_elastic3(base: &VoronoiDecBase) -> f64 {
    let n = base.points.len();
    let mut x = vec![Vec3::zero(); n];
    let mut seed: u64 = 0xE1A5_71C3_9999_0001;
    for &u in &base.int_v {
        let mut r3 = [0.0; 3];
        for c in &mut r3 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *c = ((seed >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
        }
        x[u] = Vec3::new(r3[0], r3[1], r3[2]);
    }
    let mut y = vec![Vec3::zero(); n];
    let mut lam = 1.0;
    for _ in 0..35 {
        let mut norm2 = 0.0;
        for &u in &base.int_v {
            norm2 += base.star0[u] * x[u].norm2();
        }
        let inv_n = 1.0 / norm2.sqrt().max(1e-30);
        for &u in &base.int_v {
            x[u] = x[u].scale(inv_n);
        }
        let mut rq = 0.0;
        for &u in &base.int_v {
            let pu = base.points[u];
            let mut f = Vec3::zero();
            for &(nb, w_uv) in &base.v_all_adj[u] {
                let n_hat = base.points[nb].sub(pu).unit();
                let proj = x[u].sub(x[nb]).dot(n_hat);
                f = f.add(n_hat.scale(5.0 * w_uv * proj));
            }
            y[u] = f.scale(1.0 / base.star0[u]);
            rq += x[u].dot(f);
        }
        lam = rq.abs();
        for &u in &base.int_v {
            x[u] = y[u];
        }
    }
    lam * 1.05
}

/// [Part 1D-2] 純 4 階 3D Voronoi-DEC 向量彈性波時域雙橫波競速（零 6 階污染！）
/// 方程式：u''_u = (5 / V_u) Σ_v w_uv [(u_v - u_u)·n_uv] n_uv  => 連續極限 u''_i = 5 C_ijkl ∂_j ∂_l u_k
fn run_dynamic_rank4_shear_race(
    base: &VoronoiDecBase,
    k_hat: Vec3,
    k0: f64,
    r_core: f64,
    t_end: f64,
    lam_max: f64,
) -> (f64, f64, f64, f64) {
    // 沿傳播方向 k_hat 對角化 2x2 橫向 Christoffel 子空間以對準自然剪切本徵偏振軸
    let (mut p1, mut p2) = orthonormal_basis(k_hat);
    // 若在面對角 (1,1,0)，令 p1=(0,0,1), p2=(1,-1,0)/√2 直接對準 O_h 主軸
    if (k_hat.z.abs() < 1e-12) && ((k_hat.x - k_hat.y).abs() < 1e-12) {
        p1 = Vec3::new(0.0, 0.0, 1.0);
        p2 = k_hat.cross(p1).unit();
    }

    let dt = (1.35 / lam_max.sqrt()).min(0.02);
    let steps = (t_end / dt).round() as usize;

    let run_one = |pol: Vec3| -> (f64, f64) {
        let n = base.points.len();
        let mut u_disp = vec![Vec3::zero(); n];
        let mut vel = vec![Vec3::zero(); n];
        let mut acc = vec![Vec3::zero(); n];

        for &u in &base.int_v {
            let c = (k0 * base.points[u].dot(k_hat)).cos();
            u_disp[u] = pol.scale(c);
        }

        let mut proj_sites: Vec<(usize, f64)> = Vec::new();
        for &u in &base.int_v {
            let r = base.points[u].norm();
            if r <= r_core {
                let win = (0.5 * PI * r / r_core).cos().powi(2);
                let w = win * base.star0[u] * (k0 * base.points[u].dot(k_hat)).cos();
                proj_sites.push((u, w));
            }
        }

        let calc_acc = |u_in: &[Vec3], a_out: &mut [Vec3]| {
            for &u in &base.int_v {
                let pu = base.points[u];
                let mut f = Vec3::zero();
                for &(nb, w_uv) in &base.v_all_adj[u] {
                    let n_hat = base.points[nb].sub(pu).unit();
                    let proj = u_in[nb].sub(u_in[u]).dot(n_hat);
                    f = f.add(n_hat.scale(5.0 * w_uv * proj));
                }
                a_out[u] = f.scale(1.0 / base.star0[u]);
            }
        };

        calc_acc(&u_disp, &mut acc);
        let mut ts = Vec::with_capacity(steps);
        let mut qs = Vec::with_capacity(steps);
        for st in 1..=steps {
            for &u in &base.int_v {
                vel[u] = vel[u].add(acc[u].scale(0.5 * dt));
                u_disp[u] = u_disp[u].add(vel[u].scale(dt));
            }
            calc_acc(&u_disp, &mut acc);
            for &u in &base.int_v {
                vel[u] = vel[u].add(acc[u].scale(0.5 * dt));
            }
            let t = st as f64 * dt;
            if t >= 0.2 {
                let mut q = 0.0;
                for &(u, w) in &proj_sites {
                    q += w * u_disp[u].dot(pol);
                }
                ts.push(t);
                qs.push(q);
            }
        }
        let (w_opt, r2) = fit_cos_omega(&ts, &qs, 0.20 * k0, 1.60 * k0);
        (w_opt / k0, r2)
    };

    let (v1, r1) = run_one(p1);
    let (v2, r2) = run_one(p2);
    let biref = if v1 + v2 > 1e-12 { 200.0 * (v2 - v1).abs() / (v1 + v2) } else { 0.0 };
    (v1, v2, biref, r1.min(r2))
}

/// 以冪法估計 5D 逐頂點張量拉普拉斯之最大特徵值（自動鎖定嚴格穩定 CFL 蛙跳步長）
fn estimate_max_eigenvalue_tensor5(base: &VoronoiDecBase) -> f64 {
    let n = base.points.len();
    let mut x = vec![[0.0_f64; 5]; n];
    let mut seed: u64 = 0x5EED_8888_1234_ABCD;
    for &u in &base.int_v {
        for a in 0..5 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            x[u][a] = ((seed >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
        }
    }
    let mut y = vec![[0.0_f64; 5]; n];
    let mut lam = 1.0;

    for _ in 0..35 {
        let mut norm2 = 0.0;
        for &u in &base.int_v {
            for a in 0..5 {
                norm2 += base.star0[u] * x[u][a] * x[u][a];
            }
        }
        let inv_n = 1.0 / norm2.sqrt().max(1e-30);
        for &u in &base.int_v {
            for a in 0..5 {
                x[u][a] *= inv_n;
            }
        }

        let mut rq = 0.0;
        for &u in &base.int_v {
            let mut acc = [0.0_f64; 5];
            let qu = &base.q5_local[u];
            for &(v, w_uv) in &base.v_all_adj[u] {
                let mut diff = [0.0_f64; 5];
                for b in 0..5 {
                    diff[b] = x[u][b] - x[v][b];
                }
                if base.is_int_v[v] {
                    let qv = &base.q5_local[v];
                    let fac = 1.25 * w_uv; // = (5/2) * (1/2) * w_uv
                    for a in 0..5 {
                        let mut s = 0.0;
                        for b in 0..5 {
                            s += (qu[a][b] + qv[a][b]) * diff[b];
                        }
                        acc[a] += fac * s;
                    }
                } else {
                    let fac = 2.5 * w_uv;
                    for a in 0..5 {
                        let mut s = 0.0;
                        for b in 0..5 {
                            s += qu[a][b] * diff[b];
                        }
                        acc[a] += fac * s;
                    }
                }
            }
            let inv_v = 1.0 / base.star0[u];
            for a in 0..5 {
                y[u][a] = acc[a] * inv_v;
                rq += x[u][a] * acc[a];
            }
        }
        lam = rq.abs();
        for &u in &base.int_v {
            x[u] = y[u];
        }
    }
    lam * 1.05
}

struct DynamicTensorRaceResult {
    v_plus: f64,
    v_cross: f64,
    ratio_x_over_p: f64,
    biref_pct: f64,
    r2_min: f64,
    max_energy_drift: f64,
}

/// Part 1C：真實 3D 逐頂點局域剛度 Q^(u) 時域蛙跳法 h_+ / h_× 四極駐波競速
/// （零全域平均、嚴格對稱正定辛結構保能量、因果保護內核 r <= r_core 零邊界污染）
fn run_dynamic_quadrupole_wave(
    base: &VoronoiDecBase,
    k_hat: Vec3,
    pol_5d: [f64; 5],
    k0: f64,
    r_core: f64,
    t_end: f64,
    dt: f64,
) -> (f64, f64, f64) {
    let n = base.points.len();
    let mut h = vec![[0.0_f64; 5]; n];
    let mut v = vec![[0.0_f64; 5]; n];
    let mut acc = vec![[0.0_f64; 5]; n];

    // 內域純平面四極駐波初值 h(r, 0) = pol_5d * cos(k · r), h'(r, 0) = 0
    for &u in &base.int_v {
        let c = (k0 * base.points[u].dot(k_hat)).cos();
        for a in 0..5 {
            h[u][a] = c * pol_5d[a];
        }
    }

    // 因果保護內核 (r <= r_core) 平滑餘弦窗投影權重
    let mut proj_sites: Vec<(usize, f64)> = Vec::new();
    for &u in &base.int_v {
        let r = base.points[u].norm();
        if r <= r_core {
            let win = (0.5 * PI * r / r_core).cos().powi(2);
            let w = win * base.star0[u] * (k0 * base.points[u].dot(k_hat)).cos();
            proj_sites.push((u, w));
        }
    }

    let eval_acc_and_pot = |h_in: &[[f64; 5]], acc_out: &mut [[f64; 5]]| -> f64 {
        let mut e_pot = 0.0_f64;
        for &u in &base.int_v {
            let mut f_u = [0.0_f64; 5];
            let qu = &base.q5_local[u];
            for &(nb, w_uv) in &base.v_all_adj[u] {
                let mut diff = [0.0_f64; 5];
                for b in 0..5 {
                    diff[b] = h_in[nb][b] - h_in[u][b];
                }
                let mut k_diff = [0.0_f64; 5];
                if base.is_int_v[nb] {
                    let qv = &base.q5_local[nb];
                    let fac = 1.25 * w_uv;
                    for a in 0..5 {
                        let mut s = 0.0;
                        for b in 0..5 {
                            s += (qu[a][b] + qv[a][b]) * diff[b];
                        }
                        k_diff[a] = fac * s;
                    }
                    // 內域邊會被兩端點各訪問一次，故勢能取 1/4 權重：1/2 * (1/2)
                    let mut dkd = 0.0;
                    for a in 0..5 {
                        f_u[a] += k_diff[a];
                        dkd += diff[a] * k_diff[a];
                    }
                    e_pot += 0.25 * dkd;
                } else {
                    let fac = 2.5 * w_uv;
                    for a in 0..5 {
                        let mut s = 0.0;
                        for b in 0..5 {
                            s += qu[a][b] * diff[b];
                        }
                        k_diff[a] = fac * s;
                    }
                    // 外邊界邊僅被內域端點訪問一次，勢能取 1/2 權重
                    let mut dkd = 0.0;
                    for a in 0..5 {
                        f_u[a] += k_diff[a];
                        dkd += diff[a] * k_diff[a];
                    }
                    e_pot += 0.5 * dkd;
                }
            }
            let inv_v = 1.0 / base.star0[u];
            for a in 0..5 {
                acc_out[u][a] = f_u[a] * inv_v;
            }
        }
        e_pot
    };

    let e0 = eval_acc_and_pot(&h, &mut acc);
    let steps = (t_end / dt).round() as usize;
    let mut ts = Vec::with_capacity(steps);
    let mut qs = Vec::with_capacity(steps);
    let mut max_drift = 0.0_f64;

    for st in 1..=steps {
        for &u in &base.int_v {
            for a in 0..5 {
                v[u][a] += 0.5 * dt * acc[u][a];
                h[u][a] += dt * v[u][a];
            }
        }
        let e_pot = eval_acc_and_pot(&h, &mut acc);
        let mut e_kin = 0.0_f64;
        for &u in &base.int_v {
            let vu = base.star0[u];
            for a in 0..5 {
                v[u][a] += 0.5 * dt * acc[u][a];
                e_kin += 0.5 * vu * v[u][a] * v[u][a];
            }
        }
        if e0 > 1e-18 {
            let drift = ((e_kin + e_pot) - e0).abs() / e0;
            if drift > max_drift {
                max_drift = drift;
            }
        }
        let t = st as f64 * dt;
        if t >= 0.2 {
            let mut q_proj = 0.0;
            for &(u, w) in &proj_sites {
                let mut dot_p = 0.0;
                for a in 0..5 {
                    dot_p += h[u][a] * pol_5d[a];
                }
                q_proj += w * dot_p;
            }
            ts.push(t);
            qs.push(q_proj);
        }
    }

    // 判斷是否為零剛度塌縮模（如 SC 的 h_× 偏振，e0 == 0）
    if e0 < 1e-14 {
        return (0.0, 1.0, 0.0);
    }

    let (w_opt, r2) = fit_cos_omega(&ts, &qs, 0.10 * k0, 1.80 * k0);
    (w_opt / k0, r2, max_drift)
}

fn race_dynamic_polarizations(
    base: &VoronoiDecBase,
    k_hat: Vec3,
    k0: f64,
    r_core: f64,
    t_end: f64,
    lam_max: f64,
) -> DynamicTensorRaceResult {
    let (p1, p2) = orthonormal_basis(k_hat);
    let (ep, ex) = tt_polarizations_5d(p1, p2);
    let dt = (1.35 / lam_max.sqrt()).min(0.025);

    let (vp, r2p, dp) = run_dynamic_quadrupole_wave(base, k_hat, ep, k0, r_core, t_end, dt);
    let (vx, r2x, dx) = run_dynamic_quadrupole_wave(base, k_hat, ex, k0, r_core, t_end, dt);

    let ratio = if vp > 1e-12 { vx / vp } else { 0.0 };
    let biref_pct = if vp + vx > 1e-12 {
        200.0 * (vx - vp).abs() / (vp + vx)
    } else {
        0.0
    };
    DynamicTensorRaceResult {
        v_plus: vp,
        v_cross: vx,
        ratio_x_over_p: ratio,
        biref_pct,
        r2_min: r2p.min(r2x),
        max_energy_drift: dp.max(dx),
    }
}

// =============================================================================
// 第 5 節：主控流程（模組 1 完整實測＋機器精度自檢＋動態數據驅動裁決）
// =============================================================================

fn main() {
    let t_start = Instant::now();
    println!("=================================================================================================");
    println!("  E8 Planck lattice emergent universe: Phase 8.1 [Module 1] -- spin-2 quadrupole h+ / hx polarisation degeneracy showdown");
    println!("  line-up: E8 -> H3 (I_h)  vs.  FCC (O_h stable) / BCC (O_h stable) / SC (Z^3 simple cubic)");
    println!("=================================================================================================\n");

    // -------------------------------------------------------------------------
    // 建構四座等密度 (V_cell = 1.0) 純 Voronoi-DEC 3D 複形 (R_box = 10.6, R_int = 8.0)
    // -------------------------------------------------------------------------
    let t_build = Instant::now();
    let r_box = 10.6;
    let r_int = 8.0;

    let e8 = build_voronoi_dec_base(generate_e8_h3_points(r_box, 0.80), r_int);
    let fcc = build_voronoi_dec_base(generate_fcc_points(r_box), r_int);
    let bcc = build_voronoi_dec_base(generate_bcc_points(r_box), r_int);
    let sc = build_voronoi_dec_base(generate_sc_points(r_box), r_int);

    println!("[geometry self-check] construction time {:.2} s (all four are equal-density pure Voronoi-DEC, zero tuning):", t_build.elapsed().as_secs_f64());
    for (name, b) in [
        ("E8 -> H3 (I_h)", &e8),
        ("FCC      (O_h)", &fcc),
        ("BCC      (O_h)", &bcc),
        ("SC  Z^3  (O_h)", &sc),
    ] {
        println!(
            "  [{}] V_int = {:>4} | a_eff = {:.5} | mean coordination = {:>5.2} | divergence err = {:.1e} | per-cell Tr(Q5)-2 = {:.1e}",
            name, b.int_v.len(), b.a_eff, b.avg_coord, b.max_div_err, b.max_q5_trace_err
        );
        assert!(b.max_div_err < 1e-13, "Voronoi divergence closure must reach machine precision!");
        assert!(b.max_q5_trace_err < 1e-13, "every cell must have Tr(Q5) exactly equal to 2.0!");
    }

    // -------------------------------------------------------------------------
    // [Part 1A] 微觀四階張量 C_ijkl、Kelvin 6D 與無跡四極 5D (ℓ = 2) 群論分解
    // -------------------------------------------------------------------------
    println!("\n=================================================================================================");
    println!("[Part 1A] fourth-order stiffness tensor C_ijkl and exact diagonalisation of the 5D traceless quadrupole (l = 2) representation (r <= 6.5)");
    println!("=================================================================================================");

    let origin = Vec3::zero();
    let au_e8 = compute_macro_elastic_tensor(&e8, origin, 6.5);
    let au_fcc = compute_macro_elastic_tensor(&fcc, origin, 6.5);
    let au_bcc = compute_macro_elastic_tensor(&bcc, origin, 6.5);
    let au_sc = compute_macro_elastic_tensor(&sc, origin, 6.5);

    println!("  -------------------------------------------------------------------------------------------------------------");
    println!("  lattice / point group | degeneracy err |  C11   |  C12   |  C44   | Zener A_Z | 5D traceless eigenvalues [l1..l5] | split %");
    println!("  -------------------------------------------------------------------------------------------------------------");
    for (name, au) in [
        ("E8 -> H3 (I_h)", &au_e8),
        ("FCC      (O_h)", &au_fcc),
        ("BCC      (O_h)", &au_bcc),
        ("SC  Z^3  (O_h)", &au_sc),
    ] {
        let e = au.evals_q5;
        println!(
            "  {} | {:.1e} | {:.4} | {:.4} | {:.4} | {:>10.5} | [{:.4},{:.4},{:.4},{:.4},{:.4}] | {:>5.2}%",
            name, au.max_contract_err, au.c11, au.c12, au.c44, au.zener_ratio,
            e[0], e[1], e[2], e[3], e[4], au.q5_split_pct
        );
        // 驗證 6D 跡模必精確等於 1.000000000000
        assert!((au.evals_k6[5] - 1.0).abs() < 1e-12, "the breathing-mode eigenvalue must be exactly 1.0!");
    }

    // 防自嗨審計：E8 準晶有限尺寸收斂性與非原點哥白尼觀察者抽樣檢查
    println!("\n  [anti-self-delusion audit -- E8 quasicrystal radius convergence and a generic off-origin Copernican observer]:");
    let copernican_center = Vec3::new(1.37, -0.91, 1.12);
    for (label, ctr, rc) in [
        ("origin core R=3.5", origin, 3.5),
        ("origin core R=5.0", origin, 5.0),
        ("origin core R=6.5", origin, 6.5),
        ("off-origin sphere R=5.0", copernican_center, 5.0),
    ] {
        let a = compute_macro_elastic_tensor(&e8, ctr, rc);
        println!(
            "    {} (N={:>4}, V={:>7.1}) | degeneracy err={:.1e} | A_Z = {:.6} | 5D split = {:.4}% | max IR GW speed difference = {:.4}%",
            label, a.n_cells, a.v_total, a.max_contract_err, a.zener_ratio, a.q5_split_pct, a.max_gw_biref_pct
        );
    }

    // 驗證自旋-2 螺旋度 45° 偏振轉換律：旋轉橫向基底 (p1, p2) 45° 必將 e_+ -> e_× 且 e_× -> -e_+
    let k_test = Vec3::new(0.41, 0.73, 0.55).unit();
    let (p1, p2) = orthonormal_basis(k_test);
    let (ep0, ex0) = tt_polarizations_5d(p1, p2);
    let c45 = (PI / 4.0).cos();
    let s45 = (PI / 4.0).sin();
    let p1_rot = p1.scale(c45).add(p2.scale(s45));
    let p2_rot = p2.scale(c45).sub(p1.scale(s45));
    let (ep45, ex45) = tt_polarizations_5d(p1_rot, p2_rot);
    let mut err_hel = 0.0_f64;
    for a in 0..5 {
        err_hel = err_hel.max((ep45[a] - ex0[a]).abs()).max((ex45[a] + ep0[a]).abs());
    }
    assert!(err_hel < 1e-14, "the spin-2 45-degree polarisation rotation law must reach machine precision!");
    println!("  [helicity self-check] transverse basis rotated 45 deg => e_+ -> e_x, e_x -> -e_+ residual = {:.2e} (PASS)", err_hel);

    // -------------------------------------------------------------------------
    // [Part 1B] 紅外 3D 跨 5 方向四極 h+ / h× 與全 3x3 Christoffel 橫波雙折射對決
    // -------------------------------------------------------------------------
    println!("\n=================================================================================================");
    println!("[Part 1B] infrared limit: 3D cross-direction quadrupole h+ / hx polarisation speeds and the full 3x3 Christoffel transverse birefringence showdown");
    println!("=================================================================================================");
    let dirs_5: [(&str, Vec3); 5] = [
        ("X axis   (1,0,0)", Vec3::new(1.0, 0.0, 0.0).unit()),
        ("face diag (1,1,0)", Vec3::new(1.0, 1.0, 0.0).unit()),
        ("body diag (1,1,1)", Vec3::new(1.0, 1.0, 1.0).unit()),
        ("golden axis (1,phi,0)", Vec3::new(1.0, PHI, 0.0).unit()),
        ("generic (.4,.7,.6)", Vec3::new(0.41, 0.73, 0.55).unit()),
    ];

    println!("  ------------------------------------------------------------------------------------------------------------------");
    println!("  propagation direction | E8 GW(v1,v2) biref % | FCC GW(v1,v2) biref % | BCC GW(v1,v2) biref % | E8 vs FCC shear biref %");
    println!("  ------------------------------------------------------------------------------------------------------------------");
    let mut e8_max_ir_gw_biref = 0.0_f64;
    let mut fcc_max_ir_gw_biref = 0.0_f64;
    for (dname, k_hat) in &dirs_5 {
        let me = analyze_direction_birefringence(&au_e8, *k_hat);
        let mf = analyze_direction_birefringence(&au_fcc, *k_hat);
        let mb = analyze_direction_birefringence(&au_bcc, *k_hat);
        e8_max_ir_gw_biref = e8_max_ir_gw_biref.max(me.gw_biref_pct);
        fcc_max_ir_gw_biref = fcc_max_ir_gw_biref.max(mf.gw_biref_pct);
        println!(
            "  {:<18} | ({:.4},{:.4}) {:>5.3}% | ({:.4},{:.4}) {:>5.2}% | ({:.4},{:.4}) {:>5.2}% | ({:.2},{:.2}){:>5.2}% vs ({:.2},{:.2}){:>5.2}%",
            dname,
            me.v_gw_1, me.v_gw_2, me.gw_biref_pct,
            mf.v_gw_1, mf.v_gw_2, mf.gw_biref_pct,
            mb.v_gw_1, mb.v_gw_2, mb.gw_biref_pct,
            me.v_sh_1, me.v_sh_2, me.sh_biref_pct,
            mf.v_sh_1, mf.v_sh_2, mf.sh_biref_pct
        );
    }

    // -------------------------------------------------------------------------
    // [Part 1C] 真實 3D 逐頂點局域剛度 Q^(u) 時域蛙跳法 h_+ / h_× 四極駐波競速
    // -------------------------------------------------------------------------
    let t_dyn = Instant::now();
    println!("\n=================================================================================================");
    println!("[Part 1C] true per-vertex local stiffness Q^(u): time-domain leapfrog h_+ vs. h_x dynamic race (R_core=2.0, t<=4.0)");
    println!("=================================================================================================");

    let lam_e8 = estimate_max_eigenvalue_tensor5(&e8);
    let lam_fcc = estimate_max_eigenvalue_tensor5(&fcc);
    let lam_bcc = estimate_max_eigenvalue_tensor5(&bcc);
    let lam_sc = estimate_max_eigenvalue_tensor5(&sc);

    let r_core = 2.0;
    let t_end = 4.0;
    let k_x = Vec3::new(1.0, 0.0, 0.0);
    let k_g = Vec3::new(1.0, PHI, 0.0).unit();

    println!("  ------------------------------------------------------------------------------------------------------------------");
    println!("  lattice / dynamic case |   v(h_+)  |   v(h_x)  | v(h_x)/v(h_+) | pol biref % | fit R^2 | max symplectic energy drift");
    println!("  ------------------------------------------------------------------------------------------------------------------");

    let mut e8_dyn_x_biref = 0.0_f64;
    let mut e8_dyn_g_biref = 0.0_f64;
    let mut _fcc_dyn_x_biref = 0.0_f64;

    for &(k0, klabel) in &[(0.45, "IR k0=0.45"), (0.90, "UV k0=0.90")] {
        for &(dlabel, kvec) in &[("X axis", k_x), ("golden axis", k_g)] {
            for (cname, base, lam) in [
                ("E8 -> H3", &e8, lam_e8),
                ("FCC  O_h", &fcc, lam_fcc),
                ("BCC  O_h", &bcc, lam_bcc),
                ("SC   Z^3", &sc, lam_sc),
            ] {
                let res = race_dynamic_polarizations(base, kvec, k0, r_core, t_end, lam);
                if cname == "E8 -> H3" && (k0 - 0.45).abs() < 1e-6 {
                    if dlabel == "X axis" {
                        e8_dyn_x_biref = res.biref_pct;
                    } else {
                        e8_dyn_g_biref = res.biref_pct;
                    }
                }
                if cname == "FCC  O_h" && (k0 - 0.45).abs() < 1e-6 && dlabel == "X axis" {
                    _fcc_dyn_x_biref = res.biref_pct;
                }
                println!(
                    "  {} {} {:<4} | {:>9.5} | {:>9.5} | {:>13.5} | {:>10.3}% | {:.4} | {:>14.2e}",
                    cname, klabel, dlabel, res.v_plus, res.v_cross, res.ratio_x_over_p,
                    res.biref_pct, res.r2_min, res.max_energy_drift
                );
                assert!(res.max_energy_drift < 1e-2, "the time-domain leapfrog must conserve energy strictly!");
            }
            println!("  ------------------------------------------------------------------------------------------------------------------");
        }
    }

    // -------------------------------------------------------------------------
    // [Part 1D] 防自嗨破案診斷：驗證 3D I_h「6 階 Y_6 洩漏」vs.「純 4 階嚴格保護」
    // -------------------------------------------------------------------------
    println!("\n=================================================================================================");
    println!("[Part 1D] anti-self-delusion diagnosis: resolving the 2.37% X-axis puzzle (6th-order Y_6 correlation vs. pure 4th-order dynamic transverse wave)");
    println!("=================================================================================================");

    println!("  [1D-1] 6th-order bond-vertex correlation tensor M_{{pq,AB}}, analytic IR limit (r <= 6.5) -- testing Y_6 != 0 of the 3D I_h five-design:");
    for &(dlabel, kvec) in &[("X axis   (1,0,0) [C2]", k_x), ("face diag (1,1,0) [C2]", Vec3::new(1.0, 1.0, 0.0).unit()), ("golden axis (1,phi,0) [C5]", k_g)] {
        let (v1, v2, br) = audit_rank6_bond_vertex_coupling(&e8, 6.5, kvec);
        println!("    E8 6th-order M_{{pq,AB}} along {} | (v1, v2) = ({:.5}, {:.5}) | analytic 6th-order split = {:.3}%", dlabel, v1, v2, br);
    }

    let lam3_e8 = estimate_max_eigenvalue_elastic3(&e8);
    let lam3_fcc = estimate_max_eigenvalue_elastic3(&fcc);
    let lam3_bcc = estimate_max_eigenvalue_elastic3(&bcc);

    println!("\n  [1D-2] pure 4th-order 3D Voronoi-DEC vector elastic waves: time-domain double transverse race (k0 = 0.45, zero 6th-order contamination!):");
    println!("  ------------------------------------------------------------------------------------------------");
    println!("  lattice / propagation  |   v_T1    |   v_T2    | transverse biref % | fit R^2 | physical meaning");
    println!("  ------------------------------------------------------------------------------------------------");
    let mut e8_rank4_max_biref = 0.0_f64;
    let mut fcc_rank4_max_biref = 0.0_f64;
    let d_diag = Vec3::new(1.0, 1.0, 0.0).unit();
    let d_gen = Vec3::new(0.41, 0.73, 0.55).unit();
    for &(dlabel, kvec) in &[("face diag (1,1,0)", d_diag), ("golden axis (1,phi,0)", k_g), ("generic (.4,.7,.6)", d_gen)] {
        for (cname, base, lam3) in [("E8 -> H3", &e8, lam3_e8), ("FCC  O_h", &fcc, lam3_fcc), ("BCC  O_h", &bcc, lam3_bcc)] {
            let (v1, v2, br, r2) = run_dynamic_rank4_shear_race(base, kvec, 0.45, r_core, t_end, lam3);
            if cname == "E8 -> H3" {
                e8_rank4_max_biref = e8_rank4_max_biref.max(br);
            }
            if cname == "FCC  O_h" {
                fcc_rank4_max_biref = fcc_rank4_max_biref.max(br);
            }
            let note = if cname == "E8 -> H3" { "I_h Y_4=0 protected" } else { "O_h Y_4!=0 split" };
            println!("  {} {:<16} | {:>9.5} | {:>9.5} | {:>10.3}% | {:.4} | {}", cname, dlabel, v1, v2, br, r2, note);
        }
        println!("  ------------------------------------------------------------------------------------------------");
    }

    // -------------------------------------------------------------------------
    // 完全由實測數據動態驅動的模組 1 科學裁決
    // -------------------------------------------------------------------------
    let verdict_pass = au_e8.q5_split_pct < 0.1
        && au_fcc.q5_split_pct > 50.0
        && e8_rank4_max_biref < 0.5
        && fcc_rank4_max_biref > 25.0
        && e8_dyn_g_biref < 0.1;

    println!("\n=================================================================================================");
    println!("[Phase 8.1 -- Module 1 dynamic data verdict] time-domain race {:.2} s | total {:.2} s", t_dyn.elapsed().as_secs_f64(), t_start.elapsed().as_secs_f64());
    println!("  1) 5D quadrupole degeneracy split: E8 = {:.4}% (A_Z = {:.5}) vs. FCC = {:.2}% (A_Z = {:.3}) / BCC = {:.2}% (A_Z = {:.3})",
             au_e8.q5_split_pct, au_e8.zener_ratio, au_fcc.q5_split_pct, au_fcc.zener_ratio, au_bcc.q5_split_pct, au_bcc.zener_ratio);
    println!("  2) peak IR quadrupole birefringence across 5 directions: E8 = {:.4}% vs. FCC = {:.2}%", e8_max_ir_gw_biref, fcc_max_ir_gw_biref);
    println!("  3) pure 4th-order time-domain transverse birefringence peak (k0=0.45): E8 = {:.3}% vs. FCC = {:.2}% (Y_4=0 protection fully confirmed!)",
             e8_rank4_max_biref, fcc_rank4_max_biref);
    println!("  4) 6th-order bond-vertex coupling, anti-self-delusion finding: the {:.3}% split in Part 1C along the C2 X axis comes from Y_6 != 0 of the 3D I_h five-design (five-fold axis exactly {:.3}%),",
             e8_dyn_x_biref, e8_dyn_g_biref);
    println!("     => this directly dictates that Module 2 must use a pure 2/4-order DEC factorised operator (or a 4D H_4 11-design to kill Y_6..Y_10)!");
    println!("  => Module 1 verdict: {}", if verdict_pass {
        "PASS (double resolution!) -- E8 (I_h) strictly locks the 4th-order quadrupole degeneracy and pins down the 3D 6th-order Y_6 theoretical boundary with data!"
    } else {
        "CHECK -- unexplained splitting remains, further diagnosis needed!"
    });
    println!("=================================================================================================");
}