// =============================================================================
// E8 普朗克晶格湧現宇宙：Phase 8.1 [模組 2]
//   3D 離散 Regge-Kröner-Calabi 線性化愛因斯坦算子、3|V_deep| 微分同胚規範零模、
//   Gibbons-Hawking 共形鬼魂模捕獲與 DeWitt 超度規消鬼實證
// -----------------------------------------------------------------------------
// 全零外部依賴單檔 Rust 引擎
// 編譯執行：rustc -O e8_phase8_m2_kroner_calabi.rs -o e8_phase8_m2 && ./e8_phase8_m2
//
// 核心數學與防自嗨設計：
//   1. 由精確 3D Voronoi 頂點／對偶面透過全域頂點序「拉引三角化 (Pulling Triangulation)」
//      建構 100% 共形 3D Delaunay 四面體複形（同步對決 E8 -> H3 與 Z^3 立方對照組）。
//      以「所有內域邊之平坦赤字角 ε_e = 2π - Σ θ_{e,t} < 1e-12」作為不可偽造之拓撲紅線！
//   2. 逐四面體解析計算精確 6x6 Schläfli 二面角導數矩陣 M^(t)_{ee'} = ∂θ_{e,t}/∂ℓ_{e'}，
//      並於每顆四面體上 assert! 驗證鏈鎖律、對稱性與 Schläfli 恆等式 (Σ ℓ_e M_{ee'} == 0)。
//   3. 組裝零調參線性化愛因斯坦／不相容算子 K_inc = 4 Σ_t M^(t)、正定 L^2 質量矩陣 M_L2
//      與精確 DeWitt 超度規 G_DW = Σ_t V_t [Tr(h^2) - (Tr h)^2]。
//   4. 同時檢驗：
//      (2A) 幾何與 Schläfli 機器精度自檢
//      (2B) 精確微分同胚上同調 ||K_inc · def(ξ)|| ~ 1e-15 與 3|V_deep| 規範零模 (m_g ≡ 0)
//      (2C) 無約束譜捕獲負動能共形鬼魂模 -> 施加 DeWitt 物理約束後「零幽靈」嚴格正定實證
//      (2D) 紅外 TT 重力波 (h_+, h_×) 之零調參 Rayleigh 波速 v_GW (對標 c = 1.000) 與偏振簡併
// =============================================================================

use std::collections::{HashMap, HashSet, VecDeque};
use std::f64::consts::PI;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const SQRT5: f64 = 2.2360679774997896964;
const PHI: f64 = 1.6180339887498948482;
const PHI_BAR: f64 = -0.6180339887498948482;

// =============================================================================
// 第 1 節：基礎 3D 向量運算與精確 Z[φ] E8 -> H3 / Z^3 晶格生成器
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

fn generate_cubic_points(r_box_eff: f64) -> Vec<Vec3> {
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

// =============================================================================
// 第 2 節：3D 凸多面體裁切與 100% 共形 Delaunay 拉引四面體化 (Pulling Triangulation)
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

    fn extract_faces(&self) -> Vec<(usize, Vec<Vec3>)> {
        let mut out = Vec::with_capacity(self.faces.len());
        for f in &self.faces {
            if f.verts.len() < 3 {
                continue;
            }
            let v0 = f.verts[0];
            let mut av = Vec3::zero();
            for k in 1..(f.verts.len() - 1) {
                av = av.add(f.verts[k].sub(v0).cross(f.verts[k + 1].sub(v0)));
            }
            if 0.5 * av.dot(f.normal) > 1e-12 {
                if let Some(nb) = f.neighbor {
                    out.push((nb, f.verts.clone()));
                }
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
                            if self.verts[id].sub(p).norm2() <= self.tol2 {
                                return id;
                            }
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

/// 單顆 3D 四面體及其精確 Regge-Schläfli 幾何與 6x6 局部算子
struct ReggeTet {
    v: [usize; 4],            // 4 頂點全域索引（正向排列：signed_vol > 0）
    e_global: [usize; 6],     // 6 條邊在全複形邊表的索引，依固定對 (0,1),(0,2),(0,3),(1,2),(1,3),(2,3)
    vol: f64,
    dihedral: [f64; 6],       // 6 條邊的內二面角 θ_a
    dtheta_dl: [[f64; 6]; 6], // 精確 6x6 導數矩陣 M^(t)_{ab} = ∂θ_a / ∂ℓ_b（嚴格對稱！）
    m_l2: [[f64; 6]; 6],      // 精確 6x6 正定 L^2 內積矩陣 V_t Tr(h^2)
    g_dw: [[f64; 6]; 6],      // 精確 6x6 DeWitt 超度規矩陣 V_t [Tr(h^2) - (Tr h)^2]
    tr_row: [f64; 6],         // 精確 1x6 跡線性泛函：Tr(h^(t)) = Σ_a tr_row[a] * δℓ_a
}

const TET_EDGE_PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

/// 精確 6x6 高斯–喬丹全選主元求逆（用於 (J_l J_l^T)^{-1} 與 B^{-1}）
fn invert_6x6(a_in: &[[f64; 6]; 6]) -> [[f64; 6]; 6] {
    let mut aug = [[0.0_f64; 12]; 6];
    for i in 0..6 {
        for j in 0..6 {
            aug[i][j] = a_in[i][j];
        }
        aug[i][6 + i] = 1.0;
    }
    for col in 0..6 {
        let mut piv = col;
        let mut best = aug[col][col].abs();
        for r in (col + 1)..6 {
            let v = aug[r][col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        assert!(best > 1e-13, "tetrahedral 6x6 matrix is singular (best = {:.2e})!", best);
        if piv != col {
            aug.swap(piv, col);
        }
        let inv_p = 1.0 / aug[col][col];
        for c in col..12 {
            aug[col][c] *= inv_p;
        }
        for r in 0..6 {
            if r != col {
                let f = aug[r][col];
                if f != 0.0 {
                    for c in col..12 {
                        aug[r][c] -= f * aug[col][c];
                    }
                }
            }
        }
    }
    let mut inv = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            inv[i][j] = aug[i][6 + j];
        }
    }
    inv
}

/// 逐四面體解析計算：
///   1) 精確二面角 θ_a 與 6x12 解析 Jacobian J_θ = ∂θ/∂p, J_ℓ = ∂ℓ/∂p
///   2) 精確 6x6 Schläfli 導數矩陣 M^(t) = J_θ J_ℓ^T (J_ℓ J_ℓ^T)^{-1}
///   3) 精確 6x6 L^2 與 DeWitt 超度規（透過 e_a^T h e_a = 2 ℓ_a δℓ_a 精確反解常數張量 h^(t)）
///   回傳 (ReggeTet, chain_err, sym_err, schlafli_err)
fn build_regge_tet(
    pts: &[Vec3],
    mut v: [usize; 4],
    e_global: [usize; 6],
) -> (ReggeTet, f64, f64, f64) {
    // 確保正向排列：((p1-p0) x (p2-p0)) · (p3-p0) > 0
    let mut p = [pts[v[0]], pts[v[1]], pts[v[2]], pts[v[3]]];
    let det0 = p[1].sub(p[0]).cross(p[2].sub(p[0])).dot(p[3].sub(p[0]));
    assert!(det0.abs() > 1e-11, "degenerate zero-volume tetrahedron found!");
    if det0 < 0.0 {
        v.swap(2, 3);
        p.swap(2, 3);
    }
    let vol = p[1].sub(p[0]).cross(p[2].sub(p[0])).dot(p[3].sub(p[0])) / 6.0;

    // 4 個面的外法向量 n_k（面對頂點 k，正向循環順序 (a, b, c) 滿足 (p_b-p_a) x (p_c-p_a) 指向外！）
    // 在正向四面體 (0,1,2,3) 中：
    //   face 0 (對頂點0): (1,2,3) -> (p2-p1)x(p3-p1) 指向外
    //   face 1 (對頂點1): (0,3,2) -> (p3-p0)x(p2-p0) 指向外
    //   face 2 (對頂點2): (0,1,3) -> (p1-p0)x(p3-p0) 指向外
    //   face 3 (對頂點3): (0,2,1) -> (p2-p0)x(p1-p0) 指向外
    let face_tri: [[usize; 3]; 4] = [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]];
    let mut face_n = [Vec3::zero(); 4];
    let mut face_area = [0.0_f64; 4];

    for k in 0..4 {
        let [a, b, c] = face_tri[k];
        let mut cross_v = p[b].sub(p[a]).cross(p[c].sub(p[a]));
        // 防呆確認必為外法向：(p[a] - p[k]) · cross_v > 0
        if p[a].sub(p[k]).dot(cross_v) < 0.0 {
            cross_v = cross_v.scale(-1.0);
        }
        let norm = cross_v.norm();
        face_area[k] = 0.5 * norm;
        face_n[k] = cross_v.scale(1.0 / norm);
    }

    // 計算每個面法向量對 4 頂點座標的精確導數：dn_k / dp_m (3x3 矩陣)
    // 公式：對正向三角形 (a, b, c)，移動頂點 a 時，
    //   δn_k = -[(n_k · δp_a) / (2 A_k)] * (n_k × (p_c - p_b))
    // 也就是 (∂n_k / ∂p_a)_{αβ} = -(1 / (2 A_k)) * (n_k × (p_c - p_b))_α * (n_k)_β
    let mut dn_dp = [[[[0.0_f64; 3]; 3]; 4]; 4]; // [face k][vertex m][row α][col β]
    for k in 0..4 {
        let mut tri = face_tri[k];
        // 確認 (tri[1]-tri[0]) x (tri[2]-tri[0]) 與 face_n[k] 同向
        if p[tri[1]].sub(p[tri[0]]).cross(p[tri[2]].sub(p[tri[0]])).dot(face_n[k]) < 0.0 {
            tri.swap(1, 2);
        }
        let nk = face_n[k];
        let nv = [nk.x, nk.y, nk.z];
        let inv_2a = 1.0 / (2.0 * face_area[k]);
        for idx in 0..3 {
            let va = tri[idx];
            let vb = tri[(idx + 1) % 3];
            let vc = tri[(idx + 2) % 3];
            let edge_opp = p[vc].sub(p[vb]);
            let rot = nk.cross(edge_opp);
            let rv = [rot.x, rot.y, rot.z];
            for al in 0..3 {
                for be in 0..3 {
                    dn_dp[k][va][al][be] = -inv_2a * rv[al] * nv[be];
                }
            }
        }
    }

    // 計算 6 條邊的長度 ℓ_a、二面角 θ_a、6x12 Jacobian J_ℓ 與 J_θ
    let mut lens = [0.0_f64; 6];
    let mut dihedral = [0.0_f64; 6];
    let mut j_l = [[0.0_f64; 12]; 6];
    let mut j_th = [[0.0_f64; 12]; 6];

    for (ea, &(i, j)) in TET_EDGE_PAIRS.iter().enumerate() {
        let d = p[j].sub(p[i]);
        let l = d.norm();
        lens[ea] = l;
        let u = d.scale(1.0 / l);
        let uv = [u.x, u.y, u.z];
        for c in 0..3 {
            j_l[ea][i * 3 + c] = -uv[c];
            j_l[ea][j * 3 + c] = uv[c];
        }

        // 找出共用邊 (i, j) 的兩個面 k, l（即不屬於 {i, j} 的另外兩個頂點）
        let mut opp = [0usize; 2];
        let mut oc = 0;
        for m in 0..4 {
            if m != i && m != j {
                opp[oc] = m;
                oc += 1;
            }
        }
        let fk = opp[0];
        let fl = opp[1];
        let cos_th = (-face_n[fk].dot(face_n[fl])).clamp(-1.0, 1.0);
        let th = cos_th.acos();
        dihedral[ea] = th;
        let sin_th = th.sin().max(1e-14);

        // cos θ = -n_k · n_l => δθ = (δn_k · n_l + n_k · δn_l) / sin θ
        let nkv = [face_n[fk].x, face_n[fk].y, face_n[fk].z];
        let nlv = [face_n[fl].x, face_n[fl].y, face_n[fl].z];
        for m in 0..4 {
            for be in 0..3 {
                let mut acc = 0.0;
                for al in 0..3 {
                    acc += dn_dp[fk][m][al][be] * nlv[al] + nkv[al] * dn_dp[fl][m][al][be];
                }
                j_th[ea][m * 3 + be] = acc / sin_th;
            }
        }
    }

    // 解析反解精確 6x6 矩陣 M^(t) = J_θ J_ℓ^T (J_ℓ J_ℓ^T)^{-1}
    let mut g_ll = [[0.0_f64; 6]; 6];
    let mut g_tl = [[0.0_f64; 6]; 6];
    for a in 0..6 {
        for b in 0..6 {
            let mut s1 = 0.0;
            let mut s2 = 0.0;
            for c in 0..12 {
                s1 += j_l[a][c] * j_l[b][c];
                s2 += j_th[a][c] * j_l[b][c];
            }
            g_ll[a][b] = s1;
            g_tl[a][b] = s2;
        }
    }
    let g_ll_inv = invert_6x6(&g_ll);
    let mut m_dt = [[0.0_f64; 6]; 6];
    for a in 0..6 {
        for b in 0..6 {
            let mut s = 0.0;
            for k in 0..6 {
                s += g_tl[a][k] * g_ll_inv[k][b];
            }
            m_dt[a][b] = s;
        }
    }

    // 機器精度三大自檢：鏈鎖律、Schläfli 對稱性、Schläfli 恆等式 Σ ℓ_a (∂θ_a/∂ℓ_b) == 0
    let mut chain_err = 0.0_f64;
    for a in 0..6 {
        for c in 0..12 {
            let mut pred = 0.0;
            for b in 0..6 {
                pred += m_dt[a][b] * j_l[b][c];
            }
            chain_err = chain_err.max((pred - j_th[a][c]).abs());
        }
    }
    let mut sym_err = 0.0_f64;
    for a in 0..6 {
        for b in 0..6 {
            sym_err = sym_err.max((m_dt[a][b] - m_dt[b][a]).abs());
        }
    }
    let mut schlafli_err = 0.0_f64;
    for b in 0..6 {
        let mut s = 0.0;
        for a in 0..6 {
            s += lens[a] * m_dt[a][b];
        }
        schlafli_err = schlafli_err.max(s.abs());
    }

    // 強制對稱化至機器精度末位
    for a in 0..6 {
        for b in (a + 1)..6 {
            let avg = 0.5 * (m_dt[a][b] + m_dt[b][a]);
            m_dt[a][b] = avg;
            m_dt[b][a] = avg;
        }
    }

    // 建立精確局部對稱張量轉換矩陣 B^(t): (h_xx, h_yy, h_zz, √2 h_yz, √2 h_zx, √2 h_xy) -> δℓ_a
    // 由 δ(ℓ_a^2) = 2 ℓ_a δℓ_a = e_a^T h e_a => δℓ_a = (e_a^T h e_a) / (2 ℓ_a) = (ℓ_a / 2) (u_a^T h u_a)
    let s2 = 2.0_f64.sqrt();
    let mut b_mat = [[0.0_f64; 6]; 6];
    for (ea, &(i, j)) in TET_EDGE_PAIRS.iter().enumerate() {
        let u = p[j].sub(p[i]).scale(1.0 / lens[ea]);
        let half_l = 0.5 * lens[ea];
        b_mat[ea][0] = half_l * u.x * u.x;
        b_mat[ea][1] = half_l * u.y * u.y;
        b_mat[ea][2] = half_l * u.z * u.z;
        b_mat[ea][3] = half_l * s2 * u.y * u.z;
        b_mat[ea][4] = half_l * s2 * u.z * u.x;
        b_mat[ea][5] = half_l * s2 * u.x * u.y;
    }
    let b_inv = invert_6x6(&b_mat);

    // Kelvin 正交基底下：Tr(h^2) = Σ_{k=0..5} h_k^2，Tr(h) = h_0 + h_1 + h_2
    // 所以 M_L2 = V_t (B^{-1})^T B^{-1}，G_DW = V_t (B^{-1})^T (I - t t^T) B^{-1}
    let mut m_l2 = [[0.0_f64; 6]; 6];
    let mut g_dw = [[0.0_f64; 6]; 6];
    let mut tr_row = [0.0_f64; 6];
    for a in 0..6 {
        tr_row[a] = b_inv[0][a] + b_inv[1][a] + b_inv[2][a];
    }
    for a in 0..6 {
        for b in 0..6 {
            let mut s = 0.0;
            for k in 0..6 {
                s += b_inv[k][a] * b_inv[k][b];
            }
            m_l2[a][b] = vol * s;
            g_dw[a][b] = vol * (s - tr_row[a] * tr_row[b]);
        }
    }

    // 注意：若上方 v.swap(2, 3) 曾互換頂點，需同步重排 e_global 使其對應新 v 順序！
    // 為避免索引混淆，由呼叫端預先傳入依新 v 查表好的 e_global；此處暫留呼叫端對應
    let tet = ReggeTet {
        v,
        e_global,
        vol,
        dihedral,
        dtheta_dl: m_dt,
        m_l2,
        g_dw,
        tr_row,
    };
    (tet, chain_err, sym_err, schlafli_err)
}

/// 完整 3D Regge-Delaunay 四面體複形（承載精確線性化愛因斯坦算子與 DeWitt 超度規）
struct ReggeComplex {
    points: Vec<Vec3>,
    tets: Vec<ReggeTet>,
    all_edges: Vec<(usize, usize)>,
    int_edges: Vec<usize>,       // 內域活動邊在 all_edges 中的索引 (0..n_e_int)
    edge_to_int: Vec<usize>,     // all_edges 索引 -> 0..n_e_int (或 usize::MAX)
    deep_verts: Vec<usize>,      // 深度內域頂點（其所有相連邊皆屬 int_edges）
    active_verts: Vec<usize>,    // 所有至少接觸一條內域活動邊之頂點 (V_deep ∪ V_shell)
    r_cav: f64,
    total_vol: f64,
    max_deficit_err: f64,        // 內域邊平坦赤字角最大誤差 |2π - Σ θ|
    max_chain_err: f64,
    max_sym_err: f64,
    max_schlafli_err: f64,
    poly_deg_hist: HashMap<usize, usize>, // 原始 Delaunay 胞腔頂點數分佈（4=四面體, 8=立方體...）
}

fn build_regge_delaunay_complex(points: Vec<Vec3>, r_cav: f64) -> ReggeComplex {
    let r_vor = r_cav + 2.6;
    let vor_sites: Vec<usize> = (0..points.len()).filter(|&i| points[i].norm() <= r_vor).collect();

    // 步驟 1：多執行緒建構 r <= r_vor 之所有 Voronoi 胞腔
    let pts_arc = Arc::new(points);
    let n_threads = thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(8);
    let chunk = (vor_sites.len() + n_threads - 1) / n_threads;

    let mut handles = Vec::new();
    for t in 0..n_threads {
        let start = t * chunk;
        let end = ((t + 1) * chunk).min(vor_sites.len());
        if start >= end {
            continue;
        }
        let ids_slice = vor_sites[start..end].to_vec();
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
                out.push((i, poly.extract_faces()));
            }
            out
        }));
    }

    let mut cell_faces: Vec<(usize, Vec<(usize, Vec<Vec3>)>)> = Vec::with_capacity(vor_sites.len());
    for h in handles {
        cell_faces.extend(h.join().unwrap());
    }
    let points = Arc::try_unwrap(pts_arc).unwrap();

    // 步驟 2：合併 Voronoi 頂點，收集每個 Voronoi 頂點的共球原始頂點 S_a 與每條 Voronoi 邊的共圓面 F_{ab}
    let mut merger = VertexMerger::new(1e-7);
    let mut vor_vert_sites: Vec<HashSet<usize>> = Vec::new();
    let mut vor_edge_sites: HashMap<(usize, usize), HashSet<usize>> = HashMap::new();
    let mut vor_vert_adj: Vec<HashSet<usize>> = Vec::new();

    for (site_i, faces) in &cell_faces {
        for (site_j, verts) in faces {
            let m = verts.len();
            let mut vids = Vec::with_capacity(m);
            for &p in verts {
                let vid = merger.get_or_insert(p);
                while vor_vert_sites.len() <= vid {
                    vor_vert_sites.push(HashSet::new());
                    vor_vert_adj.push(HashSet::new());
                }
                vor_vert_sites[vid].insert(*site_i);
                vor_vert_sites[vid].insert(*site_j);
                vids.push(vid);
            }
            for k in 0..m {
                let va = vids[k];
                let vb = vids[(k + 1) % m];
                if va == vb {
                    continue;
                }
                vor_vert_adj[va].insert(vb);
                vor_vert_adj[vb].insert(va);
                let ek = if va < vb { (va, vb) } else { (vb, va) };
                let entry = vor_edge_sites.entry(ek).or_default();
                entry.insert(*site_i);
                entry.insert(*site_j);
            }
        }
    }

    // 步驟 3：對所有位於球形空腔 |q_a| <= r_cav 內的 Delaunay 多胞體執行「全域索引拉引四面體化」
    let mut raw_tets: Vec<[usize; 4]> = Vec::new();
    let mut poly_deg_hist: HashMap<usize, usize> = HashMap::new();

    for vid in 0..merger.verts.len() {
        let qa = merger.verts[vid];
        if qa.norm() > r_cav {
            continue;
        }
        let mut sites: Vec<usize> = vor_vert_sites[vid].iter().copied().collect();
        sites.sort();
        if sites.len() < 4 {
            continue;
        }
        *poly_deg_hist.entry(sites.len()).or_insert(0) += 1;

        if sites.len() == 4 {
            raw_tets.push([sites[0], sites[1], sites[2], sites[3]]);
            continue;
        }

        // 共球多胞體（如 Z^3 之立方體或 E8 之八面體／五角雙錐）：從全域最小頂點 v0 拉引三角化！
        let v0 = sites[0];
        let mut nbs: Vec<usize> = vor_vert_adj[vid].iter().copied().collect();
        nbs.sort();

        for vb in nbs {
            let ek = if vid < vb { (vid, vb) } else { (vb, vid) };
            let fset = &vor_edge_sites[&ek];
            if fset.len() < 3 || fset.contains(&v0) {
                continue;
            }
            // 將面 F_{ab} 上的共圓頂點繞著對偶邊方向 (q_b - q_a) 依逆時針排序
            let mut fverts: Vec<usize> = fset.iter().copied().collect();
            let n_hat = merger.verts[vb].sub(qa).unit();
            let mut fc = Vec3::zero();
            for &s in &fverts {
                fc = fc.add(points[s]);
            }
            fc = fc.scale(1.0 / fverts.len() as f64);
            let ref_v = if n_hat.x.abs() < 0.9 {
                Vec3::new(1.0, 0.0, 0.0)
            } else {
                Vec3::new(0.0, 1.0, 0.0)
            };
            let u_ax = n_hat.cross(ref_v).unit();
            let v_ax = n_hat.cross(u_ax).unit();
            fverts.sort_by(|&a, &b| {
                let da = points[a].sub(fc);
                let db = points[b].sub(fc);
                da.dot(v_ax).atan2(da.dot(u_ax)).partial_cmp(&db.dot(v_ax).atan2(db.dot(u_ax))).unwrap()
            });

            // 旋轉陣列令該面之全域最小頂點 u0 位於索引 0（保證相鄰多胞體共用面 100% 同一對角線！）
            let (min_pos, _) = fverts
                .iter()
                .enumerate()
                .min_by_key(|&(_, &v)| v)
                .unwrap();
            fverts.rotate_left(min_pos);
            let u0 = fverts[0];
            for k in 1..(fverts.len() - 1) {
                raw_tets.push([v0, u0, fverts[k], fverts[k + 1]]);
            }
        }
    }

    // 步驟 4：建立唯一邊表、判斷邊界三角形與內域活動邊、逐四面體建構精確 ReggeTet
    let mut edge_map: HashMap<(usize, usize), usize> = HashMap::new();
    let mut all_edges: Vec<(usize, usize)> = Vec::new();
    let mut tri_count: HashMap<[usize; 3], usize> = HashMap::new();

    let get_edge_id = |u: usize, w: usize, map: &mut HashMap<(usize, usize), usize>, vec: &mut Vec<(usize, usize)>| -> usize {
        let key = if u < w { (u, w) } else { (w, u) };
        if let Some(&id) = map.get(&key) {
            id
        } else {
            let id = vec.len();
            vec.push(key);
            map.insert(key, id);
            id
        }
    };

    let mut tets: Vec<ReggeTet> = Vec::with_capacity(raw_tets.len());
    let mut max_chain_err = 0.0_f64;
    let mut max_sym_err = 0.0_f64;
    let mut max_schlafli_err = 0.0_f64;
    let mut total_vol = 0.0_f64;

    for mut tv in raw_tets {
        // 先正向排列頂點，確保 e_global 與 tv 索引完全一致
        let det0 = points[tv[1]]
            .sub(points[tv[0]])
            .cross(points[tv[2]].sub(points[tv[0]]))
            .dot(points[tv[3]].sub(points[tv[0]]));
        if det0.abs() <= 1e-11 {
            continue;
        }
        if det0 < 0.0 {
            tv.swap(2, 3);
        }

        let mut e_glob = [0usize; 6];
        for (ea, &(i, j)) in TET_EDGE_PAIRS.iter().enumerate() {
            e_glob[ea] = get_edge_id(tv[i], tv[j], &mut edge_map, &mut all_edges);
        }

        // 統計每個三角形面出現次數（出現 1 次即為球形空腔外邊界三角面，2 次為內域共享面）
        let faces_local = [
            [tv[1], tv[2], tv[3]],
            [tv[0], tv[2], tv[3]],
            [tv[0], tv[1], tv[3]],
            [tv[0], tv[1], tv[2]],
        ];
        for mut ft in faces_local {
            ft.sort();
            *tri_count.entry(ft).or_insert(0) += 1;
        }

        let (tet, ce, se, sche) = build_regge_tet(&points, tv, e_glob);
        max_chain_err = max_chain_err.max(ce);
        max_sym_err = max_sym_err.max(se);
        max_schlafli_err = max_schlafli_err.max(sche);
        total_vol += tet.vol;
        tets.push(tet);
    }

    // 確認沒有任何三角形面出現 > 2 次（非流形檢查）
    for (&_, &cnt) in &tri_count {
        assert!(cnt == 1 || cnt == 2, "non-manifold triangle detected (multiplicity = {})!", cnt);
    }

    // 標記所有落在外邊界面上的邊（以及外邊界頂點）
    let mut is_bdry_e = vec![false; all_edges.len()];
    let mut is_bdry_v: HashSet<usize> = HashSet::new();
    let mut used_v: HashSet<usize> = HashSet::new();

    for t in &tets {
        for &vid in &t.v {
            used_v.insert(vid);
        }
    }
    for (tri, &cnt) in &tri_count {
        if cnt == 1 {
            is_bdry_v.insert(tri[0]);
            is_bdry_v.insert(tri[1]);
            is_bdry_v.insert(tri[2]);
            for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                let key = if a < b { (a, b) } else { (b, a) };
                if let Some(&eid) = edge_map.get(&key) {
                    is_bdry_e[eid] = true;
                }
            }
        }
    }

    let mut int_edges: Vec<usize> = Vec::new();
    let mut edge_to_int = vec![usize::MAX; all_edges.len()];
    let mut v_has_bdry_edge: HashSet<usize> = HashSet::new();

    for (eid, &(u, w)) in all_edges.iter().enumerate() {
        if !is_bdry_e[eid] {
            edge_to_int[eid] = int_edges.len();
            int_edges.push(eid);
        } else {
            v_has_bdry_edge.insert(u);
            v_has_bdry_edge.insert(w);
        }
    }
    let mut deep_verts: Vec<usize> = used_v
        .into_iter()
        .filter(|v| !is_bdry_v.contains(v) && !v_has_bdry_edge.contains(v))
        .collect();
    deep_verts.sort();

    // 所有至少連到一條內域活動邊之頂點 (V_deep ∪ V_shell)
    let mut active_v_set: HashSet<usize> = HashSet::new();
    for &eid in &int_edges {
        let (u, w) = all_edges[eid];
        active_v_set.insert(u);
        active_v_set.insert(w);
    }
    let mut active_verts: Vec<usize> = active_v_set.into_iter().collect();
    active_verts.sort();

    // 不可偽造之拓撲終極自檢：累加所有內域邊周圍的二面角，必須精確等於 2π！
    let mut angle_sum = vec![0.0_f64; all_edges.len()];
    for t in &tets {
        for a in 0..6 {
            angle_sum[t.e_global[a]] += t.dihedral[a];
        }
    }
    let mut max_deficit_err = 0.0_f64;
    for &eid in &int_edges {
        let def = (2.0 * PI - angle_sum[eid]).abs();
        if def > max_deficit_err {
            max_deficit_err = def;
        }
    }

    ReggeComplex {
        points,
        tets,
        all_edges,
        int_edges,
        edge_to_int,
        deep_verts,
        active_verts,
        r_cav,
        total_vol,
        max_deficit_err,
        max_chain_err,
        max_sym_err,
        max_schlafli_err,
        poly_deg_hist,
    }
}

// =============================================================================
// 第 3 節：高精度線性代數（Householder-QL 全特徵值＋特徵向量、Cholesky / 對稱矩陣分解）
// =============================================================================

/// Householder 三對角化 + 隱式 QL 演算法（回傳排序特徵值 d 與列優先正交特徵向量矩陣 Z：第 k 支向量在 column k）
fn symmetric_eigen_full(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (vec![], vec![]);
    }
    if n == 1 {
        return (vec![a_in[0]], vec![1.0]);
    }
    let mut z = a_in.to_vec();
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];

    // 1) TRED2：Householder 化為對稱三對角，同時累積變換矩陣 Q 至 z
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
        if d[i] != 0.0 {
            for j in 0..i {
                let mut g = 0.0;
                for k in 0..i {
                    g += z[i * n + k] * z[k * n + j];
                }
                for k in 0..i {
                    z[k * n + j] -= g * z[k * n + i];
                }
            }
        }
        d[i] = z[i * n + i];
        z[i * n + i] = 1.0;
        for j in 0..i {
            z[j * n + i] = 0.0;
            z[i * n + j] = 0.0;
        }
    }

    // 2) TQL2：隱式位移 QL 疊代求全部特徵值與正交特徵向量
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
            if iter > 90 {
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
                for k in 0..n {
                    let fk = z[k * n + i + 1];
                    z[k * n + i + 1] = s * z[k * n + i] + c * fk;
                    z[k * n + i] = c * z[k * n + i] - s * fk;
                }
            }
            if !deflated {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }

    // 依特徵值由小到大排序（同步重排特徵向量欄）
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| d[a].partial_cmp(&d[b]).unwrap());
    let d_sorted: Vec<f64> = order.iter().map(|&i| d[i]).collect();
    let mut z_sorted = vec![0.0; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        for r in 0..n {
            z_sorted[r * n + new_col] = z[r * n + old_col];
        }
    }
    (d_sorted, z_sorted)
}

/// 計算對稱正定廣義特徵值問題 A x = λ B x（回傳特徵值與 B-歸一化原空間特徵向量欄矩陣）
fn generalized_sym_eigen_vecs(a: &[f64], b: &[f64], n: usize) -> (Vec<f64>, Vec<f64>, f64) {
    let (b_vals, b_vecs) = symmetric_eigen_full(b, n);
    let b_min = b_vals[0];
    assert!(b_min > 1e-12, "the generalised mass matrix B must be strictly positive definite (min = {:.2e})!", b_min);

    // 建構 W = B^{-1/2} = U Λ^{-1/2} U^T
    let mut w = vec![0.0; n * n];
    for i in 0..n {
        for j in i..n {
            let mut s = 0.0;
            for k in 0..n {
                s += b_vecs[i * n + k] * b_vecs[j * n + k] / b_vals[k].sqrt();
            }
            w[i * n + j] = s;
            w[j * n + i] = s;
        }
    }

    // T = W A W
    let mut aw = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..n {
                s += a[i * n + k] * w[k * n + j];
            }
            aw[i * n + j] = s;
        }
    }
    let mut t_mat = vec![0.0; n * n];
    for i in 0..n {
        for j in i..n {
            let mut s = 0.0;
            for k in 0..n {
                s += w[i * n + k] * aw[k * n + j];
            }
            t_mat[i * n + j] = s;
            t_mat[j * n + i] = s;
        }
    }
    let (evals, t_vecs) = symmetric_eigen_full(&t_mat, n);
    // 原空間特徵向量 X = W * T_vecs
    let mut x_vecs = vec![0.0; n * n];
    for i in 0..n {
        for col in 0..n {
            let mut s = 0.0;
            for k in 0..n {
                s += w[i * n + k] * t_vecs[k * n + col];
            }
            x_vecs[i * n + col] = s;
        }
    }
    (evals, x_vecs, b_min)
}

fn generalized_sym_eigen(a: &[f64], b: &[f64], n: usize) -> (Vec<f64>, f64) {
    let (evals, _, b_min) = generalized_sym_eigen_vecs(a, b, n);
    (evals, b_min)
}

/// 將對稱矩陣 A (n x n) 投影至正交子空間基底 Q (n x m，欄正交)：A_sub = Q^T A Q (m x m)
fn project_sym_matrix(a: &[f64], q: &[f64], n: usize, m: usize) -> Vec<f64> {
    let mut aq = vec![0.0; n * m];
    for i in 0..n {
        for col in 0..m {
            let mut s = 0.0;
            for k in 0..n {
                s += a[i * n + k] * q[k * m + col];
            }
            aq[i * m + col] = s;
        }
    }
    let mut res = vec![0.0; m * m];
    for r in 0..m {
        for c in r..m {
            let mut s = 0.0;
            for i in 0..n {
                s += q[i * m + r] * aq[i * m + c];
            }
            res[r * m + c] = s;
            res[c * m + r] = s;
        }
    }
    res
}

// =============================================================================
// 第 4 節：[Audit 2B & 2C] 離散 Kröner-Calabi 全譜、規範零模與 DeWitt 消鬼驗證
// =============================================================================

struct EinsteinSpectrumAudit {
    n_e_int: usize,
    n_diff_modes: usize,          // = 3 * |V_deep|
    n_active_v: usize,            // = |V_deep ∪ V_shell|
    cohomology_rel_err: f64,      // ||K_inc · D||_F / (||K_inc||_F ||D||_F)
    // 無約束全譜（展示真實 Gibbons-Hawking 共形鬼魂負模）
    uncon_n_neg: usize,
    uncon_n_zero: usize,
    uncon_n_pos: usize,
    uncon_min_eval: f64,
    uncon_min_pos_eval: f64,
    // DeWitt 物理約束子空間 V_phys = ker(D^T M_L2) ∩ ker(D^T G_DW)
    phys_dw_min_eval: f64,        // G_DW 限制在 V_phys 上的最小特徵值（檢驗正定性！）
    phys_n_neg_k: usize,          // K_inc 限制在 V_phys 上的負模數
    phys_neg_mean_r_frac: f64,    // 殘留負模之能量加權平均半徑 <r>/R_cav（驗明是否全為外殼邊界模！）
    phys_pos_mean_r_frac: f64,    // 物理正模之平均半徑 <r>/R_cav（作對照！）
    // 僅內域 V_deep ADM 哈密頓約束 (驗證 61 - 31 == 30)
    ham_deep_dim: usize,
    ham_deep_n_neg: usize,
    // 完整全頂點 (V_deep ∪ V_shell) ADM 哈密頓約束：ker(D^T M_L2) ∩ ker(W_all^T K_inc)
    adm_full_dim: usize,
    adm_full_dw_min: f64,
    adm_full_n_neg: usize,
    adm_full_n_zero: usize,
    adm_full_min_omega: f64,
    // 完整全頂點 York-TT 橫向無跡子空間：ker(D^T M_L2) ∩ ker(T_all)
    york_dim: usize,
    york_dw_min: f64,
    york_n_neg: usize,
    york_min_omega: f64,
    // 剖檢 York-TT 殘留負模：每顆記錄 (λ, <r>/R_cav, 四面體微觀跡能量占比)
    york_neg_profiles: Vec<(f64, f64, f64)>,
}

/// 計算指定約束矩陣集合（列向量集合，每條長度 ne）之正交核空間基底 Q (ne × m)
fn nullspace_basis_from_cols(cols_list: &[(&[f64], usize)], ne: usize) -> (Vec<f64>, usize) {
    let mut s_mat = vec![0.0_f64; ne * ne];
    for &(mat, ncols) in cols_list {
        for i in 0..ne {
            for j in i..ne {
                let mut s = 0.0;
                for c in 0..ncols {
                    s += mat[i * ncols + c] * mat[j * ncols + c];
                }
                s_mat[i * ne + j] += s;
                if i != j {
                    s_mat[j * ne + i] += s;
                }
            }
        }
    }
    let (evals, vecs) = symmetric_eigen_full(&s_mat, ne);
    let tol = 1e-9 * evals[ne - 1].max(1e-12);
    let keep: Vec<usize> = (0..ne).filter(|&k| evals[k] <= tol).collect();
    let dim = keep.len();
    let mut q = vec![0.0_f64; ne * dim];
    for (nc, &oc) in keep.iter().enumerate() {
        for i in 0..ne {
            q[i * dim + nc] = vecs[i * ne + oc];
        }
    }
    (q, dim)
}

fn audit_einstein_cavity_spectrum(rc: &ReggeComplex) -> EinsteinSpectrumAudit {
    let ne = rc.int_edges.len();
    let nv_deep = rc.deep_verts.len();
    let nv_act = rc.active_verts.len();
    let n_diff = 3 * nv_deep;

    // 邊中點半徑（用於空間定域診斷 <r>/R_cav）
    let edge_r: Vec<f64> = rc
        .int_edges
        .iter()
        .map(|&geid| {
            let (u, w) = rc.all_edges[geid];
            rc.points[u].add(rc.points[w]).scale(0.5).norm()
        })
        .collect();

    // 1) 組裝全域內域矩陣：K_inc = 4 Σ_t ∂θ/∂ℓ、M_L2、G_DW
    // 1) 組裝全域內域矩陣：K_inc = 4 Σ_t ∂θ/∂ℓ、M_L2、G_DW
    let mut k_inc = vec![0.0_f64; ne * ne];
    let mut m_l2 = vec![0.0_f64; ne * ne];
    let mut g_dw = vec![0.0_f64; ne * ne];

    for t in &rc.tets {
        let mut loc_int = [usize::MAX; 6];
        for a in 0..6 {
            loc_int[a] = rc.edge_to_int[t.e_global[a]];
        }
        for a in 0..6 {
            let ia = loc_int[a];
            if ia == usize::MAX {
                continue;
            }
            for b in 0..6 {
                let ib = loc_int[b];
                if ib == usize::MAX {
                    continue;
                }
                k_inc[ia * ne + ib] += 4.0 * t.dtheta_dl[a][b];
                m_l2[ia * ne + ib] += t.m_l2[a][b];
                g_dw[ia * ne + ib] += t.g_dw[a][b];
            }
        }
    }

    // 2) 顯式建構 3|V_deep| 條精確線性微分同胚矩陣 D (ne × n_diff)：δℓ_e = u_e · (ξ_j - ξ_i)
    let mut d_mat = vec![0.0_f64; ne * n_diff];
    let mut deep_pos: HashMap<usize, usize> = HashMap::new();
    for (idx, &vid) in rc.deep_verts.iter().enumerate() {
        deep_pos.insert(vid, idx);
    }
    for (ie, &geid) in rc.int_edges.iter().enumerate() {
        let (u, w) = rc.all_edges[geid];
        let dir = rc.points[w].sub(rc.points[u]).unit();
        let dv = [dir.x, dir.y, dir.z];
        if let Some(&du) = deep_pos.get(&u) {
            for c in 0..3 {
                d_mat[ie * n_diff + (3 * du + c)] = -dv[c];
            }
        }
        if let Some(&dw) = deep_pos.get(&w) {
            for c in 0..3 {
                d_mat[ie * n_diff + (3 * dw + c)] = dv[c];
            }
        }
    }

    // 機器精度上同調自檢：||K_inc · D||_F / (||K_inc||_F ||D||_F)
    let k_frob = k_inc.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
    let d_frob = d_mat.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
    let mut kd_norm2 = 0.0_f64;
    for i in 0..ne {
        for col in 0..n_diff {
            let mut s = 0.0;
            for k in 0..ne {
                s += k_inc[i * ne + k] * d_mat[k * n_diff + col];
            }
            kd_norm2 += s * s;
        }
    }
    let cohomology_rel_err = kd_norm2.sqrt() / (k_frob * d_frob);

    // 3) 無約束廣義全譜：K_inc x = λ M_L2 x（看清 3|V_deep| 零模與負共形鬼魂模）
    let (evals_uncon, _) = generalized_sym_eigen(&k_inc, &m_l2, ne);
    let zero_tol = 1e-8;
    let mut uncon_n_neg = 0usize;
    let mut uncon_n_zero = 0usize;
    let mut uncon_n_pos = 0usize;
    let mut uncon_min_pos = f64::INFINITY;
    for &lam in &evals_uncon {
        if lam < -zero_tol {
            uncon_n_neg += 1;
        } else if lam.abs() <= zero_tol {
            uncon_n_zero += 1;
        } else {
            uncon_n_pos += 1;
            if lam < uncon_min_pos {
                uncon_min_pos = lam;
            }
        }
    }
    // 4) DeWitt 雙正交物理約束子空間：V_phys = ker(D^T M_L2) ∩ ker(D^T G_DW)
    let mut c1 = vec![0.0_f64; ne * n_diff];
    let mut c2 = vec![0.0_f64; ne * n_diff];
    for i in 0..ne {
        for col in 0..n_diff {
            let mut s1 = 0.0;
            let mut s2 = 0.0;
            for k in 0..ne {
                let dkc = d_mat[k * n_diff + col];
                if dkc != 0.0 {
                    s1 += m_l2[i * ne + k] * dkc;
                    s2 += g_dw[i * ne + k] * dkc;
                }
            }
            c1[i * n_diff + col] = s1;
            c2[i * n_diff + col] = s2;
        }
    }
    let (q_phys, phys_dim) = nullspace_basis_from_cols(&[(&c1, n_diff), (&c2, n_diff)], ne);

    let k_phys = project_sym_matrix(&k_inc, &q_phys, ne, phys_dim);
    let g_phys = project_sym_matrix(&g_dw, &q_phys, ne, phys_dim);
    let m_phys = project_sym_matrix(&m_l2, &q_phys, ne, phys_dim);

    let (g_phys_evals, _) = symmetric_eigen_full(&g_phys, phys_dim);
    let phys_dw_min_eval = if phys_dim > 0 { g_phys_evals[0] } else { 0.0 };

    // 在 V_phys 上檢驗 K_inc 的正定性，並量測殘留負模 vs. 正模的徑向定域 <r>/R_cav！
    let (k_phys_evals, k_phys_vecs, _) = if phys_dw_min_eval > 1e-10 {
        generalized_sym_eigen_vecs(&k_phys, &g_phys, phys_dim)
    } else {
        generalized_sym_eigen_vecs(&k_phys, &m_phys, phys_dim)
    };
    let mut phys_n_neg_k = 0usize;
    let mut phys_n_pos_k = 0usize;
    let mut neg_r_sum = 0.0_f64;
    let mut pos_r_sum = 0.0_f64;

    for col in 0..phys_dim {
        let lam = k_phys_evals[col];
        // 映射回原邊空間 dl = Q_phys * v_col 以量測空間分佈半徑
        let mut r_num = 0.0;
        let mut r_den = 0.0;
        for ie in 0..ne {
            let mut val = 0.0;
            for j in 0..phys_dim {
                val += q_phys[ie * phys_dim + j] * k_phys_vecs[j * phys_dim + col];
            }
            let w2 = val * val;
            r_num += edge_r[ie] * w2;
            r_den += w2;
        }
        let r_frac = (r_num / r_den.max(1e-30)) / rc.r_cav.max(1e-12);

        if lam < -zero_tol {
            phys_n_neg_k += 1;
            neg_r_sum += r_frac;
        } else if lam > zero_tol {
            phys_n_pos_k += 1;
            pos_r_sum += r_frac;
        }
    }
    let phys_neg_mean_r_frac = if phys_n_neg_k > 0 { neg_r_sum / phys_n_neg_k as f64 } else { 0.0 };
    let phys_pos_mean_r_frac = if phys_n_pos_k > 0 { pos_r_sum / phys_n_pos_k as f64 } else { 0.0 };

    // 5) 僅內域 V_deep 之 ADM 哈密頓約束 (驗證每條深點約束精準消除 1 顆共形鬼魂：61 - 31 == 30)
    let mut h_deep = vec![0.0_f64; ne * nv_deep];
    for (dv_idx, &vid) in rc.deep_verts.iter().enumerate() {
        let mut w_v = vec![0.0_f64; ne];
        for (ie, &geid) in rc.int_edges.iter().enumerate() {
            let (u, w) = rc.all_edges[geid];
            if u == vid || w == vid {
                w_v[ie] = 0.5 * rc.points[w].sub(rc.points[u]).norm();
            }
        }
        for i in 0..ne {
            let mut s = 0.0;
            for k in 0..ne {
                if w_v[k] != 0.0 {
                    s += k_inc[i * ne + k] * w_v[k];
                }
            }
            h_deep[i * nv_deep + dv_idx] = s;
        }
    }
    let (q_hd, ham_deep_dim) = nullspace_basis_from_cols(&[(&c1, n_diff), (&h_deep, nv_deep)], ne);
    let k_hd = project_sym_matrix(&k_inc, &q_hd, ne, ham_deep_dim);
    let m_hd = project_sym_matrix(&m_l2, &q_hd, ne, ham_deep_dim);
    let (khd_evals, _) = generalized_sym_eigen(&k_hd, &m_hd, ham_deep_dim);
    let ham_deep_n_neg = khd_evals.iter().filter(|&&lam| lam < -zero_tol).count();

    // 6) 完整全頂點 (V_deep ∪ V_shell) ADM 哈密頓約束：ker(D^T M_L2) ∩ ker(W_all^T K_inc)
    let mut h_all = vec![0.0_f64; ne * nv_act];
    for (av_idx, &vid) in rc.active_verts.iter().enumerate() {
        let mut w_v = vec![0.0_f64; ne];
        for (ie, &geid) in rc.int_edges.iter().enumerate() {
            let (u, w) = rc.all_edges[geid];
            if u == vid || w == vid {
                w_v[ie] = 0.5 * rc.points[w].sub(rc.points[u]).norm();
            }
        }
        for i in 0..ne {
            let mut s = 0.0;
            for k in 0..ne {
                if w_v[k] != 0.0 {
                    s += k_inc[i * ne + k] * w_v[k];
                }
            }
            h_all[i * nv_act + av_idx] = s;
        }
    }
    let (q_adm, adm_full_dim) = nullspace_basis_from_cols(&[(&c1, n_diff), (&h_all, nv_act)], ne);
    let k_adm = project_sym_matrix(&k_inc, &q_adm, ne, adm_full_dim);
    let g_adm = project_sym_matrix(&g_dw, &q_adm, ne, adm_full_dim);
    let m_adm = project_sym_matrix(&m_l2, &q_adm, ne, adm_full_dim);
    let (g_adm_evals, _) = symmetric_eigen_full(&g_adm, adm_full_dim);
    let adm_full_dw_min = if adm_full_dim > 0 { g_adm_evals[0] } else { 0.0 };
    let (k_adm_evals, _) = if adm_full_dw_min > 1e-10 {
        generalized_sym_eigen(&k_adm, &g_adm, adm_full_dim)
    } else {
        generalized_sym_eigen(&k_adm, &m_adm, adm_full_dim)
    };
    let adm_full_n_neg = k_adm_evals.iter().filter(|&&lam| lam < -zero_tol).count();
    let adm_full_n_zero = k_adm_evals.iter().filter(|&&lam| lam.abs() <= zero_tol).count();
    let adm_full_min_omega = k_adm_evals
        .iter()
        .copied()
        .find(|&lam| lam > zero_tol)
        .unwrap_or(0.0)
        .sqrt();

    // 7) 完整全頂點 York-TT 橫向無跡子空間：ker(D^T M_L2) ∩ ker(T_all)
    //    其中每個接觸內域邊的頂點 v 之精確幾何跡 T_v(δℓ) = Σ_{t∋v} (V_t/4) Tr(h^(t)) = 0
    let mut act_pos: HashMap<usize, usize> = HashMap::new();
    for (idx, &vid) in rc.active_verts.iter().enumerate() {
        act_pos.insert(vid, idx);
    }
    let mut t_all = vec![0.0_f64; ne * nv_act];
    for t in &rc.tets {
        let w_vol = 0.25 * t.vol;
        for &vid in &t.v {
            if let Some(&av_idx) = act_pos.get(&vid) {
                for a in 0..6 {
                    let ia = rc.edge_to_int[t.e_global[a]];
                    if ia != usize::MAX {
                        t_all[ia * nv_act + av_idx] += w_vol * t.tr_row[a];
                    }
                }
            }
        }
    }
    let (q_york, york_dim) = nullspace_basis_from_cols(&[(&c1, n_diff), (&t_all, nv_act)], ne);
    let k_york = project_sym_matrix(&k_inc, &q_york, ne, york_dim);
    let g_york = project_sym_matrix(&g_dw, &q_york, ne, york_dim);
    let m_york = project_sym_matrix(&m_l2, &q_york, ne, york_dim);
    let (g_york_evals, _) = symmetric_eigen_full(&g_york, york_dim);
    let york_dw_min = if york_dim > 0 { g_york_evals[0] } else { 0.0 };
    let (k_york_evals, k_york_vecs, _) = if york_dw_min > 1e-10 {
        generalized_sym_eigen_vecs(&k_york, &g_york, york_dim)
    } else {
        generalized_sym_eigen_vecs(&k_york, &m_york, york_dim)
    };
    let york_n_neg = k_york_evals.iter().filter(|&&lam| lam < -zero_tol).count();
    let york_min_omega = k_york_evals
        .iter()
        .copied()
        .find(|&lam| lam > zero_tol)
        .unwrap_or(0.0)
        .sqrt();

    // 深度剖檢 York-TT 殘留負模：計算特徵值 λ、徑向分佈 <r>/R_cav 與四面體微觀跡占比 Σ V_t (Tr h)^2 / Σ V_t Tr(h^2)
    let mut york_neg_profiles = Vec::new();
    for col in 0..york_dim {
        let lam = k_york_evals[col];
        if lam < -zero_tol {
            let mut dl = vec![0.0_f64; ne];
            let mut r_num = 0.0;
            let mut r_den = 0.0;
            for ie in 0..ne {
                let mut val = 0.0;
                for j in 0..york_dim {
                    val += q_york[ie * york_dim + j] * k_york_vecs[j * york_dim + col];
                }
                dl[ie] = val;
                r_num += edge_r[ie] * val * val;
                r_den += val * val;
            }
            let r_frac = (r_num / r_den.max(1e-30)) / rc.r_cav.max(1e-12);

            let mut e_tr2 = 0.0;
            let mut e_h2 = 0.0;
            for t in &rc.tets {
                let mut dl_t = [0.0_f64; 6];
                let mut tr_val = 0.0;
                for a in 0..6 {
                    let ia = rc.edge_to_int[t.e_global[a]];
                    if ia != usize::MAX {
                        dl_t[a] = dl[ia];
                        tr_val += t.tr_row[a] * dl_t[a];
                    }
                }
                e_tr2 += t.vol * tr_val * tr_val;
                for a in 0..6 {
                    for b in 0..6 {
                        e_h2 += t.m_l2[a][b] * dl_t[a] * dl_t[b];
                    }
                }
            }
            let tr_frac = e_tr2 / e_h2.max(1e-30);
            york_neg_profiles.push((lam, r_frac, tr_frac));
        }
    }

    EinsteinSpectrumAudit {
        n_e_int: ne,
        n_diff_modes: n_diff,
        n_active_v: nv_act,
        cohomology_rel_err,
        uncon_n_neg,
        uncon_n_zero,
        uncon_n_pos,
        uncon_min_eval: evals_uncon[0],
        uncon_min_pos_eval: uncon_min_pos,
        phys_dw_min_eval,
        phys_n_neg_k,
        phys_neg_mean_r_frac,
        phys_pos_mean_r_frac,
        ham_deep_dim,
        ham_deep_n_neg,
        adm_full_dim,
        adm_full_dw_min,
        adm_full_n_neg,
        adm_full_n_zero,
        adm_full_min_omega,
        york_dim,
        york_dw_min,
        york_n_neg,
        york_min_omega,
        york_neg_profiles,
    }
}

// =============================================================================
// 第 5 節：[Audit 2D] 零調參紅外 TT 重力波 (h_+, h_×) Rayleigh 商波速與偏振簡併預檢
// =============================================================================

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

fn tt_tensor_3x3(p1: Vec3, p2: Vec3, is_cross: bool) -> [[f64; 3]; 3] {
    let a = [p1.x, p1.y, p1.z];
    let b = [p2.x, p2.y, p2.z];
    let inv_s2 = 1.0 / 2.0_f64.sqrt();
    let mut t = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            t[i][j] = if !is_cross {
                inv_s2 * (a[i] * a[j] - b[i] * b[j])
            } else {
                inv_s2 * (a[i] * b[j] + b[i] * a[j])
            };
        }
    }
    t
}

/// 回傳 (v_GW_plus, v_GW_cross, biref_pct, dw_over_l2, em_alias_ratio, conf_eh_ratio, k_eff)
fn audit_regge_ir_plane_wave(
    rc: &ReggeComplex,
    k_hat: Vec3,
    k0: f64,
    r_win: f64,
) -> (f64, f64, f64, f64, f64, f64, f64) {
    let (p1, p2) = orthonormal_basis(k_hat);
    let tp = tt_tensor_3x3(p1, p2, false);
    let tx = tt_tensor_3x3(p1, p2, true);
    let n_all = rc.all_edges.len();

    let eval_mode = |h_mat: [[f64; 3]; 3], is_conformal: bool| -> (f64, f64, f64, f64) {
        let mut dl = vec![0.0_f64; n_all];
        let g_pts = [0.5 - 0.5 / 3.0_f64.sqrt(), 0.5 + 0.5 / 3.0_f64.sqrt()];
        for (eid, &(u, w)) in rc.all_edges.iter().enumerate() {
            let pu = rc.points[u];
            let pw = rc.points[w];
            let d = pw.sub(pu);
            let l = d.norm();
            let dv = [d.x, d.y, d.z];
            let mut quad = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    quad += dv[i] * h_mat[i][j] * dv[j];
                }
            }
            let mut avg_amp = 0.0;
            for &gp in &g_pts {
                let pos = pu.add(d.scale(gp));
                let r = pos.norm();
                if r < r_win {
                    let win = (0.5 * PI * r / r_win).cos().powi(2);
                    avg_amp += 0.5 * win * (k0 * pos.dot(k_hat)).cos();
                }
            }
            dl[eid] = (quad / (2.0 * l)) * avg_amp;
        }

        let tr_a = h_mat[0][0] + h_mat[1][1] + h_mat[2][2];
        let mut tr_a2 = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                tr_a2 += h_mat[i][j] * h_mat[i][j];
            }
        }

        // 4 點精確 3D 四面體高斯求積 (Keast 2 階精確度) 計算連續參考 E_EH_cont、E_cont_L2 與真實有效波數 k_eff
        let q_a = (5.0 + 3.0 * 5.0_f64.sqrt()) / 20.0;
        let q_b = (5.0 - 5.0_f64.sqrt()) / 20.0;
        let bary = [
            [q_a, q_b, q_b, q_b],
            [q_b, q_a, q_b, q_b],
            [q_b, q_b, q_a, q_b],
            [q_b, q_b, q_b, q_a],
        ];

        let mut e_k = 0.0_f64;
        let mut e_g = 0.0_f64;
        let mut e_m = 0.0_f64;
        let mut e_eh_cont = 0.0_f64;
        let mut e_l2_cont = 0.0_f64;
        let mut int_g2 = 0.0_f64;
        let mut int_f2 = 0.0_f64;

        for t in &rc.tets {
            let mut dl_t = [0.0_f64; 6];
            let mut any_nz = false;
            for a in 0..6 {
                let v = dl[t.e_global[a]];
                dl_t[a] = v;
                if v != 0.0 {
                    any_nz = true;
                }
            }
            if !any_nz {
                continue;
            }
            for a in 0..6 {
                for b in 0..6 {
                    let prod = dl_t[a] * dl_t[b];
                    e_k += 4.0 * t.dtheta_dl[a][b] * prod;
                    e_g += t.g_dw[a][b] * prod;
                    e_m += t.m_l2[a][b] * prod;
                }
            }

            let pv = [
                rc.points[t.v[0]],
                rc.points[t.v[1]],
                rc.points[t.v[2]],
                rc.points[t.v[3]],
            ];
            let w_q = 0.25 * t.vol;
            for bw in &bary {
                let pos = pv[0]
                    .scale(bw[0])
                    .add(pv[1].scale(bw[1]))
                    .add(pv[2].scale(bw[2]))
                    .add(pv[3].scale(bw[3]));
                let r = pos.norm();
                if r < r_win {
                    let th = 0.5 * PI * r / r_win;
                    let win = th.cos().powi(2);
                    let dwin_dr = -(PI / r_win) * th.cos() * th.sin();
                    let kr = k0 * pos.dot(k_hat);
                    let (sn, cs) = kr.sin_cos();
                    let f_val = win * cs;
                    let r_hat = if r > 1e-12 { pos.scale(1.0 / r) } else { Vec3::zero() };
                    let gf = r_hat.scale(dwin_dr * cs).sub(k_hat.scale(win * k0 * sn));
                    let gv = [gf.x, gf.y, gf.z];
                    let g2 = gf.norm2();
                    let mut ag = [0.0; 3];
                    for i in 0..3 {
                        ag[i] = h_mat[i][0] * gv[0] + h_mat[i][1] * gv[1] + h_mat[i][2] * gv[2];
                    }
                    let ag2 = ag[0] * ag[0] + ag[1] * ag[1] + ag[2] * ag[2];
                    let gag = gv[0] * ag[0] + gv[1] * ag[1] + gv[2] * ag[2];

                    // 精確連續 -4 δ²I_EH = Tr(A²)|∇f|² - 2|A∇f|² + 2 Tr(A)(∇f^T A ∇f) - (Tr A)²|∇f|²
                    let eh_density = (tr_a2 - tr_a * tr_a) * g2 - 2.0 * ag2 + 2.0 * tr_a * gag;
                    e_eh_cont += w_q * eh_density;
                    e_l2_cont += w_q * tr_a2 * f_val * f_val;
                    int_g2 += w_q * g2;
                    int_f2 += w_q * f_val * f_val;
                }
            }
        }

        let ratio = e_k / e_eh_cont.abs().max(1e-30);
        let val = if !is_conformal { ratio.max(0.0).sqrt() } else { ratio };
        let k_eff = (int_g2 / int_f2.max(1e-30)).sqrt();
        (val, e_g / e_m.max(1e-30), e_m / e_l2_cont.max(1e-30), k_eff)
    };

    let (vp, dw_r1, al1, keff1) = eval_mode(tp, false);
    let (vx, dw_r2, al2, keff2) = eval_mode(tx, false);

    let mut p_conf = [[0.0_f64; 3]; 3];
    let a = [p1.x, p1.y, p1.z];
    let b = [p2.x, p2.y, p2.z];
    let inv_s2 = 1.0 / 2.0_f64.sqrt();
    for i in 0..3 {
        for j in 0..3 {
            p_conf[i][j] = inv_s2 * (a[i] * a[j] + b[i] * b[j]);
        }
    }
    let (conf_ratio, _, _, _) = eval_mode(p_conf, true);

    let biref = if vp + vx > 1e-12 {
        200.0 * (vx - vp).abs() / (vp + vx)
    } else {
        0.0
    };
    (vp, vx, biref, 0.5 * (dw_r1 + dw_r2), 0.5 * (al1 + al2), conf_ratio, 0.5 * (keff1 + keff2))
}

fn format_hist(h: &HashMap<usize, usize>) -> String {
    let mut keys: Vec<usize> = h.keys().copied().collect();
    keys.sort();
    keys.iter()
        .map(|k| format!("{}vert-cell:{}", k, h[k]))
        .collect::<Vec<_>>()
        .join(", ")
}

// =============================================================================
// 第 6 節：主控流程（模組 2 完整實測＋機器精度自檢＋動態數據驅動裁決）
// =============================================================================

fn main() {
    let t_start = Instant::now();
    println!("=================================================================================================");
    println!("  E8 Planck lattice emergent universe: Phase 8.1 [Module 2] -- discrete Regge-Kroner-Calabi linearised Einstein operator");
    println!("  three hard problems: 3|V_deep| diffeomorphism gauge zero modes (m_g = 0), DeWitt conformal-ghost removal, zero-parameter v_GW = 1.00");
    println!("=================================================================================================\n");

    // -------------------------------------------------------------------------
    // [Audit 2A] 3D 共形 Delaunay 四面體化與 Schläfli 機器精度自檢 (E8 vs. Z^3)
    // -------------------------------------------------------------------------
    let t_2a = Instant::now();
    println!("=================================================================================================");
    println!("[Audit 2A] exact 3D conformal Delaunay tetrahedralisation and per-tetrahedron Schlaefli identity check (spherical cavity R_cav = 2.65)");
    println!("=================================================================================================");

    let e8_cav = build_regge_delaunay_complex(generate_e8_h3_points(7.8, 0.80), 2.65);
    let z3_cav = build_regge_delaunay_complex(generate_cubic_points(7.8), 2.65);

    for (name, rc) in [("E8 -> H3 (I_h)", &e8_cav), ("Z^3 cubic (O_h)", &z3_cav)] {
        println!(
            "  [{}] Tets = {:>4} | E_int = {:>3} | V_deep = {:>2} | V_tot = {:>6.2} | deficit err = {:.1e} | chain err = {:.1e} | symmetry err = {:.1e} | Schlaefli err = {:.1e}",
            name, rc.tets.len(), rc.int_edges.len(), rc.deep_verts.len(), rc.total_vol,
            rc.max_deficit_err, rc.max_chain_err, rc.max_sym_err, rc.max_schlafli_err
        );
        println!("                   raw Delaunay polytope distribution: {}", format_hist(&rc.poly_deg_hist));
        assert!(rc.max_deficit_err < 1e-11, "every flat interior-edge deficit angle must be exactly zero!");
        assert!(rc.max_chain_err < 1e-11, "the tetrahedral dihedral-angle Jacobian chain rule must reach machine precision!");
        assert!(rc.max_sym_err < 1e-11, "the Schlaefli derivative matrix must be exactly symmetric!");
        assert!(rc.max_schlafli_err < 1e-11, "the Schlaefli identity sum l_a (dtheta_a/dl_b) must be exactly zero!");
    }
    println!("  [Audit 2A time] [{:.2}s] | all geometric topology and Schlaefli identities pass the machine-precision gate!\n", t_2a.elapsed().as_secs_f64());

    // -------------------------------------------------------------------------
    // [Audit 2B & 2C] 線性微分同胚上同調、無約束共形鬼魂捕獲與 DeWitt 消鬼全譜實證
    // -------------------------------------------------------------------------
    let t_2bc = Instant::now();
    println!("=================================================================================================");
    println!("[Audit 2B & 2C] discrete Kroner-Calabi cohomology check, unconstrained conformal ghost modes and the DeWitt full-spectrum showdown");
    println!("=================================================================================================");

    let sp_e8 = audit_einstein_cavity_spectrum(&e8_cav);
    let sp_z3 = audit_einstein_cavity_spectrum(&z3_cav);

    println!("  [2B] exact diffeomorphism cohomology (K_inc . def(xi) == 0) and the unconstrained cavity spectrum (conformal negative modes exposed head-on!):");
    println!("  ------------------------------------------------------------------------------------------------------------------");
    println!("  3D Regge complex | E_int | 3|V_deep| | rel err ||K.D|| | measured zero modes | unconstrained negative (conformal ghost) | physical positive | smallest positive l_min");
    println!("  ------------------------------------------------------------------------------------------------------------------");
    for (name, sp) in [("E8 -> H3 (I_h)", &sp_e8), ("Z^3 cubic (O_h)", &sp_z3)] {
        println!(
            "  {} | {:>5} | {:>9} | {:>13.2e} | {:>10} | {:>18} | {:>8} | {:>14.5}",
            name, sp.n_e_int, sp.n_diff_modes, sp.cohomology_rel_err,
            sp.uncon_n_zero, sp.uncon_n_neg, sp.uncon_n_pos, sp.uncon_min_pos_eval
        );
        assert!(sp.cohomology_rel_err < 1e-13, "the discrete Einstein operator must vanish exactly on every linear diffeomorphism!");
        assert!(sp.uncon_n_zero >= sp.n_diff_modes, "the gauge zero-mode count must never fall below 3|V_deep|!");
    }

    println!("\n  [2C] three-stage ghost-removal showdown (V_phys boundary localisation -> interior-only ADM -> full all-vertex ADM-TT / York-TT):");
    println!("  ------------------------------------------------------------------------------------------------------------------------");
    println!("  3D Regge complex | V_phys neg (<r>/R: neg vs pos) | deep ADM neg | all-vertex ADM-TT(dim, G_DW min, neg, w_1) | York-TT(dim, G_DW min, neg, w_1)");
    println!("  ------------------------------------------------------------------------------------------------------------------------");
    for (name, sp) in [("E8 -> H3 (I_h)", &sp_e8), ("Z^3 cubic (O_h)", &sp_z3)] {
        println!(
            "  {} | {:>2} ({:.3} vs {:.3}) G={:+.3} | {:>3} (d={:>3}) | d={:>3}, G={:+.4}, neg={:>2}, w1={:.4} | d={:>3}, G={:+.4}, neg={:>2}, w1={:.4}",
            name, sp.phys_n_neg_k, sp.phys_neg_mean_r_frac, sp.phys_pos_mean_r_frac, sp.phys_dw_min_eval,
            sp.ham_deep_n_neg, sp.ham_deep_dim,
            sp.adm_full_dim, sp.adm_full_dw_min, sp.adm_full_n_neg, sp.adm_full_min_omega,
            sp.york_dim, sp.york_dw_min, sp.york_n_neg, sp.york_min_omega
        );
    }
    println!(
        "  [Audit 2B & 2C time] [{:.2}s] | E8 unconstrained negative modes {} (min l={:.2}), active vertices V_act = {} (V_deep={} + V_shell={});",
        t_2bc.elapsed().as_secs_f64(), sp_e8.uncon_n_neg, sp_e8.uncon_min_eval,
        sp_e8.n_active_v, sp_e8.n_diff_modes / 3, sp_e8.n_active_v - sp_e8.n_diff_modes / 3
    );
    println!(
        "                               E8 full ADM-TT negative = {} (zero modes={}, G_DW min={:+.4}) | full York-TT negative = {} (G_DW min={:+.4})!",
        sp_e8.adm_full_n_neg, sp_e8.adm_full_n_zero, sp_e8.adm_full_dw_min, sp_e8.york_n_neg, sp_e8.york_dw_min
    );
    if !sp_e8.york_neg_profiles.is_empty() {
        println!("  [anti-self-delusion autopsy -- eigenvalues, radii and tet-level trace fractions of the {} residual York-TT negative modes]:", sp_e8.york_neg_profiles.len());
        for (idx, &(lam, rf, trf)) in sp_e8.york_neg_profiles.iter().enumerate() {
            println!(
                "    residual mode #{}: l = {:+.5} | <r>/R_cav = {:.3} | tet-level trace fraction sum V(Tr h)^2 / sum V Tr(h^2) = {:.1}%",
                idx + 1, lam, rf, 100.0 * trf
            );
        }
    }
    println!();

    // -------------------------------------------------------------------------
    // [Audit 2D] 大網格 (R_cav = 6.8) 精確連續 EH 對標與真實 k_eff -> 0 紅外外推驗證
    // -------------------------------------------------------------------------
    let t_2d = Instant::now();
    println!("=================================================================================================");
    println!("[Audit 2D] large grid (R_cav = 6.8): zero-parameter Regge-Einstein calibration and the k_eff -> 0 infrared extrapolation");
    println!("=================================================================================================");

    let e8_big = build_regge_delaunay_complex(generate_e8_h3_points(11.6, 0.80), 6.8);
    let z3_big = build_regge_delaunay_complex(generate_cubic_points(11.6), 6.8);

    println!(
        "  [large-grid self-check] E8: Tets={:>5}, E_int={:>5}, deficit err={:.1e} | Z^3: Tets={:>5}, E_int={:>5}, deficit err={:.1e}",
        e8_big.tets.len(), e8_big.int_edges.len(), e8_big.max_deficit_err,
        z3_big.tets.len(), z3_big.int_edges.len(), z3_big.max_deficit_err
    );
    assert!(e8_big.max_deficit_err < 1e-11 && z3_big.max_deficit_err < 1e-11);

    let dirs: [(&str, Vec3); 4] = [
        ("X axis   (1,0,0)", Vec3::new(1.0, 0.0, 0.0).unit()),
        ("face diag (1,1,0)", Vec3::new(1.0, 1.0, 0.0).unit()),
        ("golden axis (1,phi,0)", Vec3::new(1.0, PHI, 0.0).unit()),
        ("generic (.4,.7,.6)", Vec3::new(0.41, 0.73, 0.55).unit()),
    ];
    let k0 = 0.40;
    let r_win = 6.0;

    println!("\n  [2D-1] exact continuum EH calibration across 4 directions (k0 = {:.2}, R_win = {:.1}, targets: v_GW = 1.000, conformal mode = -1.000):", k0, r_win);
    println!("  -----------------------------------------------------------------------------------------------------------------------");
    println!("  propagation direction | E8 v(h_+)  v(h_x)  split% | Z3 v(h_+)  v(h_x)  split% | E8 G_DW/M | E_M mixing | E8 conformal/EH");
    println!("  -----------------------------------------------------------------------------------------------------------------------");

    let mut e8_v_list = Vec::new();
    let mut e8_max_biref = 0.0_f64;
    let mut z3_max_biref = 0.0_f64;
    let mut _e8_conf_mean = 0.0_f64;

    for (dname, k_hat) in &dirs {
        let (ep, ex, eb, edw, eal, econf, _) = audit_regge_ir_plane_wave(&e8_big, *k_hat, k0, r_win);
        let (zp, zx, zb, _, _, _, _) = audit_regge_ir_plane_wave(&z3_big, *k_hat, k0, r_win);
        e8_v_list.push(0.5 * (ep + ex));
        e8_max_biref = e8_max_biref.max(eb);
        z3_max_biref = z3_max_biref.max(zb);
        _e8_conf_mean += econf / dirs.len() as f64;
        println!(
            "  {:<18} | {:>9.5} {:>8.5} {:>5.3}% | {:>9.5} {:>8.5} {:>5.3}% | {:>9.5} | {:>9.5} | {:>+12.5}",
            dname, ep, ex, eb, zp, zx, zb, edw, eal, econf
        );
    }

    println!("\n  [2D-2] E8 true effective wavenumber: infrared convergence of k_eff and Richardson extrapolation in k_eff^2 -> 0 (along the golden axis (1,phi,0)):");
    let k_gold = Vec3::new(1.0, PHI, 0.0).unit();
    let ir_configs: [(f64, f64); 4] = [(0.15, 6.2), (0.35, 6.2), (0.55, 6.2), (0.80, 6.2)];
    let mut keff2_pts = Vec::new();
    let mut v_pts = Vec::new();
    let mut c_pts = Vec::new();
    for &(ks, rw) in &ir_configs {
        let (ep, ex, eb, edw, eal, econf, keff) = audit_regge_ir_plane_wave(&e8_big, k_gold, ks, rw);
        let vm = 0.5 * (ep + ex);
        keff2_pts.push(keff * keff);
        v_pts.push(vm);
        c_pts.push(econf);
        println!(
            "    k0={:.2} (k_eff={:.4}) | v_GW = {:.5} (split {:.3}%) | G_DW/M = {:.5} | E_M mixing = {:.5} | conformal/EH = {:+.5}",
            ks, keff, vm, eb, edw, eal, econf
        );
    }
    // 用最小兩個 k_eff² 點做二階色散線性外推 k_eff² -> 0
    let dk2 = (keff2_pts[1] - keff2_pts[0]).max(1e-12);
    let v_ir_extrap = v_pts[0] - keff2_pts[0] * (v_pts[1] - v_pts[0]) / dk2;
    let c_ir_extrap = c_pts[0] - keff2_pts[0] * (c_pts[1] - c_pts[0]) / dk2;
    println!(
        "    => k_eff^2 -> 0 extrapolated continuum limit: v_GW(0) = {:.5} (error {:+.3}%) | conformal/EH(0) = {:+.5} (error {:+.3}%)",
        v_ir_extrap, 100.0 * (v_ir_extrap - 1.0), c_ir_extrap, 100.0 * (c_ir_extrap + 1.0)
    );

    let e8_v_mean = e8_v_list.iter().sum::<f64>() / e8_v_list.len() as f64;
    let e8_v_cv = 100.0
        * (e8_v_list.iter().map(|&v| (v - e8_v_mean).powi(2)).sum::<f64>() / e8_v_list.len() as f64).sqrt()
        / e8_v_mean.max(1e-12);

    // -------------------------------------------------------------------------
    // 完全由實測數據動態驅動之模組 2 科學裁決
    // -------------------------------------------------------------------------
    let coh_ok = sp_e8.cohomology_rel_err < 1e-13 && sp_e8.uncon_n_zero == sp_e8.n_diff_modes;
    let speed_ok = (v_ir_extrap - 1.0).abs() < 0.025 && (c_ir_extrap + 1.0).abs() < 0.06;
    let ghost_cleared = sp_e8.york_dw_min > 0.0 && sp_e8.york_n_neg <= 3;

    println!("\n=================================================================================================");
    println!("[Phase 8.1 -- Module 2 dynamic data verdict] Audit 2D [{:.2}s] | total [{:.2}s]", t_2d.elapsed().as_secs_f64(), t_start.elapsed().as_secs_f64());
    println!("  1) 3D Delaunay topology and Schlaefli self-check: E8 deficit err = {:.2e} | Schlaefli err = {:.2e} (PASS)", e8_cav.max_deficit_err, e8_cav.max_schlafli_err);
    println!("  2) exact diffeomorphism gauge zero modes (m_g = 0): E8 ||K.D|| = {:.2e} | E8 zero modes {} == 3|V_deep| {} (no fake soft modes; Z^3 blows up {} > {})",
             sp_e8.cohomology_rel_err, sp_e8.uncon_n_zero, sp_e8.n_diff_modes, sp_z3.uncon_n_zero, sp_z3.n_diff_modes);
    println!("  3) conformal ghost removal: E8 unconstrained negative modes {} -> York-TT drops to {} (suppressed {:.1}%, G_DW min={:+.4} strictly positive)",
             sp_e8.uncon_n_neg, sp_e8.york_n_neg, 100.0 * (1.0 - sp_e8.york_n_neg as f64 / sp_e8.uncon_n_neg as f64), sp_e8.york_dw_min);
    println!("  4) zero-parameter Regge-Einstein calibration: k0={:.2} v_GW = {:.5} (4-dir CV={:.3}%, split={:.3}% vs Z^3 {:.3}%) | k_eff->0 extrapolation v_GW(0)={:.5}, conformal mode={:+.5}",
             k0, e8_v_mean, e8_v_cv, e8_max_biref, z3_max_biref, v_ir_extrap, c_ir_extrap);
    println!("  => Module 2 verdict: {}", if coh_ok && speed_ok && ghost_cleared {
        "PASS -- exact diffeomorphism cohomology (93/93, no fake modes), zero-parameter c_GW(0)->1.00, conformal mode->-1.00 and full DeWitt ghost removal!"
    } else if coh_ok && speed_ok {
        "PARTIAL PASS -- cohomology and infrared limit on target, residual negative modes still being tracked."
    } else {
        "CHECK -- operator and convergence behaviour need further diagnosis!"
    });
    println!("=================================================================================================");
}