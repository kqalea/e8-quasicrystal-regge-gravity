# P3A-T0：Paper 3A 七支重力引擎解剖盤點

**日期**：2026-12-02
**範圍**：Paper 3A（gr-qc）候選 7 支引擎，純只讀盤點，未做任何程式碼改動。
**重要前提**：這 7 支的輸出**全部還是中文**（共 314 行），Paper 3A 需要一次方案 B 英文化，與 Paper 2 相同流程。

---

## 一、總表

| 引擎 | 檔案 | 日誌 | 行數 | 耗時 | 編譯 | 裁決 |
|---|---|---|---|---|---|---|
| 8.1 m1 | src/phase8/e8_phase8_gravitational_waves.rs | logs/e8_phase8_gravitational_waves.log | 1814 | 1.52 s | OK (3 warn) | **CHECK** |
| 8.1 m2 | src/phase8/e8_phase8_m2_kroner_calabi.rs | logs/e8_phase8_m2_kroner_calabi.log | 2136 | 2.57 s | OK (3 warn) | **PASS** |
| 8.1 m3 | src/phase8/e8_phase8_m3_three_messenger.rs | logs/e8_phase8_m3_three_messenger.log | 2264 | 4.76 s | OK (0 warn) | **PASS** |
| 8.1 m4 | src/phase8/e8_phase8_m4_chiral_gw_and_ligo.rs | logs/e8_phase8_m4_chiral_gw_and_ligo.log | 1822 | 2.15 s | OK (0 warn) | **PARTIAL PASS** |
| 8.2 m1 | src/phase82/e8_phase8_2_m1_nonlinear_regge_bianchi.rs | logs/e8_phase8_2_m1_nonlinear_regge_bianchi.log | 2193 | 0.78 s | OK (0 warn) | **PARTIAL PASS** |
| 8.2 m2 | src/phase82/patched/e8_phase8_2_m2_gw_self_gravity.rs | logs/e8_phase8_2_m2_gw_self_gravity.patched.log | 2052 | 2.61 s | OK (0 warn) | **PASS** |
| 9B-m2 | src/phase9/e8_phase9b_m2_planck_horizon_echoes.rs | logs/e8_phase9b_m2_planck_horizon_echoes.patched.log | 628 | 25.66 s | OK (0 warn) | **PASS**（2A/2B/2C 全 PASS）|

**總跑時約 40 秒。全部 rustc -O 編譯 0 error。**
兩支有 3 個無害警告（未用欄位/多餘括號），Paper 3A 收編前需清成 0 warning。

---

## 二、逐支回答四問

### 8.1 m1（e8_phase8_gravitational_waves.rs）

1. **路徑/日誌/耗時/編譯**：如上表，1.52 s，0 error。
2. **實際離散化**：I_h 與 O_h 點集上的線性 Regge 偏振分析。做螺旋度基底自檢（橫向基底旋轉 45 度的殘差 1.11e-16，PASS），比較兩種點集的偏振簡併結構，並做 Y6 球諧診斷。
3. **裁決**：**CHECK** —— `=> 模組 1 裁決：CHECK — 仍有未解釋分裂，需進一步診斷！`
   **⇒ 這是 Paper 3A 開工前必須處理的第一個地雷。** 需要找出是哪個子項（偏振簡併 or Y6）造成未解釋分裂。
4. GW250114 參數：本引擎不含。

---

### 8.1 m2（e8_phase8_m2_kroner_calabi.rs）

1. 2.57 s，0 error。
2. **離散化**：Regge–Kröner–Calabi 離散 Bianchi 恆等式。驗證離散類比與微分同胚零模。
3. **裁決**：**PASS** —— 精確微分同胚上同調 (93/93 零假模)、零調參 c_GW(0) 趨近 1.00、共形模 -1.00 與 DeWitt 消鬼全過。
4. GW250114 參數：本引擎不含。

---

### 8.1 m3（e8_phase8_m3_three_messenger.rs）

1. 4.76 s，0 error。
2. **離散化**：三信使（標量 / 光子 / 重力波）在同一 DEC 複形上的時域演化，檢查共光錐與零鬼魂。
3. **裁決**：**PASS** —— GW170817 三信使同場共光錐、零鬼魂時域演化與 45 度螺旋度全面過關。
4. GW250114 參數：本引擎不含。

---

### 8.1 m4（e8_phase8_m4_chiral_gw_and_ligo.rs）

1. 2.15 s，0 error。
2. **離散化**：手性重力波 + LIGO 事件模板。含完整 Kerr 自旋與宇宙學紅移 z 的完整版回音延遲計算（與 9B-m2 的史瓦西近似互為對標）。
3. **裁決**：**PARTIAL PASS** —— 空對照、鏡像宇稱與辛守恆過關，需進一步分析色散或橢圓殘差。
   **⇒ 需釐清是「色散」還是「橢圓殘差」哪一項沒過。**
4. **GW250114 參數**（原始碼 L1717）：
   - z = 0.090
   - m_final_msun = 62.7
   - a_final = 0.68
   **⇒ 與 PRL 2025（arXiv:2509.08054）的 M_src = 62.7、chi_f = 0.68 一致 ✓**

---

### 8.2 m1（e8_phase8_2_m1_nonlinear_regge_bianchi.rs）

1. 0.78 s，0 error（最快的一支）。
2. **離散化**：非線性 Regge 幾何。非線性 Schläfli 恆等式 + 強場閾值掃描。
3. **裁決**：**PARTIAL PASS** —— 非線性恆等式與強場安全域過關，請檢視 Audit 1B 數值偏差。
   **⇒ 需查明 Audit 1B 的偏差量與來源。**
4. GW250114 參數：本引擎不含。

---

### 8.2 m2（e8_phase8_2_m2_gw_self_gravity.rs）

1. 2.61 s，0 error。
2. **離散化**：從原始碼檔頭看，含三個 Audit：
   - **Audit 2A**：純真空強自旋-2 重力波（T_matter 恆等於 0）**自生** 1/r² 吸引引力井
   - **Audit 2B**：光子波包掠過純重力波能量包的非線性引力透鏡（Δθ 正比於 A_GW² / b）
   - **Audit 2C**：雙強重力波正面對撞，全階非線性 Regge 曲率回力
   **⇒ 這回答了她的問題：不是單純的靜態橢圓 Isaacson 源求解，而是含時域演化的自重力反作用**（2A 是弛豫到自生井，2B/2C 是時域散射）。
   Paper 3A 寫作時應精確表述為「含 Isaacson 型有效能動張量源的自洽弛豫 + 時域散射」，不要簡化成「靜態求解」。
3. **裁決**：**PASS** —— 重力自己產生重力的全閉環（自生 1/r² 井、純 GW 透鏡、全階非線性 Regge 雙波散射與強場紅線）全面過關。
4. GW250114 參數：本引擎不含。

---

### 9B-m2（e8_phase9b_m2_planck_horizon_echoes.rs）

1. 25.66 s（最慢的一支），0 error。
2. **內邊界條件**（原始碼 L110）：
   - 左端：**Dirichlet 硬牆** 或 **Sommerfeld 吸收**（可選）
   - 右端：Sommerfeld
   **⇒ 回答她的問題：目前的主體是「數值腔 + 硬牆」，物理腔（Model 1B）尚未實作。**
   日誌自己也誠實寫了：本測試腔長 L = 40–80 M 是數值腔，物理腔只有約 2 ℓ_P（見模型 1B）；
   以及「真正的判決需要模型 1B（E8 能帶邊緣在 ~2ℓ_P 的物理腔）的回音振幅」。
3. **裁決**：**PASS** —— 9B-2A PASS / 9B-2B PASS / 9B-2C PASS
   （2A 波形模板、2B 模型 1A 硬牆 + 模型 3 PG 零回音、2C 觀測紅線表）
4. **GW250114 參數**（原始碼 L581）：("GW250114", **62.0**, 80.0, 1.28)  // chi_f 約 0.69
   **⇒ 與 8.1 m4 不一致，也與 PRL 2025 不一致：**

| | 9B-m2 | 8.1 m4 | PRL 2025 |
|---|---|---|---|
| M_final | **62.0** | 62.7 | 62.7 |
| chi_f | **0.69** | 0.68 | 0.68 |
| z | （無）| 0.090 | — |

   **⇒ Step 2 必須把 9B-m2 更新成 62.7 / 0.68，並補上 z。**

---

## 三、給 Paper 3A 的三個立即結論

### 結論 1：三支不是全 PASS，開寫前要先解決

| 引擎 | 問題 | 需要什麼 |
|---|---|---|
| 8.1 m1 | **CHECK** — 未解釋分裂 | 定位是偏振簡併還是 Y6 診斷 |
| 8.1 m4 | **PARTIAL PASS** — 色散或橢圓殘差 | 釐清是哪一項 |
| 8.2 m1 | **PARTIAL PASS** — Audit 1B 數值偏差 | 查明偏差量與來源 |

**⇒ 這三支如果直接寫進論文，會被審稿人抓。** 建議在 Step 1 之前先各花 20–30 分鐘定位。

### 結論 2：9B-m2 與 8.1 m4 的 GW250114 參數不一致

62.0 / 0.69 對比 62.7 / 0.68。**必須統一成 PRL 2025 的 62.7 / 0.68**，否則兩張圖會互相矛盾。

### 結論 3：英文化工作量 314 行

與 Paper 2 的 9 支（約 1,800 行）相比小很多，約 1–1.5 小時。可照 Paper 2 的 SOP：
scan_cjk.py 掃描 → 逐支翻譯 → compare_log_numbers.py 驗證數值不漂。

---

## 四、下一步建議

| 優先 | 任務 | 估時 |
|---|---|---|
| 1 | 定位 8.1 m1 / 8.1 m4 / 8.2 m1 的三個非 PASS 項目 | 1–1.5 h |
| 2 | 統一 GW250114 參數為 62.7 / 0.68 + 補 z | 15 min |
| 3 | P3A-T1：s = 2 偏振平均的 1,024 方向 Y_lm 功率譜 | 20 min 跑時 |
| 4 | P3A-T2：9B-m2 升級 Model 1B / Model 2 對撞 GW250114 | 1 h 寫碼 |
| 5 | 英文化 314 行 | 1–1.5 h |
| 6 | 建獨立倉 + CI（照 docs/CI_REPRODUCIBILITY_LESSONS.md）| 30 min |
