# Open Frame Surgical Guide Engine (SDF-Based)

一個基於 Python、PyVista 與純數學 SDF（Signed Distance Function）場域聯集的開源植牙導板自動生成引擎。本專案旨在提供自動化的全口牙弓骨架路徑萃取、防穿透連接臂設計，以及具備止檔階與精準端面對齊的模擬套筒融合功能。

---

## 🚀 專案特色與架構升級

- **全自動牙弓骨架提取**：透過 AI 分牙點雲資料，自動辨識各牙齒位置，並計算出舌側與頰側的真實骨架路徑。
- **純數學 SDF 一體成型引擎**：利用三維空間矩陣與場域運算，無縫融合骨架、連接臂與植牙套筒，避免傳統網格布林運算（Boolean Operations）常發生的破面與不連續問題。
- **非對稱抗扭三腳架支架（Asymmetric Tripod Struts）**：
  - **頰側 V 型雙分支**：優化配置 60 度黃金夾角與近遠心展開，用來抵抗鑽針高扭矩與側向推力。這個入口不會把口掃從導板減去，因此不會自動避開牙齒或口掃網格。
  - **舌側單分支**：精準收斂單支撐，完全避開口底軟組織干涉。
- **窄帶記憶體與高效能優化**：
  - 外部空氣緩衝區精準收斂至 4.5 mm，Voxel Grid 點數大幅縮減至約 220 萬點。
  - 全面採用 `float32` 與多執行緒 `KDTree` 查詢（`workers=-1`），將總運算耗時穩定壓在 **3 秒內**。
- **$C^1$ 多項式平滑聯集（`smin`）**：在主幹、支撐臂與套筒交界處全面導入平滑導圓角（$k=0.6 \sim 0.8$），消除應力集中點。
- **高精度套筒模擬**：支援具備階梯止檔階（Stopper Ledge）與多段直徑的植牙導板套筒規格，並在 SDF 布林聯集中受到絕對保護。

---

## 專案結構簡介

- `OpenFrameGuide_CompleteEngine.py`：核心導板生成引擎主程式（整合記憶體優化、`smin`、60 度非對稱三腳架，以及以倒凹填補等厚殼層帶與多項式 `smax` 交集生成的 D 形剖面骨架）。
- `CheckGuideCrossSection.py`：驗證沿牙弓最小壁厚（目標 `>= 2.5 mm`）與最大口掃穿透（目標 `0`），並輸出前後剖面比較圖至 `docs/cross_sections/`。
- `ScanUndercutBlockout.py`：口掃的體素倒凹填補。只產出填補後的距離場，不修改導板。
- `data/`：存放點雲資料 (`.pts`)、3D 牙模 (`.stl`) 及套筒參數設定檔 (`.json`)。

---

## 快速開始

### 1. 環境需求

需要 Python 3.12 或更新版本。直接相依與版本釘在 `requirements.txt`：

- `numpy`
- `scipy`
- `pyvista`
- `scikit-image`
- `vtk`

在專案根目錄安裝：

```powershell
pip install -r requirements.txt
```

`OpenFrameGuide_CompleteEngine.py` 會 import `numpy`、`scipy` 與 `pyvista`（`pyvista` 需要 `vtk`）。`ArchSDFBooleanCore.py` 另外 import `scikit-image`；`MacroBackbone_TissueOffset.py` 直接 import `vtk`。

### 2. 執行導板生成引擎

請在專案根目錄執行。`--pts`、`--json`、`--stl` 的預設值就是下面這三個相對路徑。三個檔案都必須存在；找不到套筒 JSON 時程式會停止，不會改成沒有套筒繼續畫。

```powershell
python OpenFrameGuide_CompleteEngine.py --pts data/upper_mod.pts --json data/upper_mod_sleeve_params.json --stl data/upper_mod.stl
```

引擎會在倒凹填補 SDF 上建立等厚殼層帶（內表面間隙 `c = 0.12 mm`，外表面 `c + t_wall = 3.12 mm`，預設 `t_wall = 3.0 mm`），並以 $C^1$ 多項式平滑交集（`smax`）與骨架帶相交，使導板骨架呈現貼牙側平整、外側圓頂的 **D 形剖面**，避免穿透口掃或於布林差集後退化為薄半圓／新月形。若已由 `ScanUndercutBlockout.py` 產出 `.npz`，可加傳 `--blockout-npz upper_mod_blockout.npz` 加速；亦可加傳 `--out-stl guide.stl --no-show` 直接輸出網格。

### 2.1 剖面壁厚與穿透檢查

```powershell
python CheckGuideCrossSection.py --pts data/upper_mod.pts --json data/upper_mod_sleeve_params.json --stl data/upper_mod.stl --out-dir docs/cross_sections
```

腳本會回報頰側／舌側沿牙弓的最小壁厚（目標 `>= 2.5 mm`）以及所有導板網格頂點對口掃網格的最大穿透深度（目標 `0`），並在 `docs/cross_sections/` 輸出修復前後的剖面比較圖（`section_01_buccal_posterior.png` ～ `section_04_lingual_posterior.png`）。若未達標會以非零離開碼結束。

### 3. 口掃倒凹填補

導板要沿著一條就位方向從咬合側套上牙齒。牙齒在這條方向上若先寬後窄，窄的那一側就是倒凹，導板會卡在寬的地方。`ScanUndercutBlockout.py` 把被擋住的區域填成實心，輸出填補後的體素有號距離。它不改導板骨架、支撐臂、套筒或 `smin`，也不從導板減去口掃。

就位方向是導板套上牙齒時的移動方向。預設 `--insertion auto` 會讀分牙點雲（欄位 `x y z label`，`label` 為 `-1` 代表非牙冠）來估計：

1. 對全部牙冠點做 PCA，取變異最小的方向當咬合平面法線的初值。
2. 每顆牙沿這條軸取兩端極值。牙尖會落在同一張咬合平面上，所以平面擬合均方根較小的那一側視為牙尖。
3. 就位方向指向牙尖的反側，也就是從咬合側套進牙齒。若牙尖兩側幾乎一樣平，而且 `label` 為 `-1` 的點沿法線離牙冠超過 1 mm，就改由那些點決定組織側。兩邊都不明顯時，才用檔名裡的 `upper` / `lower`（或 `mandible`）決定正負：上顎咬合側在較小的 z，下顎在較大的 z。
4. 取每顆牙最靠咬合側約 0.8 mm 的點再擬合一次平面，並重複一次。

也可以直接給向量，而且不必與座標軸平行：

```powershell
python ScanUndercutBlockout.py --stl data/upper_mod.stl --insertion auto --pts data/upper_mod.pts --voxel-size 0.3 --padding 2 --out-npz upper_mod_blockout.npz --out-stl upper_mod_blockout.stl
python ScanUndercutBlockout.py --stl data/upper_mod.stl --insertion 0 0 1 --out-npz upper_mod_blockout.npz
```

`--method heightfield`（預設）在就位方向上做平行射線，間距 `--ray-spacing`（預設 0.1 mm）。每個欄位只留迎向就位側的第一個交點，該高度的下游視為實心。`--conservative-radius` 預設為 1.5 倍射線間距，會在鄰域裡改採最靠入口的高度，避免陡壁落在兩條射線中間時少填；設 0 就關閉。`--draft-angle` 預設 0，會讓這層鄰域再依距離往入口傾斜。表面上下 `--band`（預設 0.5 mm）的窄帶裡，距離取精確口掃距離與高度場距離的較小者。`--smooth-fill` 預設 0，只平滑填補區；接觸區仍投影回口掃。`--method legacy` 仍是原先的佔有體素加距離轉換，體素用 `--voxel-size`（預設 0.3 mm）。

`--blockout-gap` 預設 0，正值會把填補後的表面再往外偏移。`--show` 才開視窗；`--views` 只對 legacy 畫剖面比較。找不到 STL 時程式會說明缺哪個檔並以離開碼 1 結束。`--insertion auto` 但點雲不存在時也一樣。

輸出的 `.npz` 有 `values`（float32，內部為負）、`origin`、`spacing`、`axes`、`insertion`、`blockout_gap`。索引 `(i, j, k)` 的世界座標是 `origin + axes @ ((i, j, k) * spacing)`，`axes` 第三欄就是就位方向。

目前的限制：

- 距離場是佔有體素的歐氏距離轉換，不是網格的精確有號距離，零等值面大約有一個體素的誤差。
- 沿就位方向會從第一次碰到實心一直填到網格下游邊界，所以下游的 padding 在輪廓影子裡會多出一截裙邊。沒有倒凹的形狀在自己的軸向範圍內不會被撐胖，但這截裙邊仍然在。
- 體素預設 0.3 mm。網格超過約 1200 萬個體素會停止，並請你加大間距。
- 還沒有把填補結果從導板減去。

測試使用 pytest（未列入執行導板所需的依賴，見 `requirements.txt` 的 Development 註解）：

```powershell
pip install pytest
pytest
```
