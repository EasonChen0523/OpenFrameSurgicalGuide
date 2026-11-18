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

- `OpenFrameGuide_CompleteEngine.py`：核心導板生成引擎主程式（整合記憶體優化、`smin` 與 60 度非對稱三腳架邏輯）。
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

這條指令只開啟 3D 互動視窗。口掃 STL 只以半透明模型顯示：這個入口不會從導板減去口掃，也不會寫出 STL。
