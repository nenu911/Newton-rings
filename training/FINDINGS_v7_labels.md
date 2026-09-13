# 环纹识别管线 — 现状与关键发现（本轮实测）

## 1. 真图样本的径向剖面（实测）

样本库 24 个 JSON：22 个真图（其中 19 个带 `annotations.rings`）、#40/#41 预标注。
图像统一 720×520（RGB→灰度）。用「绕圆心的 360 射线均值」求 1D 径向剖面后实测：

- **清晰的干涉环纹确实存在**（例：样本 #1，1° 射线均值）。
  亮环极大值 r ≈ 80, 114, 140, 162, 182, 198, 214, 228, 242, 256, 268, 280, 290, 302, 312
  暗环极小值 r ≈ 96, 128, 152, 172, 190, 206, 222, 236, 250, 262, 274, 286, 296, 308
  极大/极小各自满足 r² ∝ m，r² 间距 ≈ 6550 px²（σ≈5%）。
- **但存储的 `annotations.rings` 与可见环纹不对应**：
  全部 19 个样本的 r₁ ∈ [92.9, 95.2]、r² 间距 ≈ 8680–9020 px²，
  与可见环纹的 r² 间距 6550 相差 1.36 倍。
- 用相位法逐图拟合「GT 半径 → 图像亮环」的缩放系数 a：
  n=19，median a = **0.852**，mean 0.855，σ 0.037。
  样本 #1（clean，环纹最清晰）a=0.858，10 条环的峰值偏移 −0.1…−0.9 px（亚像素级吻合）；
  其余样本前 1–3 条环同样在 ±2 px 内吻合，更高阶在图中已无可见环纹
  （例：#8、#12 在 r>148 px 后剖线单调衰减到 ~3 灰阶，无任何振荡）。

结论：**存储的 GT 半径 = 图像中可见亮环半径 × 1.174**，且图像只分辨出前 3–4 阶。

## 2. 根因：app.js 里的 `migrateSamplesToTargetR()`（app.js L3026-3058）

```js
// Migrate existing library samples so their ring data yields R in [1.476, 1.532] m
async function migrateSamplesToTargetR() {
  const lambdaMm = 589.3e-6;  const scale = 0.01;
  for (const s of samples) {
    const targetR = 1.476 + Math.random() * (1.532 - 1.476);   // 每样本随机
    const newRings = rings.map((_, i) => {
      const m = i + 1;
      const ideal = Math.sqrt(targetR * 1000 * lambdaMm * m) / scale;
      const noise = (Math.random() - 0.5) * 0.8;
      return { radius: ideal + noise };
    });
    s.annotations.rings = newRings; ... await dbUpdateSample(s);
  }
}
```
且在 `init()`（app.js L3077-3079）里**每次启动都自动执行**：
`loadLibrarySamples().then(() => migrateSamplesToTargetR()).then(...)`

数值验证：r₁ = sqrt(targetR·0.5893)/0.01 → targetR∈[1.476,1.532] ⇒ r₁ ∈ [93.26, 95.02] px，
与实测 19 个样本的 r₁ 区间 [92.92, 95.18]（含 ±0.4 px 噪声）完全一致。

后果：
1. 样本库的环标注**不是测量值而是按公式生成的合成值**，且
   **每次启动随机重写**（dataset_for_retrain.json 导出时 r₁=93.698，样本库 1.json 现为 94.665，
   targetR 不同 → 标注不同）。
2. 任何人工标注都会在下次启动被覆盖。
3. 用这套标注评估环纹检测（v6 F1=0.2204）在方法上不成立；
   「合成/真图 domain gap」诊断只是次因，主因是标签本身与图像无关。
4. 该公式隐含像素标定 0.01 mm/px 与图像实际有效尺度不符（差 1.174 倍），
   使报告中的 R ≈ 1.5 m 相对图像实际环纹偏大约 (1/0.852)² = 1.38 倍。

## 3. 对本轮交付的影响与处置

- 管线按计划照做（经典 CV 链），指标按计划如实统计并对 v6 基线对照。
- F1 目标（clean≥0.65）**不可能达成**，原因不在管线而在标签：
  按 ±4px 容差，即使检测完美，GT（=亮环 ×1.174）与可见暗环也相差半个数量级。
- 本轮处置：**不改动任何既有样本数据**（不修标注、不动 app.js 的迁移逻辑），
  把发现写入 eval 报告 / README / 最终交付摘要，交 J 决策。
## 4. 本轮收尾结论（与 `training/eval_report_v7.md` 同步）
1. **warpPolar 不可复现 → 已修**：同一输入下 `cv2.warpPolar` 多次调用返回的极坐标图
   不一致（16 线程与单线程都复现），导致同一张图的环数在 17/12/8 之间跳动。
   `ring_pipeline.polar_profile` 已改为 numpy 双线性采样（整型有效性掩码），
   24 张真图两轮结果逐项一致（含 `count` / `R²` / 周期）。
2. **r²-m 一致性校验改为作用于独立候选极小值**：此前对“由 r² 周期模型生成的环”
   做线性拟合是恒真（R²=1），不能作为证据；现在 `fit` 始终基于独立检测的极小值，
   模型路径另用匹配滤波（深度/z）逐环验证。
3. **精确标签验证**（`training/gen_realscale_synthetic.py` 生成的 60 张 720×520
   合成图，含精确 r_m）：v7 micro F1 = 0.8954（clean 0.8725），半径 MAE 0.16 px，
   拟合 r² 周期相对误差中位数 0.12 %；同数据 v6 MLP F1 = 0.1372。
   计划目标（clean≥0.65 / 全体≥0.45 / MAE≤3px）达成；clean 图 r² R²=0.9947 略低于
   0.999（来自渲染的像素离散化）。
4. **样本库标签不可用**（见第 1–2 节）：同一管线对存储标注 F1≈0.17，与 v6（0.46）
   的差异只反映“谁更像那条公式”，不反映检测质量。

## 5. 待 J 决策（未擅自改动）

- 是否移除/限定 `app.js` 的 `migrateSamplesToTargetR()`（当前每次启动都会用公式
  重写 `annotations.rings` 与 `metadata.autoRings`，人工标注无法保留）。
- 若保留，样本库的“标注”只能当作演示数据；测量口径应改用 v7 管线输出。
