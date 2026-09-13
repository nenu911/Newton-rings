# 样本库统计与校验

生成时间：2026-09-14 06:40:55  
目录：`样本库/`（服务端 `GET /api/samples` 读取同一目录）

## 1. 总量

- 样本 JSON：**112** 个（12.6 MB）
- 含 ≥3 条标注环（可用于训练/评估）：**107** 个
- schema 校验失败：**0** 个

## 2. 按来源

| source | count |
|---|---|
| synthetic-realscale | 50 |
| augmented | 38 |
| upload | 24 |

## 3. 按质量标签

| quality | count |
|---|---|
| clean | 63 |
| blurry | 35 |
|  | 6 |
| noisy | 5 |
| bad | 3 |

## 4. 按尺寸

| size | count |
|---|---|
| 720x520 | 93 |
| 520x720 | 19 |

## 5. 标注环数分布

- 有标注样本 107 个：环数 min 6 / median 9 / max 34
- 无标注样本：5 个

## 6. 校验明细

全部样本通过 schema / 图像 / 几何 / 质量标签校验。

## 7. 口径提醒

- `upload` 样本的 `annotations.rings` 由 `app.js` 的 `migrateSamplesToTargetR()` 在每次启动时按公式重写（见 `training/FINDINGS_v7_labels.md`），不能作为测量真值。
- `augmented` 样本的几何由 `training/augment_samples.py` 与图像同步映射（`scratch/test_apply_ops.py` 覆盖全部旋转/翻折组合），环半径不变。
- `synthetic-realscale` 样本由 `training/gen_realscale_synthetic.py` 按 `r_m^2 = m*lambda*R/scale^2` 生成，环半径为精确真值。
