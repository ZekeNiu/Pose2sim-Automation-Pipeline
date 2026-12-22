# MotionLab 解剖图谱 · 来源与许可

本目录的 `anatomy_atlas.npz`、`bone_atlas.npz` 与 `names.tsv` 是 MotionLab 对 Z-Anatomy 图谱的改作，采用 [Creative Commons 署名—相同方式共享 4.0 国际许可协议（CC BY-SA 4.0）](https://creativecommons.org/licenses/by-sa/4.0/deed.zh-hans)。参见[许可全文](https://creativecommons.org/licenses/by-sa/4.0/legalcode)。

## 原作与署名

- **Z-Anatomy - The libre 3D atlas of anatomy - CC-BY-SA 4.0**。Gauthier Kervyn 负责三维模型、设计和解剖结构。参见[项目及原始署名](https://github.com/Z-Anatomy/Models-of-human-anatomy/blob/master/Readme.md#attributions)。
- **BodyParts3D - The Database Center for Life Science - CC-BY-SA 2.1 Japan**。原始模型作者 Kousaku Okubo。此处沿用 Z-Anatomy 保留的[原作许可](https://creativecommons.org/licenses/by-sa/2.1/jp/)。[原始数据库](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html)目前另列 [CC BY 4.0](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html)。
- **Lluis Vinent** 提供 [Z-Anatomy-Sample](https://github.com/LluisV/Z-Anatomy-Sample/tree/b6da5cd4a98309b62ee9ffc7720c77a8e18cee40) 的 Unity 版本，仓库标明 [CC BY-SA 4.0](https://github.com/LluisV/Z-Anatomy-Sample/blob/b6da5cd4a98309b62ee9ffc7720c77a8e18cee40/README.md)。本图谱取自该版本的[肌肉模型](https://github.com/LluisV/Z-Anatomy-Sample/blob/b6da5cd4a98309b62ee9ffc7720c77a8e18cee40/Assets/Models/1.0%20Models/MuscularSystem100.fbx)与[骨骼模型](https://github.com/LluisV/Z-Anatomy-Sample/blob/b6da5cd4a98309b62ee9ffc7720c77a8e18cee40/Assets/Models/1.0%20Models/SkeletalSystem100.fbx)。

## 改作与分享

MotionLab 选取肌肉、腱性结构和骨骼参考网格，转换坐标与长度单位，三角化并简化表面，重新计算光照法线，转移肌腱材质分区，整理附着标注，并增加中文名称和分层索引。运行时按当前运动模型配准及变形。

第 2 版 `anatomy_atlas.npz` 还保留同一肌肉模型中名为 `Linea alba` 的原始腹白线表面，沿用上述 CC BY-SA 4.0 署名及许可。原始材质为 `Ligament.001`，在 MotionLab 中归入腱性结构显示组，按两侧腹直肌的局部表面配准和变形。上述图谱改作不包含原始 FBX 文件或独立肩肘模型文件。

第 3 版 `anatomy_atlas.npz` 增加同一骨骼模型中双侧肋软骨的稀疏表面参考点，按空间网格采样后用于腹壁与当前模型胸廓的显示配准，沿用上述 CC BY-SA 4.0 署名及许可。

`bone_atlas.npz` 单独选取上述骨骼模型的 20 件骨骼，转换坐标与单位，三角化，去除重复和退化面，重算法线并重新编排局部索引。显示时按照运动模型的中立位、骨段尺寸与关节位置配准。

共享图谱或基于图谱的改作时，请保留署名、作品及许可链接、改动说明，按许可要求以相同方式共享。原作者未对 MotionLab 作出背书。图谱按原样提供，不附带担保。

## 肘部路径

肱肌与肱三头肌内、外侧头的参考几何取自 [Arm26](https://github.com/opensim-org/opensim-models/blob/master/Models/Arm26/arm26.osim) 及[尺骨网格](https://github.com/opensim-org/opensim-models/blob/master/Geometry/arm_r_ulna.vtp)。OpenSim 开发团队（J. Reinbolt、A. Seth、A. Habib、S. Hamner）根据 Kate Holzbaur 的原始模型改编。Arm26 采用 [Creative Commons 署名 3.0 许可协议（CC BY 3.0）](https://creativecommons.org/licenses/by/3.0/)。MotionLab 提取部分附着点、经由点、肘关节及包绕参数，根据运动模型的肱骨、尺骨和屈伸轴分别配准左右两侧，并将肱肌约束在肘前方。
