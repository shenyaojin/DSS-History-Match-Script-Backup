# 噪声来源与空间设定

本例使用合成仪器型 RFS-DSS 噪声。唯一物理真值是原三层 MOOSE 正演产生的带符号应变。以下路径相对于 bakken_mariner 项目根目录。

- 检查了 data/legacy/DSSdata 的 POW-S、POW-H 和生产井 D 的 RFS strain change HDF5。它们分别有 3537、3067、3536 个不同采样时间。数据集为 data、depth、stamps、stamps_unix，元数据记录井、单位与起止时间。另有 strain change rate、温度及 D 井机械应变。scripts/data_migration_02092025/106r_dss_data.py 记录 HDF5 转 NPZ 的过程，格式副本不能当作独立重复测量。多井采样也具有不同的物理响应。
- scripts/DSS_history_match/swell_pressure_channel_scan/channel_qc_manifest.json 和 real_rfsdss_fixed_zones_14710_14725_400000s/PROPOSED_PARAMETERS.md（同一 scripts/DSS_history_match 目录）给出现场采集、处理和压力对应关系。S 井分析窗有 3318 个原生时刻，覆盖 384301 s。逐时刻减去 7500–15000 ft 的通道中位数会改变共模，正半波版本还会改变有符号残差分布。压力变化期间的孔弹性响应和温度变化可能进入时间差分或跨通道中位数。本例不把现场序列或模型残差直接作为仪器误差。
- output/rev2_20260901/C5/README.md 的停泵窗口针对 LF-DAS、31 s 低通的应变率。scripts/producer_DSS_calibration/101_producer_DTS_loader.py 的关井前基线是温度。通道筛选和反演梯度 QC 同样不能估计 RFS-DSS 的四分量噪声。在检索到的项目材料中，未找到有独立操作/温度控制的同设置稳态 RFS-DSS 窗口、同一真实应变的重复扫描或仪器本底标定。
- 沿用 perm5layer_100_v4strain_rfsdss/noise_adding/add_noise_rfsdss.py 的白噪声底通道散布、独立低频漂移、空间完全相关的共模、重尾尖峰幅值、目标概率及概率上限。它们是代表性建模假设。白噪声 10% 按要求定义为名义对数正态尺度；通道抽样后的均值、白噪声 RMS 和总 RMS 可以不同。各分量按原生时刻生成，保留初始剖面，目标函数与统计均排除 t=0。
- 旧模型以 y0=0 m 为低应变中心，距中心的归一化距离取二次幂，中心权重 0.30，边缘权重 1。没有独立光路质量、固定坏道或耦合标定支持在本几何保留上述中心、幂指数或增益。旧图中的 14–20 m 裂缝带及 17 m 中心只是参考线。新模型的额外空间乘子处处为 1，尖峰概率仅随当前时空样本的 |d₀| 变化。白噪声底保留无空间趋势的随机通道差异，各通道漂移也没有强制距离趋势。
- 为逐项对照，固定旧 10% 档种子 20260713 与旧抽样顺序。白噪声、漂移、共模和候选尖峰幅值/符号具有共同随机数；尖峰的 Bernoulli 判定按新概率重新执行。没有按所得 RMS、尖峰位置或反演结果挑种子。完整数值定义及输入哈希见 noise_parameters.json。

## 供绘图读取

observations.npz 和 prediction_final.npz 的 strain 均为无量纲应变，形状为 (time, y)。clean_d0.npz 使用相同字段。noise_components.npz 的 noise 为实际加入的总噪声，white、drift、spikes 为同形矩阵，common 为 (130, 1) 的全通道共享序列，沿 y 广播相加。spike_mask 是实际抽中的尖峰，spike_probability 是抽样前概率，floor_c 是各通道的白噪声标准差。time 单位为秒，y 单位为米。微应变换算乘以 10⁶。

spike_spatial_audit.json 保留相同随机数下的两因素核对。archived 是旧干净场配旧空间权重，change_drive_only 是新干净场配旧权重，remove_spatial_weight_only 是旧干净场配单位权重，current 是本次拟合。中间两项仅重算噪声概率和实现。区域统计都排除 t=0，以 Bernoulli 中选数除以该区域原生样本数。
