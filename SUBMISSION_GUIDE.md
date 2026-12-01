# Paper 3 (`KGC-MPC`) 一键投稿操作与期刊战略指南

> **现状总览**：除作者实名信息外，技术审稿、零告警排版与多刊物投稿 PDF/源码包已全套完备。  
> - **公开代码仓**：[`https://github.com/dashitongzhi/KGC-MPC`](https://github.com/dashitongzhi/KGC-MPC)  
> - **10 页 `IEEEtran` 终稿**：[`KGC-MPC_Koopman_Perturbation_Control_IEEE.pdf`](KGC-MPC_Koopman_Perturbation_Control_IEEE.pdf)（`0` Box/Font/Hyperref 告警）  
> - **引用元数据**：[`CITATION.cff`](CITATION.cff)  
> - **多刊物 PDF 封面信 / Highlights / 声明**：  
>   - [`submission/Cover_Letter_IEEE_TCST.pdf`](submission/Cover_Letter_IEEE_TCST.pdf)  
>   - [`submission/Cover_Letter_Automatica.pdf`](submission/Cover_Letter_Automatica.pdf)  
>   - [`submission/Cover_Letter_IEEE_TCYB.pdf`](submission/Cover_Letter_IEEE_TCYB.pdf)  
>   - [`submission/Highlights_Automatica.pdf`](submission/Highlights_Automatica.pdf)（5 条每条含空格 $\le 85$ 字符）  
>   - [`submission/Declaration_of_Interest_Elsevier.pdf`](submission/Declaration_of_Interest_Elsevier.pdf)  
> - **300 DPI 横版摘要图**：[`submission/Graphical_Abstract.pdf`](submission/Graphical_Abstract.pdf) / [`submission/Graphical_Abstract.png`](submission/Graphical_Abstract.png)  
> - **文本复制粘贴库**：[`submission/COVER_LETTER_IEEE.md`](submission/COVER_LETTER_IEEE.md)、[`submission/DECLARATIONS_AND_METADATA.md`](submission/DECLARATIONS_AND_METADATA.md)

---

## 一、投前 1 分钟一键作者信息注入与全量打包

本仓库提供与顶刊投递对齐的自动化注入与编译管线，**无需手动逐文件查找替换**：

1. 复制模板创建个人配置（切勿把含真实信息的临时 JSON 直接推到不需要泄露隐私的草稿分支，或在确认公开后再提交）：
   ```sh
   cp submission/author_profile.template.json submission/author_profile.json
   ```
2. 填写 `submission/author_profile.json` 中的 `author_full_name`、`author_surname`、`author_given_name`、`author_title`、`department`、`university`、`city`、`postal_code`、`country`、`email`、`orcid`、`funding_note` 与 `submission_date`（`manuscript/main.tex` 第 `335–338` 行若需附作者照片和 `IEEEbiography` 可按需取消注释）。
3. 先做不落盘预检，再一键注入并重编全套 PDF 与 ScholarOne LaTeX 源码 zip：
   ```sh
   python3 -B src/apply_author_info.py --profile submission/author_profile.template.json --dry-run
   python3 -B src/apply_author_info.py --profile submission/author_profile.json --build
   ```
   `apply_author_info.py --build` 会自动把作者信息同步写入 `manuscript/main.tex`、`CITATION.cff`、`submission/*.md` 与 4 份 `submission/*.tex`，随后自动调用 [`src/build_submission_bundle.py`](src/build_submission_bundle.py) 生成全部 6 份矢量 PDF 与纯净上传压缩包 `submission/IEEE_LaTeX_Source_Submission.zip`（含 `main.tex`、`references.bib`、`figures/*.pdf`、`tables/*.tex`），并运行 [`src/verify_paper.py`](src/verify_paper.py) 执行全套闭环校验。

---

## 二、独立单篇论文定位与分层期刊投递策略

> **独立投稿声明**：`KGC-MPC` 为**完全独立的单篇论文仓库**，所有理论命题、算法实现、实验数据集与图表均自成体系，不存在任何跨论文依赖或投稿先后顺序要求。

| 优先级 | 目标期刊 | 定位与适配度 | 模板与交付件 | 初审与送审要点 |
|---|---|---|---|---|
| **首选主冲 (1st)** | ***IEEE Transactions on Control Systems Technology* (TCST)** | 现代控制理论工程落地与求解器实时性验证旗舰顶刊，极为看重真实建模对比、硬件计算开销及物理鲁棒性 | `IEEEtran` 双栏 **10 页**零告警正文 + [`submission/Cover_Letter_IEEE_TCST.pdf`](submission/Cover_Letter_IEEE_TCST.pdf) + `IEEE_LaTeX_Source_Submission.zip` + `Graphical_Abstract.pdf` | 首推 `Prop. 1` Stiefel 抑制 Kreiss 瞬态放大（$8.06\times$）及 $\mathcal{K}(A)=1$、`Prop. 2` 正向投影能量 $E_{\min}(j)$ 与 $(1-1/e)$ 次模鸡尾酒、`Prop. 3` `FISTA-AL` Moreau 包络光滑性与对 `Clarabel SOCP`/`SCS ADMM` 加速 **$110.9\times / 16.5\times$**（shared-A100 $B^\star=8$, Excl.-L4 $B^\star=16$）、`Prop. 4` 正交投影 RPI 降保守性 **$40.3\%$**、以及 **Theorem 1 / Algorithm 2 / Remark 1** 闭环 240 幕压测 `100.0%` 可行与 BH-FDR 检验 |
| **理论备选 (2nd)** | ***Automatica* (Elsevier)** | 控制理论最高殿堂之一，高度青睐“Stiefel 收缩 + Submodular Gramian + Bilinear-to-RPI 扰动桥 + 边界 Lyapunov $P_0$/DARE Practical ISS”严谨证明 | 切换 `autart` 模板，配套 [`submission/Cover_Letter_Automatica.pdf`](submission/Cover_Letter_Automatica.pdf)、[`submission/Highlights_Automatica.pdf`](submission/Highlights_Automatica.pdf)（5 条 $\le 85$ 字符）、[`submission/Declaration_of_Interest_Elsevier.pdf`](submission/Declaration_of_Interest_Elsevier.pdf) 及 `<= 200` 词精简摘要 | 强调无约束 `No-Stiefel` 的 $\sigma_{\max}=1.0184$ 反例、Theorem 1 显式双线性扰动桥 $\bar{w}$ 与边界零输入 Lyapunov 解 $P_0$（残差 $5.33\times 10^{-15}$）及全组件统计消融 |
| **交叉顶刊 (3rd)** | ***IEEE Transactions on Cybernetics* (TCYB)** | 控制论与大规模复杂生物/信息系统交叉顶刊 | `IEEEtran` 双栏 **10 页**直接投稿 + [`submission/Cover_Letter_IEEE_TCYB.pdf`](submission/Cover_Letter_IEEE_TCYB.pdf) | 突出 `1,021,000` 个真实单细胞四队列跨基因-化学扰动验证与 $762{,}795$ 细胞 Sci-Plex3 全线最低 MSE |
| **同系备选 (4th)** | ***IEEE TCNS / IEEE TNNLS*** | 网络化控制与非线性学习系统 | `IEEEtran` 双栏 | 聚焦 Koopman 双线性算子学习与安全约束优化加速 |

---

## 三、高频审稿质疑预判与直接回复口径

1. **Q：为什么去掉 `Ancillary DARE` 反馈（`w/o Ancillary`）后，汇总归一化漂移 `0.386` 略低于完整 `Tube-MPC`（`0.425`）？**  
   - *口径*：我们在正文中直接剖析了这一物理机制——在严重模型失配（$\kappa \le 5$）下，辅助反馈 $-K_{\mathrm{anc}}(\hat{z}_{t+\tau|t} - \bar{z}_{\mathrm{prev}})$ 会主动施加纠偏控制量把偏移状态“拉回”参考轨道以降低**主目标跟踪误差**；去掉 `K_anc` 后控制器退化为不再对抗失配的保守滑行策略，自然少产生一部分纠偏控制量，代价是主目标跟踪误差上升（`0.904–0.929` vs.\ `0.873–0.928`）。两者清晰揭示了跟踪性能与控制温和度之间的帕累托权衡。
2. **Q：为什么 Theorem 1(3) 对 $u_{\mathrm{ss}}=\mathbf{0}$ 边界平衡点改用 $P_0$ Lyapunov 方程而不是直接沿用 DARE 局部反馈 $\kappa_f(\bar{z}) = -K(\bar{z}-z_{\mathrm{eq}})$？**  
   - *口径*：当 $u_{\mathrm{ss}}=\mathbf{0}$ 位于非负剂量盒约束 $[0, u_{\max}]^k$ 的下边界时，线性反馈 $-K(\bar{z}-z_{\mathrm{eq}})$ 在任意邻域的半空间都会产生负分量而违背 $[0, u_{\max}]^k$；为此 Theorem 1(3) 严格区分内点平衡态（$u_{\mathrm{ss}}\in(0,u_{\max})^k$，配 DARE 终端集 $\mathcal{X}_f$）与零输入边界平衡态（利用 Prop. 1 保证的 $\|A\|_2 \le \gamma_{\mathrm{schur}} < 1$，求取 $A^\top P_0 A - P_0 = -Q$ 的唯一正定解 $P_0 \succ 0$ 并取盒内可行边界律 $\kappa_f \equiv \mathbf{0}$，在 Norman `seed=0` 上实测残差仅 $5.33\times 10^{-15}$ 且 $P_0 \succeq P_{\mathrm{DARE}}$）。同时正文坦诚说明在一般非平衡有限时域追踪问题（Eq. 6）中 `CondensedSafeMPCSolver` 采用 $P_{\mathrm{DARE}}$ 作为有限时域终端代价代理配合 RPI 收紧与零输入二分。
3. **Q：为什么共享 A100 与独占 L4 同时出现在延迟基准中，且共享 A100 在 $B=64, H=8$ 上主批扫描为 `0.671 ms/traj` 而时域扫描为 `0.759 ms/traj`？**  
   - *口径*：我们在 `results/environment_tcst.json` 如实记录主力对比在共享 A100（`exclusive_gpu_verified: false`, `active_compute_procs_at_finish: 2`）上运行，两股并发计算进程使 `B=64` 在主批处理扫描（`0.671 ms/traj`, p95 `0.699 ms`）与独立维度/时域扫描（`0.710–0.759 ms/traj`）间存在微秒级调度抖动；Table IV 与正文已完全统一引用同源批扫描 `0.671`（p95 `0.699`）并坦诚交代跨扫描波动范围。进一步的零竞争独占 `NVIDIA L4`（`results/environment_l4_exclusive.json`, `exclusive_gpu_verified: true`, 运行前/中/后均 `procs=0`, `OMP_NUM_THREADS=2`）CUDA Event + 墙钟复测显示极低方差：$B=64, H=8$ 稳定在 **`0.592–0.593 ms/traj`**，$B=256$ 达 **`0.150 ms/traj`**（Event `0.149 ms`），$N=20$ 并行 `Tube-MPC` 仅 **`1.882–1.895 ms/traj`**（`100.0%` 可行与满足率）。
4. **Q：为什么在 Norman `unseen_single` 上 `KGC-MPC`（`0.201`）低于 `GEARS-CoExpr`（`0.477`），以及在 Sci-Plex4 `MCF7` 上低于 1-step `CPA`（`0.0352` vs `0.0192`）？**  
   - *口径*：这是本工作的**坦诚边界（Candid Boundary）**，已在正文 Section V & VI 明确说明。对于训练集中从未受直接激励的单基因列，纯线性共表达先验经 $r=64$ 收缩瓶颈映射的容量低于两层非收缩 GNN（`GEARS-CoExpr`）；而在高度聚焦单一通路的 `Adamson` 上 `KGC-MPC` 取得 `0.728`（胜 `KGC-Linear +0.048` 并将 `EDMD 0.000` / `CPA -0.027` 远远甩开）。同理，`MCF7` 双药单步预测提示后续可引入细胞系自适应秩正则化。
5. **Q：闭环控制为什么在跨随机种子（`seed=1`）非线性双线性被控对象上检验，而不是活细胞实时反馈仪？**  
   - *口径*：当前单细胞 Perturb-seq / Sci-Plex 均属于破坏性终点测序，物理上无法对同一个活细胞进行连续 $H$ 步闭环流式给药再测序。采用真实 `91,205` Norman 单细胞独立随机种子拟合的高倍失配非线性孪生被控对象（`seed=1`）作为失配植物，是单细胞控制系统的标准与诚实验证方案，并在第 VI 节展望了结合纵向活细胞成像（live-cell imaging）的下一步验证。
