# YOLO-MoE 路由复验：学到的比例 vs. 按图改变比例

问题：**在同一已训练检测器里，专家权重是否必须属于当前这张图？** 本目录是独立、无训练的外部测试；不是原三类交通模型的检查点，也不是复现作者完整 COCO 榜单。常数与均匀路由组均保留全部专家。

- 上游代码：[Tencent/YOLO-Master 26.02](https://github.com/Tencent/YOLO-Master/tree/6bed010e3b0f67efbb735470b8c6e3cca65e4e33)，原仓库及依赖遵循各自许可证。权重来自其官方 release，脚本限定哈希，以显式白名单加载。
- 数据：[Penn-Fudan 行人检测](https://www.cis.upenn.edu/~jshi/ped_html/)。本目录不分发图片、标注、权重、逐图预测或任何私有数据，使用者应遵守原发布者条款。
- 本复验脚本为新增研究代码，不包含上游源码；输出只保存聚合指标、路由信息和公开样本名称。提交的结果仅含聚合信息。
- 训练：无。测试：CPU FP32、Python 3.12.16、batch 1，416 方形 letterbox，3 线程；等权、均值与换路由保持相同尺寸和解码。不是部署延迟测试。

## 复跑（Linux CPU，约 32 MB 结果以内，不含环境与数据）

在全新目录建环境；无需触碰本机 GPU 或已有训练环境。以下命令从本目录执行。权重和数据下载到本地 `work/`，**不要提交**。依赖基于公开发行版；软件包版本与服务器可能变动。

```bash
mkdir -p work/settings
python3.12 -m venv work/venv
. work/venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
python -m pip install numpy==2.5.4 pillow==13.0.0 opencv-python-headless==4.11.0.86 pycocotools==2.0.11 matplotlib==3.10.8 PyYAML==6.0.4 scipy==1.17.0 psutil==7.2.2 ultralytics-thop==2.2.5 tqdm==4.70.1 packaging==26.4
git clone --branch YOLO-Master-v26.02 --depth=1 https://github.com/Tencent/YOLO-Master.git work/upstream
test "$(git -C work/upstream rev-parse HEAD)" = 6bed010e3b0f67efbb735470b8c6e3cca65e4e33
curl -fL 'https://github.com/Tencent/YOLO-Master/releases/download/YOLO-Master-v26.02/YOLO-Master-EsMoE-N.pt' -o work/official.pt
curl -fL 'https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip' -o work/penn.zip
export PYTHONPATH="$PWD/work/upstream" YOLO_CONFIG_DIR="$PWD/work/settings" OPENBLAS_NUM_THREADS=1
python experiment.py --checkpoint work/official.pt --dataset work/penn.zip --out work/run
python localize.py --checkpoint work/official.pt --dataset work/penn.zip --out work/run
python -m unittest -v test_protocol.py
# From an authored Hexo checkout: historical contrast only, no PyTorch needed
python audit_article.py ../../source/images/yolo-moe-ablation-study
```

## 协议与判据

1. 检查点 SHA-256 `29e1b93f09b16c8cf7c402f36dcaafc19d4812155631ed45b769e941e4c88c32`；数据 ZIP SHA-256 `9095a9613c95586f1c7f2a327d454833d16e0f5e17e5f83d35027ffd315b48e2`。逐文件读取官方 TXT：1-based 含端点的 XYXY 转成 COCO xywh，核对每图对象计数。实例 mask 不用于推断框。这个 ZIP 的标注计数（423）和项目旧页面简介（345）不同；测试以实际所用标注为准。
2. 两个校园各按文件名的固定 SHA-256 排序，无标签挑选前 16 图只估均值，余下 138 图全部评估；每张都有行人。三个置换在同一校园内各自以固定随机种子构建无固定点的单环；整幅图四层路由作为一个向量组交换，保持每层边际分布、层间配对、图像及图像元数据。
3. 前向 hook 仅替换路由张量；正控 `self` 同图重放，要求逐框、逐置信度完全一致。另用真正的常数模块替换路由器，要求 AP 等于 hook 均值结果。保留全部专家计算，不声称因此加速。局部实验把单层改为等权，其他层根据实际输入自然前向。
4. 单类 person 分数阈值 0.001，IoU 0.7 NMS、每图最多100框。COCOeval 评估同一维度下的 bbox AP50:95、AP50、AP75。与部署置信阈值、误报率或检测框数量不是同一指标。重采样程序基于每图已匹配结果，每次重新排序全部检测并积分 AP；程序断言全样本重建值与 COCOeval 一致，而非逐图 AP 的平均。
5. 每次同索引抽取两种模型输出，在各校园内部重采样、固定校园规模，500次取2.5%/97.5%分位数，反映给定域/权重/种子下的图像采样，不反映新训练种子。另以相邻数字 ID 每5张组成代理块，检查方向对重复画面的敏感性；不把它当已知拍摄片段。仅两地，不能推到所有路侧域；无纯背景图，严重遮挡或小人可能漏标。均值与自然路由的区间重叠零不是对任意部署预算的等价性证明。
6. 相关输出：`historical-contrasts.json` 由原文附件重算；`penn-summary.json` 和 `layer-summary.json` 分别为主实验和逐层/真正常数替换复验。

## 下一步（原三类 P4 模型，在有私有权重时）

先锁定 416 训练 / 704 推理和同一标注/类别过滤/评测器，完整记录代码版本、图像清单哈希和初始权重哈希；划出从未选型的自然场景集。不要把当前公开行人外部实验当作三类 P4 实验。先做同权重的原门控 / 校准均值 / 计算图形状一致的同层同类错配（含同图重放正控）。类/位置门控的跨图错配应保留网格尺寸、padding 与特征尺度，避免把 padding 位移当路由信号。匹配除路由以外一切后，独立从同一固定门控 checkpoint 分叉：固定、可学习动态、简化上下文、参数与活跃计算尽可能匹配的非动态分支，至少 3 个配对种子，保持训练图顺序、增强、优化器与学习率节奏相同；报告各差与均值，不用三次跑数假装有充分统计力。先按业务需求预定 AP 增益、少数类漏检与 p95 上限，再用独立场景复核。最后才考虑训练-推理一致的真实稀疏分发；记录实测专家调用、分发成本、设备 batch 1 p50/p95、精度和吞吐，不能以删了多少专家代替测速。
