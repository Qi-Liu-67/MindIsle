# MindIsle 心屿

一个把**抑郁倾向文本识别**做成日常可用的本地应用：个人端记录情绪、做文本分析、看趋势；研究端离线展示语料、训练与评测结果。人机交互课程项目，默认单机运行，不联网、不上传任何文本。

- 后端：Flask 3 + Jinja2（Python）
- 前端：原生 HTML / CSS / JavaScript
- 模型：scikit-learn TF-IDF + 线性模型，离线加载 `models/` 下的产物
- 存储：SQLite，个人库与研究库分文件存放

## 功能一览

### 个人端（需登录）

| 页面 | 路由 | 说明 |
| --- | --- | --- |
| U01 首页 | `/` | 今日状态、连续记录 / 近 7 天 / 累计统计、7 天柱状条、最近 3 条记录 |
| U02 文本分析 | `/analyze` | 输入框实时字数，超 500 字只提示分段、不截断；示例一键填入 |
| U03 分析结果 | `/result/<id>` | 句级建议标签（点击标签定位原句）、依据词虚线下划、抑郁倾向线索卡片（倾向值 0–100% + 阈值刻度）、保存为记录 |
| U04 记录本 | `/journal` | 感受筛选、补记、逐条删除、导出 CSV（默认不含原文） |
| U05 洞察 | `/insights` | 7/30/90 天切换、四张统计卡、情绪分布饼图、本周与上周对比、近 14 天色块、倾向值变化曲线（按记录顺序绘制，含阈值虚线） |
| U06 支持 | `/support` | 心理援助热线、自助练习（4-7-8 呼吸）、边界与免责声明 |
| U07 设置 | `/settings` | 三个开关即时生效并按账号保存、本地数据统计、清空数据、注销账号 |

### 研究端（免登录）

| 页面 | 路由 | 说明 |
| --- | --- | --- |
| R01 数据集 | `/lab/datasets` | 两份语料的来源、SHA-256 指纹、划分与去重统计、类别分布、处理口径与泄漏披露 |
| R02 模型训练 | `/lab/training` | 三条训练记录（逻辑回归 / 线性 SVM / 情绪分类器）、训练配置、测试集指标、验证集选参表、权重探针 |
| R03 分类实验 | `/lab/experiments` | 阈值实验、样本级预测复核、指标随阈值变化 |
| R04 评估复核 | `/lab/review` | 误判样本复核，备注只记录判断理由，不修改原标签 |

## 目录结构

```
MindIsle/
├─ app.py                 # 启动入口（argparse：--port / --host / --debug / --seed-demo）
├─ requirements.txt
├─ mindisle/              # Flask 应用包
│  ├─ __init__.py         # create_app：配置、蓝图注册、模板自动重载、页面不缓存
│  ├─ db.py               # 双库连接、建表与旧库迁移
│  ├─ auth.py             # 登录 / 注册 / 注销登录 / 一键进入演示
│  ├─ services.py         # 读取 models/ 下的 manifest、metrics，调用推理
│  ├─ demo.py             # 演示数据写入
│  ├─ web/
│  │  ├─ personal.py      # 个人端页面与接口（按 user_id 隔离）
│  │  └─ lab.py           # 研究端页面与接口（免登录）
│  ├─ templates/          # base.html / lab_base.html 及 13 个页面模板
│  └─ static/
│     ├─ css/app.css
│     └─ js/              # common / analyze / result / journal / insights / settings / support / lab
├─ ml/                    # 训练与推理代码
│  ├─ common.py           # 路径常量、标签表、分句
│  ├─ features.py         # 特征构造
│  ├─ runtime.py          # analyze_text() / predict_depression()
│  ├─ train_emotion.py    # 六类情绪分类器训练
│  ├─ train_depression.py # 抑郁倾向二分类训练
│  └─ metrics.py          # 指标汇总
├─ models/
│  ├─ emotion-6class/v1/  # model.joblib + metrics.json + predictions_test.csv
│  └─ depression-binary/v1/  # lr.joblib / svm.joblib + metrics.json
├─ data/
│  ├─ BERT/               # 六类情绪语料（usual_train / usual_test_labeled / usual_eval_labeled）
│  └─ DepGLM/{MIDDI,DW}/  # 抑郁倾向语料（train.csv / test.csv）
├─ instance/              # personal.db、research.db、secret_key（首次启动自动生成）
└─ docs/
   ├─ 界面截图说明.md
   └─ screenshots/        # 13 张页面截图
```

## 快速开始

```bash
# 1. 安装依赖（建议 Python 3.10+，开发环境为 3.12）
pip install -r requirements.txt

# 2. 启动
python app.py                 # http://127.0.0.1:5000
python app.py --port 8000     # 换端口
python app.py --debug         # 开启调试
```

首次启动会自动建库、建表并生成 `instance/secret_key`；旧版本数据库会自动补齐缺失字段，原有数据不丢。

常用参数：

```bash
python app.py --seed-demo            # 为演示账号写入几条示例记录
```

## 账号

- 内置演示账号：`demo` / `mindisle123`，**不允许注销**
- 登录页提供两个快捷入口：「一键进入演示」（`/demo`，直接以 demo 身份登录）、「进入研究端」（免登录）
- 也可以自行注册普通个人账号；个人端所有数据按 `user_id` 隔离，账号之间互不可见

## 模型与数据

| 模型 | 用途 | 关键指标 |
| --- | --- | --- |
| `emotion-6class/v1` | 句级六类情绪建议标签（愤怒 / 恐惧 / 开心 / 中性 / 悲伤 / 惊讶） | 测试集 4962 句，Macro-F1 **0.6907**，Accuracy 0.7203；置信度阈值 0.59（覆盖 68.2%，接受准确率 85.1%） |
| `depression-binary/v1` | 抑郁倾向线索（逻辑回归 / 线性 SVM） | 测试集 3451 条，LR Macro-F1 **0.7732**（判定阈值 0.49），SVM **0.7715**（阈值 0.50） |

语料规模：`data/BERT` 训练 138652 行、测试 25002 行、验证 10002 行；`data/DepGLM` 的 MIDDI 与 DW 各 11711 条训练、4857 条测试。

口径约定：

- 单次分析上限 **500 字**，超出只提示分段，**不截断原文**
- 句级置信度低于 0.59 时不给出标签，界面显示「暂时无法判断」
- 倾向值文本少于 **15 字**时不给分数，只说明长度不足
- 倾向值是模型对语料类别的概率，**不等于诊断**；个人端不展示研究端的分类分数

## 主要接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/analysis` | 文本分析，返回逐句标签、依据词与抑郁倾向线索 |
| POST | `/api/entries` | 新增记录（保存时算一次倾向值） |
| GET | `/api/entries/export` | 导出 CSV，默认不含原文 |
| GET | `/api/insights` | 洞察页统计数据（与页面同源） |
| POST | `/api/settings` | 保存开关设置 |
| POST | `/api/data/reset` | 清空当前账号的记录与分析 |
| POST | `/api/account/delete` | 注销账号（需当前密码，demo 账号受保护） |
| POST | `/lab/api/predict` | 研究端在线试跑模型 |
| POST | `/lab/api/cases/<id>` | 复核备注（未登录时记为「访客」） |
| POST | `/lab/api/runs/sync` | 同步训练记录与产物指标 |

## 开发约定

- 前端使用原生 HTML / CSS / JS；图表用原生 SVG 手绘，不引入图表库，保证离线可用
- 已开启 `TEMPLATES_AUTO_RELOAD`，改模板刷新即生效；静态资源走协商缓存，HTML 设 `Cache-Control: no-store`

## 文档

- [界面截图说明](docs/界面截图说明.md)：13 张页面截图对应的元素与交互
- 截图目录：`docs/screenshots/`

## 免责声明

MindIsle 只做文本层面的情绪线索整理，**不提供诊断、不替代心理咨询或医疗建议**。模型会误判，尤其是反讽、方言与极短文本，标签只是建议，以使用者自己的判断为准。如低落、失眠、无价值感持续两周以上，请联系学校心理中心或精神科门诊；如出现伤害自己的想法，请立即联系身边可信任的人并就医（全国心理援助热线 12356）。
