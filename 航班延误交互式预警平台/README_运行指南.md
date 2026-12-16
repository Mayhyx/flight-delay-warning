# 航班延误交互式预警平台（成员D交付）

## 一、平台功能
1. 单航班预测：输入承运人、出发/到达机场、日期、计划起飞时间和航段距离，输出延误概率、风险等级及是否触发预警。
2. 批量预警：上传航班CSV，批量预测并下载包含概率、风险等级、预警判定和阈值的结果表。
3. 模型表现：展示成员C测试集指标，并说明模型适用边界。

## 二、环境安装（Windows / Anaconda）
建议使用成员C训练模型时的Python 3.13环境。由于joblib模型反序列化依赖训练时的库版本，优先保持 scikit-learn 1.7.2；如本机XGBoost版本不同，建议使用同一环境复现。

打开 Anaconda Prompt，进入本文件夹：
```powershell
cd "你的路径\航班延误交互式预警平台"
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
如果你使用Anaconda已有环境，也可以直接：
```powershell
pip install -r requirements.txt
```

## 三、启动平台
在项目文件夹内运行：
```powershell
python -m streamlit run app.py
```
浏览器通常会自动打开 `http://localhost:8501`。若没有自动打开，将终端显示的 Local URL 复制到浏览器。

停止平台：回到运行命令的终端，按 `Ctrl + C`。

## 四、批量上传CSV字段
必须包含以下六列（大小写按示例）：
- `OP_UNIQUE_CARRIER`：承运人代码，如 AA、DL、WN
- `ORIGIN`：出发机场三字码，如 JFK
- `DEST`：到达机场三字码，如 LAX
- `CRS_DEP_TIME`：计划起飞时间，HHMM整数，如 735、1540
- `DAY_OF_WEEK`：星期，1=周一，...，7=周日
- `DISTANCE`：航段距离（英里）

也兼容成员C导出表中的其他列；不需要上传真实延误标签，平台不会用标签进行预测。

## 五、论文中的平台设计描述建议
可将平台分为“数据输入层—特征处理层—模型预测层—风险决策层—结果展示层”：
- 数据输入层：手动录入单条航班或上传批量CSV；
- 特征处理层：由计划起飞HHMM构造小时、分钟、当日分钟序号和高峰标记，计算周末标记，并映射承运人及机场字段；
- 模型预测层：加载成员C训练并保存的XGBoost Pipeline，调用 `predict_proba` 输出延误概率；
- 风险决策层：按论文阈值策略（全局0.235或分时段阈值）判断是否预警；另按0.15和0.30划分三级风险；
- 结果展示层：显示单航班概率、等级和预警结论，或展示批量结果并支持CSV下载。

## 六、必须在论文/答辩中说明的限制
- 预测目标是起飞延误是否超过15分钟。
- 模型仅使用起飞前可获得的计划信息，不使用实际起飞/到达延误等事后字段。
- 训练数据来自美国BTS 2025年7月样本；平台当前不是实时系统。
- 不要把“风险等级”和“预警阈值”混为一谈。
- 不要声称平台能实时获取航班状态、天气或机场运行信息。
- 模型测试集AUC=0.7253；XGBoost在全局阈值0.235下Recall=0.5493、F1=0.4414。分时段阈值提升Recall但增加误报，平台会如实展示两种阈值方案。

## 七、常见问题
- `ModuleNotFoundError: streamlit`：确认已激活环境，再执行 `pip install streamlit`。
- 模型加载版本警告/报错：尽量使用Python 3.13、scikit-learn 1.7.2，并安装兼容版本的xgboost；不要随意升级scikit-learn后再加载joblib。
- 页面打不开：检查终端是否仍在运行；访问 `http://localhost:8501`。
- 端口占用：运行 `python -m streamlit run app.py --server.port 8502`。
- 上传报缺字段：检查CSV是否包含上述六个字段，且CRS_DEP_TIME采用HHMM格式。

## 八、平台不是重新训练模型
本项目直接加载成员C已训练好的XGBoost Pipeline。成员D的工作重点是交互输入、字段转换、概率推断、阈值决策、可视化展示和结果导出，不需要重新训练四个模型，也不应在平台端重新选择测试集阈值。
