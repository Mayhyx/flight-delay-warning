# -*- coding: utf-8 -*-
"""航班延误交互式预警平台：调用成员C训练完成的XGBoost Pipeline。"""
from pathlib import Path
from datetime import date
import io
import joblib
import math
import airportsdata
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "XGBoost.joblib"
GLOBAL_THRESHOLD = 0.235
PERIOD_THRESHOLDS = {
    "00-04": 0.290,
    "05-08": 0.110,
    "09-12": 0.170,
    "13-17": 0.245,
    "18-23": 0.335,
}
RISK_LOW, RISK_HIGH = 0.15, 0.30

st.set_page_config(page_title="航班延误智能预警平台", page_icon="✈️",
                   layout="wide", initial_sidebar_state="expanded")
# ================================
# 全球机场数据库
# ================================

@st.cache_resource
def load_airports():

    data = airportsdata.load("IATA")

    # 只保留具有有效经纬度的机场
    valid_airports = {}

    for code, airport in data.items():

        if (
            airport.get("lat") is not None
            and airport.get("lon") is not None
            and airport.get("name")
        ):
            valid_airports[code] = airport

    return valid_airports


airports = load_airports()


# ================================
# 机场下拉框显示名称
# ================================

# ==========================================
# 国内机场中文名称数据库
# ==========================================

CHINA_AIRPORT_NAMES = {

    "PEK": "北京首都国际机场",
    "PKX": "北京大兴国际机场",

    "PVG": "上海浦东国际机场",
    "SHA": "上海虹桥国际机场",

    "CAN": "广州白云国际机场",
    "SZX": "深圳宝安国际机场",

    "CTU": "成都双流国际机场",
    "TFU": "成都天府国际机场",

    "CKG": "重庆江北国际机场",

    "HGH": "杭州萧山国际机场",
    "NKG": "南京禄口国际机场",

    "WUH": "武汉天河国际机场",
    "XIY": "西安咸阳国际机场",

    "KMG": "昆明长水国际机场",
    "XMN": "厦门高崎国际机场",

    "FOC": "福州长乐国际机场",
    "CSX": "长沙黄花国际机场",

    "CGO": "郑州新郑国际机场",
    "TSN": "天津滨海国际机场",

    "DLC": "大连周水子国际机场",
    "SHE": "沈阳桃仙国际机场",

    "HRB": "哈尔滨太平国际机场",
    "URC": "乌鲁木齐天山国际机场",

    "LXA": "拉萨贡嘎国际机场",

    "HAK": "海口美兰国际机场",
    "SYX": "三亚凤凰国际机场",

    "TAO": "青岛胶东国际机场",
    "TNA": "济南遥墙国际机场",

    "NNG": "南宁吴圩国际机场",
    "KWE": "贵阳龙洞堡国际机场",

    "TYN": "太原武宿国际机场",
    "INC": "银川河东国际机场",

    "XNN": "西宁曹家堡国际机场",

    "YNT": "烟台蓬莱国际机场",
    "JHG": "西双版纳嘎洒国际机场",

    "JJN": "泉州晋江国际机场",
    "HFE": "合肥新桥国际机场",

    "NGB": "宁波栎社国际机场",
    "WNZ": "温州龙湾国际机场",

    "SWA": "揭阳潮汕国际机场",
    "ZUH": "珠海金湾机场",

    "LJG": "丽江三义国际机场",
    "DYG": "张家界荷花国际机场",

    "YIW": "义乌机场",
    "MIG": "绵阳南郊机场",

    "YCU": "运城张孝机场",
    "LYA": "洛阳北郊机场"
}


# ==========================================
# 机场名称显示
# ==========================================

def airport_label(code):

    airport = airports[code]

    if code in CHINA_AIRPORT_NAMES:

        name = CHINA_AIRPORT_NAMES[code]

    else:

        name = airport["name"]

    return f"{name}（{code}）"


# ================================
# 自动计算机场间距离
# ================================

def calculate_distance(dep_code, arr_code):

    if dep_code == arr_code:
        return 0.0

    dep = airports[dep_code]
    arr = airports[arr_code]

    lat1 = math.radians(dep["lat"])
    lon1 = math.radians(dep["lon"])

    lat2 = math.radians(arr["lat"])
    lon2 = math.radians(arr["lon"])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    c = 2 * math.asin(math.sqrt(a))

    # 计算球面直线距离（公里）
    distance_km = 6371.0088 * c

    # 转换为英里，保持与BTS训练数据一致
    distance_miles = distance_km * 0.621371

    return round(distance_miles, 1)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"模型文件不存在：{MODEL_PATH}")
    return joblib.load(MODEL_PATH)

def period_of_hour(hour):
    if hour <= 4: return "00-04"
    if hour <= 8: return "05-08"
    if hour <= 12: return "09-12"
    if hour <= 17: return "13-17"
    return "18-23"

def make_model_frame(df):
    """把平台字段映射成训练Pipeline所需的10个起飞前特征。"""
    x = pd.DataFrame(index=df.index)
    dep = pd.to_numeric(df["CRS_DEP_TIME"], errors="coerce")
    x["DEP_HOUR"] = (dep // 100).clip(0, 23)
    x["DEP_MIN"] = (dep % 100).clip(0, 59)
    x["DEP_MIN_OF_DAY"] = x["DEP_HOUR"] * 60 + x["DEP_MIN"]
    x["IS_PEAK"] = x["DEP_HOUR"].between(15, 20).astype(int)
    x["IS_WEEKEND"] = pd.to_numeric(df["DAY_OF_WEEK"], errors="coerce").isin([6, 7]).astype(int)
    x["DAY_OF_WEEK"] = pd.to_numeric(df["DAY_OF_WEEK"], errors="coerce")
    x["DISTANCE"] = pd.to_numeric(df["DISTANCE"], errors="coerce")
    x["AIRLINE"] = df["OP_UNIQUE_CARRIER"].astype(str).str.strip().str.upper()
    x["ORIGIN_AIRPORT"] = df["ORIGIN"].astype(str).str.strip().str.upper()
    x["DESTINATION_AIRPORT"] = df["DEST"].astype(str).str.strip().str.upper()
    return x

def normalize_upload(raw):
    """支持成员C交付包中的原始列名，也兼容规范化列名。"""
    d = raw.copy()
    aliases = {
        "AIRLINE": "OP_UNIQUE_CARRIER",
        "ORIGIN_AIRPORT": "ORIGIN",
        "DESTINATION_AIRPORT": "DEST",
        "SCHEDULED_DEPARTURE": "CRS_DEP_TIME",
        "DAY": "DAY_OF_MONTH",
    }
    for new, old in aliases.items():
        if old not in d.columns and new in d.columns:
            d[old] = d[new]
    required = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST", "CRS_DEP_TIME", "DAY_OF_WEEK", "DISTANCE"]
    missing = [c for c in required if c not in d.columns]
    if missing:
        raise ValueError("CSV缺少必要字段：" + "、".join(missing))
    d = d.reset_index(drop=True)
    for c in ["CRS_DEP_TIME", "DAY_OF_WEEK", "DISTANCE"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=required).copy()
    d = d[(d["CRS_DEP_TIME"] >= 0) & (d["CRS_DEP_TIME"] <= 2359) &
          (d["DAY_OF_WEEK"].between(1, 7)) & (d["DISTANCE"] > 0)]
    d["CRS_DEP_TIME"] = d["CRS_DEP_TIME"].astype(int)
    d["DAY_OF_WEEK"] = d["DAY_OF_WEEK"].astype(int)
    return d.reset_index(drop=True)

def score_flights(raw, model, threshold_mode):
    d = normalize_upload(raw)
    x = make_model_frame(d)
    probs = model.predict_proba(x)[:, 1]
    d["预测延误概率"] = probs
    d["计划起飞小时"] = (d["CRS_DEP_TIME"] // 100).astype(int)
    d["起飞时段"] = d["计划起飞小时"].map(period_of_hour)
    if threshold_mode == "分时段阈值":
        d["本次判定阈值"] = d["起飞时段"].map(PERIOD_THRESHOLDS)
    else:
        d["本次判定阈值"] = GLOBAL_THRESHOLD
    d["预警判定"] = np.where(d["预测延误概率"] >= d["本次判定阈值"], "建议预警", "暂不预警")
    d["风险等级"] = np.select(
        [d["预测延误概率"] < RISK_LOW, d["预测延误概率"] < RISK_HIGH],
        ["低风险", "中风险"], default="高风险")
    return d

def show_metrics():
    metrics_path = ROOT / "results" / "metrics_test.csv"
    if metrics_path.exists():
        m = pd.read_csv(metrics_path)
        order = ["XGBoost", "RandomForest", "Logistic", "KNN"]
        m["_order"] = m["model"].map({v:i for i,v in enumerate(order)})
        m = m.sort_values("_order").drop(columns="_order")
        st.dataframe(m, use_container_width=True, hide_index=True)
        st.caption("数据来源：成员C测试集结果文件。阈值在验证集选择并冻结；测试集仅用于最终评价。")
    else:
        st.info("未找到测试集指标文件。")

try:
    model = load_model()
except Exception as e:
    st.error(f"模型加载失败：{e}")
    st.stop()

st.title("✈️ 航班延误智能预警平台")
st.markdown("**基于计划航班信息的起飞延误风险预测**  ·  XGBoost · 2025年7月BTS样本")
st.info("预测目标：起飞延误是否超过15分钟。平台只使用起飞前可获得的计划信息，不使用实际起飞时间、实际延误等事后字段。")

with st.sidebar:
    st.header("预警设置")
    threshold_mode = st.radio("阈值策略", ["全局阈值", "分时段阈值"], index=0,
        help="全局阈值0.235；分时段阈值来自论文第5.6节，在验证集确定。")
    st.metric("当前全局阈值", f"{GLOBAL_THRESHOLD:.3f}")
    with st.expander("查看分时段阈值"):
        for k, v in PERIOD_THRESHOLDS.items():
            st.write(f"{k}时：**{v:.3f}**")
    st.caption("风险等级：低风险 <0.15；中风险 0.15–<0.30；高风险 ≥0.30。风险分级与预警阈值是两套不同规则。")

tab1, tab2, tab3 = st.tabs(["单航班预测", "批量航班预警", "模型表现与说明"])

# ==========================================
# Tab 1：单航班预测
# ==========================================

# ==========================================
# Tab 1：单航班预测
# ==========================================

with tab1:

    st.subheader("单航班风险预测")
        # ==========================================
    # 航空公司名称及代码
    # ==========================================

    CHINA_AIRLINES = {
        "CA": "中国国际航空",
        "MU": "中国东方航空",
        "CZ": "中国南方航空",
        "3U": "四川航空",
        "HU": "海南航空",
        "ZH": "深圳航空",
        "MF": "厦门航空",
        "SC": "山东航空",
        "9C": "春秋航空",
        "HO": "吉祥航空",
        "GS": "天津航空",
        "GJ": "长龙航空",
        "KN": "中国联合航空",
        "TV": "西藏航空",
        "EU": "成都航空",
        "JD": "首都航空",
        "NS": "河北航空",
        "KY": "昆明航空",
        "DR": "瑞丽航空",
        "QW": "青岛航空",
        "DZ": "东海航空",
        "GX": "北部湾航空",
        "FU": "福州航空",
        "BK": "奥凯航空",
        "JR": "幸福航空",
        "LT": "龙江航空"
    }

    INTERNATIONAL_AIRLINES = {
        "AA": "American Airlines",
        "DL": "Delta Air Lines",
        "UA": "United Airlines",
        "WN": "Southwest Airlines",
        "AS": "Alaska Airlines",
        "B6": "JetBlue Airways",
        "NK": "Spirit Airlines",
        "F9": "Frontier Airlines",
        "G4": "Allegiant Air",
        "HA": "Hawaiian Airlines",
        "AC": "Air Canada",
        "BA": "British Airways",
        "AF": "Air France",
        "LH": "Lufthansa",
        "EK": "Emirates",
        "QR": "Qatar Airways",
        "SQ": "Singapore Airlines",
        "NH": "All Nippon Airways",
        "JL": "Japan Airlines",
        "KE": "Korean Air",
        "OZ": "Asiana Airlines",
        "CX": "Cathay Pacific",
        "QF": "Qantas Airways",
        "TK": "Turkish Airlines",
        "KL": "KLM",
        "VS": "Virgin Atlantic"
    }

    def airline_label(code):
        if code in CHINA_AIRLINES:
            return f"{CHINA_AIRLINES[code]}（{code}）"
        return f"{INTERNATIONAL_AIRLINES[code]}（{code}）"

    airline_codes = (
        list(CHINA_AIRLINES.keys())
        + list(INTERNATIONAL_AIRLINES.keys())
    )
    # ==========================================
    # 一、国内机场中文名称
    # ==========================================

    CHINA_AIRPORT_NAMES = {
        "PEK": "北京首都国际机场",
        "PKX": "北京大兴国际机场",
        "PVG": "上海浦东国际机场",
        "SHA": "上海虹桥国际机场",
        "CAN": "广州白云国际机场",
        "SZX": "深圳宝安国际机场",
        "CTU": "成都双流国际机场",
        "TFU": "成都天府国际机场",
        "CKG": "重庆江北国际机场",
        "HGH": "杭州萧山国际机场",
        "NKG": "南京禄口国际机场",
        "WUH": "武汉天河国际机场",
        "XIY": "西安咸阳国际机场",
        "KMG": "昆明长水国际机场",
        "XMN": "厦门高崎国际机场",
        "FOC": "福州长乐国际机场",
        "CSX": "长沙黄花国际机场",
        "CGO": "郑州新郑国际机场",
        "TSN": "天津滨海国际机场",
        "DLC": "大连周水子国际机场",
        "SHE": "沈阳桃仙国际机场",
        "HRB": "哈尔滨太平国际机场",
        "URC": "乌鲁木齐天山国际机场",
        "LXA": "拉萨贡嘎国际机场",
        "HAK": "海口美兰国际机场",
        "SYX": "三亚凤凰国际机场",
        "TAO": "青岛胶东国际机场",
        "TNA": "济南遥墙国际机场",
        "NNG": "南宁吴圩国际机场",
        "KWE": "贵阳龙洞堡国际机场",
        "TYN": "太原武宿国际机场",
        "INC": "银川河东国际机场",
        "XNN": "西宁曹家堡国际机场",
        "YNT": "烟台蓬莱国际机场",
        "JHG": "西双版纳嘎洒国际机场",
        "JJN": "泉州晋江国际机场",
        "HFE": "合肥新桥国际机场",
        "NGB": "宁波栎社国际机场",
        "WNZ": "温州龙湾国际机场",
        "SWA": "揭阳潮汕国际机场",
        "ZUH": "珠海金湾机场",
        "LJG": "丽江三义国际机场",
        "DYG": "张家界荷花国际机场",
        "YIW": "义乌机场",
        "MIG": "绵阳南郊机场",
        "YCU": "运城张孝机场",
        "LYA": "洛阳北郊机场"
    }

    # ==========================================
    # 二、机场名称显示函数
    # ==========================================

    def airport_label(code):
        airport = airports[code]

        if code in CHINA_AIRPORT_NAMES:
            name = CHINA_AIRPORT_NAMES[code]
        else:
            name = airport["name"]

        return f"{name}（{code}）"

    # ==========================================
    # 三、航班基本信息
    # ==========================================

    st.markdown("### ✈️ 航班基本信息")

    c1, c2, c3 = st.columns(3)

    with c1:
        airline = st.selectbox(
            "航空公司",
            options=airline_codes,
            index=airline_codes.index("CA"),
            format_func=airline_label
        )

    # 国内机场优先显示，其他国际机场按代码排序
    china_codes = [
        code for code in CHINA_AIRPORT_NAMES
        if code in airports
    ]

    international_codes = [
        code for code in airports.keys()
        if code not in CHINA_AIRPORT_NAMES
    ]

    airport_codes = china_codes + sorted(international_codes)

    # 默认出发和到达机场
    default_origin = (
        "PVG" if "PVG" in airport_codes
        else airport_codes[0]
    )

    default_dest = (
        "CAN" if "CAN" in airport_codes
        else airport_codes[-1]
    )

    with c2:
        origin = st.selectbox(
            "出发机场",
            options=airport_codes,
            index=airport_codes.index(default_origin),
            format_func=airport_label
        )

    with c3:
        dest = st.selectbox(
            "到达机场",
            options=airport_codes,
            index=airport_codes.index(default_dest),
            format_func=airport_label
        )

    # ==========================================
    # 四、航班计划信息
    # ==========================================

    st.markdown("### 📅 航班计划信息")

    c1, c2, c3 = st.columns(3)

    with c1:
        flight_date = st.date_input(
            "计划起飞日期",
            value=date(2025, 7, 15),
            min_value=date(2000, 1, 1),
            max_value=date(2035, 12, 31)
        )

    with c2:
        dep_time = st.time_input(
            "计划起飞时间"
        )

    with c3:
        if origin != dest:

            distance = calculate_distance(
                origin,
                dest
            )

            st.metric(
                "自动测算航段距离",
                f"{distance:,.1f} 英里"
            )

            st.caption(
                f"约 {distance / 0.621371:,.1f} 公里"
            )

        else:
            distance = 0.0

            st.error(
                "出发机场和到达机场不能相同，请重新选择。"
            )

    st.info(
        "航段距离根据机场经纬度计算，"
        "采用球面直线距离，并非实际飞行航路距离。"
    )

    st.markdown("---")

    # ==========================================
    # 五、执行航班风险预测
    # ==========================================

    if st.button(
        "预测该航班风险",
        type="primary",
        use_container_width=True
    ):

        if origin == dest:

            st.error(
                "出发机场和到达机场不能相同，请重新选择。"
            )

        elif not airline.strip():

            st.error(
                "请输入航空公司代码。"
            )

        else:

            dow = flight_date.isoweekday()

            raw = pd.DataFrame([{
                "OP_UNIQUE_CARRIER": airline.strip().upper(),
                "ORIGIN": origin.strip().upper(),
                "DEST": dest.strip().upper(),
                "CRS_DEP_TIME": (
                    dep_time.hour * 100
                    + dep_time.minute
                ),
                "DAY_OF_WEEK": dow,
                "DISTANCE": distance,
                "DAY_OF_MONTH": flight_date.day,
                "MONTH": flight_date.month,
            }])

            try:

                out = score_flights(
                    raw,
                    model,
                    threshold_mode
                ).iloc[0]

                p = float(
                    out["预测延误概率"]
                )

                st.markdown(
                    "### 📊 延误风险预测结果"
                )

                a, b, c = st.columns(3)

                a.metric(
                    "预测延误概率",
                    f"{p:.1%}"
                )

                b.metric(
                    "风险等级",
                    str(out["风险等级"])
                )

                c.metric(
                    "预警判定",
                    str(out["预警判定"])
                )

                st.progress(
                    min(max(p, 0.0), 1.0)
                )

                st.write(
                    f"起飞时段：**{out['起飞时段']}**"
                    f"　｜　本次判定阈值："
                    f"**{out['本次判定阈值']:.3f}**"
                )

                if out["预警判定"] == "建议预警":

                    st.warning(
                        "该航班达到当前预警阈值，"
                        "建议纳入重点关注名单。"
                    )

                else:

                    st.success(
                        "该航班未达到当前预警阈值；"
                        "这不代表航班一定准点。"
                    )

                st.caption(
                    "结果是统计模型给出的风险估计，"
                    "不是确定性结论，也不替代航空运行控制人员判断。"
                )

                st.caption(
                    "注意：当前模型主要基于美国 BTS 航班数据训练，"
                    "中国机场的预测结果尚不能视为经过充分验证的结果。"
                )

            except Exception as e:

                st.error(
                    f"预测失败，请检查输入字段：{e}"
                )
# ==========================================
# Tab 2：批量航班预测
# 从这里开始保留你原来的代码
# ==========================================

with tab2:
    st.subheader("批量航班预测与预警清单")
    st.write("上传CSV，平台将逐行计算延误概率、风险等级及预警判定。")
    st.markdown("必需列：`OP_UNIQUE_CARRIER, ORIGIN, DEST, CRS_DEP_TIME, DAY_OF_WEEK, DISTANCE`。可直接使用成员C交付包中的 `flight_test_new.csv` 或同结构数据。")
    uploaded = st.file_uploader("上传航班CSV文件", type=["csv"])
    if uploaded is not None:
        try:
            raw = pd.read_csv(uploaded, low_memory=False)
            if len(raw) > 100000:
                st.warning("文件超过10万行，浏览器端处理可能较慢；建议分批上传。")
            result = score_flights(raw, model, threshold_mode)
            st.success(f"完成预测：有效航班 {len(result):,} 条。")
            a,b,c,d = st.columns(4)
            a.metric("航班数", f"{len(result):,}")
            a2 = (result["预警判定"] == "建议预警").sum()
            b.metric("建议预警", f"{a2:,}", f"{a2/len(result):.1%}")
            c.metric("高风险航班", f"{(result['风险等级']=='高风险').sum():,}")
            d.metric("平均预测概率", f"{result['预测延误概率'].mean():.1%}")
            st.dataframe(result.head(500), use_container_width=True, hide_index=True)
            csv_bytes = result.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button("下载完整预测结果CSV", data=csv_bytes,
                file_name="航班延误预警结果.csv", mime="text/csv", type="primary")
            st.bar_chart(result["风险等级"].value_counts().reindex(["低风险","中风险","高风险"]).fillna(0))
        except Exception as e:
            st.error(f"文件处理失败：{e}")

with tab3:
    st.subheader("模型测试集表现")
    show_metrics()
    st.markdown("""
**平台采用的核心模型：XGBoost**

- 测试集AUC：0.7253；PR-AUC：0.4007；Brier：0.1389。
- 验证集选定全局阈值：0.235；对应测试集召回率：0.5493，F1：0.4414。
- 分时段阈值：00–04时0.290、05–08时0.110、09–12时0.170、13–17时0.245、18–23时0.335。
- 三级风险边界：低风险 `<0.15`；中风险 `0.15–<0.30`；高风险 `≥0.30`。
""")
    st.warning("""
**使用边界与注意事项**

1. 训练样本为美国BTS 2025年7月数据，模型泛化到其他月份、国家或机场时需谨慎。
2. 模型特征仅含计划起飞时间、星期、承运人、出发/到达机场和距离；未纳入天气、机场流量控制、前序航班状态。
3. 测试集采用同月分层随机划分；论文指出按日期切分后AUC约下降0.009–0.013，线上表现可能低于随机划分测试结果。
4. 本平台是课程论文演示原型，不连接实时航班数据，不提供真实航班状态，也不替代人工决策。
5. 预测概率与预警阈值不是同一概念；风险等级用于分层展示，阈值用于触发预警。
""")
    st.caption("数据及模型：课程论文《基于概率统计与机器学习的航班延误预测研究》及成员C机器学习模块交付包。")
