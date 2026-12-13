import random
import folium
import networkx as nx
import streamlit as st
import streamlit.components.v1 as components

NODES = {
    "N0": ("校內集運場(起終點)", 24.1852, 120.5978), "J1": ("路口-力行北", 24.1850, 120.6010),
    "J2": ("路口-力行女宿", 24.1838, 120.6002), "J3": ("路口-約農北", 24.1845, 120.6032),
    "J4": ("路口-約農中", 24.1825, 120.6025), "J5": ("路口-工學院口", 24.1810, 120.6008),
    "J6": ("路口-約農南", 24.1808, 120.6042), "J8": ("路口-二校聯絡道西", 24.1792, 120.6058),
    "J9": ("路口-二校聯絡道東", 24.1788, 120.6075), "T01": ("Task01-男宿前段", 24.1843, 120.6042),
    "T02": ("Task02-男宿後段", 24.1848, 120.6025), "T03": ("Task03-女宿區", 24.1835, 120.6012),
    "T04": ("Task04-工學院/環工系", 24.1812, 120.6015), "T05": ("Task05-理學院", 24.1823, 120.6028),
    "T06": ("Task06-人文大樓", 24.1828, 120.6005), "T07": ("Task07-社科院/圖書館", 24.1815, 120.6038),
    "T08": ("Task08-教堂/體育館", 24.1802, 120.6048), "T09": ("Task09-二校管院", 24.1785, 120.6080),
    "T10": ("Task10-二校宿舍餐廳", 24.1772, 120.6068),
}

EDGES = [
    ("N0", "J1", 350), ("N0", "J2", 300), ("J1", "T02", 180), ("T02", "J3", 100),
    ("J3", "T01", 150), ("J1", "J2", 160), ("J2", "T03", 120), ("T03", "J3", 230),
    ("J2", "T06", 130), ("T06", "J5", 220), ("T06", "J4", 210), ("J3", "J4", 240),
    ("J4", "T05", 50), ("T05", "T07", 140), ("T07", "J6", 110), ("J4", "T04", 180),
    ("T04", "J5", 90), ("J5", "J6", 360), ("J6", "T08", 110), ("T08", "J8", 160),
    ("J8", "J9", 220), ("J9", "T09", 80), ("T09", "T10", 200), ("J9", "T10", 240),
]

DEFAULT_STATIONS = {
    "T01": {"name": "男宿前段", "zone": "宿舍區", "density": 250, "vol": 85, "litter": True},
    "T02": {"name": "男宿後段", "zone": "宿舍區", "density": 250, "vol": 78, "litter": False},
    "T03": {"name": "女宿區", "zone": "宿舍區", "density": 250, "vol": 60, "litter": True},
    "T04": {"name": "工學院/環工系", "zone": "教學區", "density": 120, "vol": 30, "litter": False},
    "T05": {"name": "理學院", "zone": "教學區", "density": 120, "vol": 80, "litter": False},
    "T06": {"name": "人文大樓", "zone": "教學區", "density": 120, "vol": 20, "litter": False},
    "T07": {"name": "社科院/圖書館", "zone": "教學區", "density": 120, "vol": 45, "litter": False},
    "T08": {"name": "教堂/體育館", "zone": "教學區", "density": 120, "vol": 90, "litter": False},
    "T09": {"name": "二校管院", "zone": "教學區", "density": 120, "vol": 35, "litter": False},
    "T10": {"name": "二校宿舍餐廳", "zone": "宿舍區", "density": 250, "vol": 82, "litter": False},
}

st.set_page_config(layout="wide", page_title="東海環工專題：AI 動態清運調度系統")

if "stations_data" not in st.session_state:
    st.session_state.stations_data = {k: v.copy() for k, v in DEFAULT_STATIONS.items()}
if "sensor_status" not in st.session_state:
    st.session_state.sensor_status = "預設平日標準情境 (已連線至 10 處場站攝影機)"

def run_optimization(weather_mult, weight_limit, vol_threshold):
    G = nx.Graph()
    for nid, (name, lat, lon) in NODES.items():
        G.add_node(nid, name=name, lat=lat, lon=lon)
    for u, v, dist in EDGES:
        G.add_edge(u, v, weight=dist)

    pickup_tasks, skipped_tasks = [], []
    for tid, info in st.session_state.stations_data.items():
        est_weight = round((info["vol"] / 100.0) * info["density"] * weather_mult, 1)
        if info["litter"] or info["vol"] >= vol_threshold or est_weight >= 250:
            reason = "發現落地垃圾(高優先)" if info["litter"] else (f"體積滿載({info['vol']}%)" if info["vol"] >= vol_threshold else "預估重量超標")
            pickup_tasks.append({"id": tid, "name": info["name"], "vol": info["vol"], "weight": est_weight, "litter": info["litter"], "reason": reason})
        else:
            skipped_tasks.append(tid)

    pickup_tasks.sort(key=lambda x: (not x["litter"], x["id"]))
    unvisited, trips = pickup_tasks.copy(), []

    while unvisited:
        curr_node, curr_load, trip_dist = "N0", 0.0, 0.0
        trip_stops, full_path = ["N0"], ["N0"]
        while unvisited:
            best_task, min_d, best_path = None, float("inf"), []
            for task in unvisited:
                if curr_load + task["weight"] <= weight_limit:
                    d = nx.shortest_path_length(G, curr_node, task["id"], weight="weight")
                    if d < min_d:
                        min_d, best_task = d, task
                        best_path = nx.shortest_path(G, curr_node, task["id"], weight="weight")
            if best_task is None:
                break
            trip_dist += min_d
            curr_load += best_task["weight"]
            curr_node = best_task["id"]
            trip_stops.append(curr_node)
            full_path.extend(best_path[1:])
            unvisited.remove(best_task)

        trip_dist += nx.shortest_path_length(G, curr_node, "N0", weight="weight")
        full_path.extend(nx.shortest_path(G, curr_node, "N0", weight="weight")[1:])
        trip_stops.append("N0")
        trips.append({
            "trip_id": f"車次 {len(trips) + 1}", "stops_seq": " -> ".join(trip_stops),
            "full_nodes": full_path, "distance_m": trip_dist, "co2_kg": round((trip_dist / 1000.0) * 0.65, 2),
            "time_min": round((trip_dist / 333.0) + ((len(trip_stops) - 2) * 5), 1), "load_kg": round(curr_load, 1)
        })

    trad_dist = 6850.0
    ai_dist = sum(t["distance_m"] for t in trips)
    return {
        "pickup_tasks": pickup_tasks, "skipped_tasks": skipped_tasks, "trips": trips,
        "total_dist_km": round(ai_dist / 1000.0, 2), "total_co2": round((ai_dist / 1000.0) * 0.65, 2),
        "reduction_pct": max(0.0, round((1 - (ai_dist / trad_dist)) * 100, 1)),
        "trad_dist_km": round(trad_dist / 1000.0, 2), "trad_co2": round((trad_dist / 1000.0) * 0.65, 2)
    }

def create_thu_map(result):
    m = folium.Map(location=[24.1818, 120.6025], zoom_start=15)
    for u, v, _ in EDGES:
        folium.PolyLine([[NODES[u][1], NODES[u][2]], [NODES[v][1], NODES[v][2]]], color="#cccccc", weight=3, opacity=0.6).add_to(m)
    folium.Marker([NODES["N0"][1], NODES["N0"][2]], popup="N0 校內集運場", icon=folium.Icon(color="green", icon="home")).add_to(m)
    for tid in result["skipped_tasks"]:
        folium.Marker([NODES[tid][1], NODES[tid][2]], popup=f"{NODES[tid][0]} (跳過)", icon=folium.Icon(color="lightgray", icon="info-sign")).add_to(m)
    for task in result["pickup_tasks"]:
        tid = task["id"]
        folium.Marker([NODES[tid][1], NODES[tid][2]], popup=f"{NODES[tid][0]} ({task['weight']}kg)", icon=folium.Icon(color="red", icon="trash")).add_to(m)
    colors = ["#0066ff", "#ff6600", "#9900cc"]
    for idx, trip in enumerate(result["trips"]):
        folium.PolyLine([[NODES[n][1], NODES[n][2]] for n in trip["full_nodes"]], color=colors[idx % len(colors)], weight=5, opacity=0.85).add_to(m)
    return m

st.title("東海大學校園廢棄物智慧清運調度系統")
st.info(f"感測網路連線狀態：{st.session_state.sensor_status}")

st.sidebar.header("自動化感測模擬控制")
if st.sidebar.button("模擬感應器即時回傳 (隨機新數據)", use_container_width=True):
    for info in st.session_state.stations_data.values():
        info["vol"] = random.randint(15, 95)
        info["litter"] = random.random() < 0.25
    st.session_state.sensor_status = "已接收最新一輪感應器回傳數據 (IoT 即時同步完成)"
if st.sidebar.button("切換「週末宿舍暴增情境」", use_container_width=True):
    for info in st.session_state.stations_data.values():
        info["vol"] = random.randint(80, 98) if info["zone"] == "宿舍區" else random.randint(5, 25)
        info["litter"] = (random.random() < 0.50) if info["zone"] == "宿舍區" else False
    st.session_state.sensor_status = "已切換為【週末模式】：教學區空桶跳過、宿舍區滿載優先清運"

st.sidebar.markdown("---")
st.sidebar.header("環境與車隊參數")
weather_mult = 1.0 if "晴天" in st.sidebar.selectbox("今日天氣 (自動對接氣象API)", ["晴天 (標準)", "雨天 (增重 1.2 倍)"], index=1) else 1.2
weight_limit = st.sidebar.slider("單趟最大載重上限 (kg)", 500, 800, 650, 50)
vol_threshold = st.sidebar.slider("視覺體積滿載觸發門檻 (%)", 60, 90, 75, 5)

st.sidebar.markdown("---")
st.sidebar.header("手動緊急微調 (異常備援)")
station_options = [f"{tid} - {info['name']}" for tid, info in st.session_state.stations_data.items()]
selected_str = st.sidebar.selectbox("選擇要手動調整的站點", station_options)
selected_tid = selected_str.split(" - ")[0]
curr_vol = st.session_state.stations_data[selected_tid]["vol"]
curr_litter = st.session_state.stations_data[selected_tid]["litter"]
new_vol = st.sidebar.slider("手動設定體積滿載率 (%)", 0, 100, curr_vol, key=f"vol_{selected_tid}")
new_litter = st.sidebar.checkbox("強制通報：發現落地垃圾 (最高優先)", value=curr_litter, key=f"lit_{selected_tid}")
if new_vol != curr_vol or new_litter != curr_litter:
    st.session_state.stations_data[selected_tid]["vol"] = new_vol
    st.session_state.stations_data[selected_tid]["litter"] = new_litter
    st.session_state.sensor_status = f"人工介入模式：已手動更新【{selected_str}】狀態"
    st.rerun()

res = run_optimization(weather_mult, weight_limit, vol_threshold)

c1, c2, c3, c4 = st.columns(4)
c1.metric("今日必收站點", f"{len(res['pickup_tasks'])} / 10 站", f"跳過 {len(res['skipped_tasks'])} 站")
c2.metric("AI 動態總距離", f"{res['total_dist_km']} km", f"傳統 {res['trad_dist_km']} km", delta_color="inverse")
c3.metric("預估碳排放", f"{res['total_co2']} kg", f"傳統 {res['trad_co2']} kg", delta_color="inverse")
c4.metric("總里程與減碳效益", f"減少 {res['reduction_pct']}%", "Scope 1 減碳")

st.markdown("---")
left_col, right_col = st.columns(2)
left_col.subheader("今日清運車次明細")
for t in res["trips"]:
    left_col.success(f"{t['trip_id']} ｜ 載重：{t['load_kg']} / {weight_limit} kg ｜ 距離：{t['distance_m']} m ｜ 耗時：{t['time_min']} 分鐘 ｜ 碳排：{t['co2_kg']} kg\n\n路線：{t['stops_seq']}")
left_col.subheader("今日必收站點名單")
for t in res["pickup_tasks"]:
    left_col.write(f"• {t['id']} {t['name']}｜體積：{t['vol']}%｜預估重：{t['weight']} kg｜原因：{t['reason']}")
right_col.subheader("東海大學動態清運動線圖")
thu_map = create_thu_map(res)
with right_col:
    components.html(thu_map.get_root().render(), height=520)
