import os
import json
import time
import random
from collections import OrderedDict, defaultdict, deque
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn

st.set_page_config(
    page_title="Enhanced Double-DQN Intelligent Web Cache",
    page_icon="⚡",
    layout="wide"
)

RESULTS_DIR = "results_final"
MODEL_PATH = os.path.join(RESULTS_DIR, "enhanced_dqn_final.pth")
TRAFFIC_MODEL_PATH = os.path.join(RESULTS_DIR, "traffic_predictor_final.pkl")
META_PATH = os.path.join(RESULTS_DIR, "training_metadata_final.json")

ACTION_LABELS = {
    0: "Action 0: Conservative (Bypass >112 KB, Tight Resize)",
    1: "Action 1: Balanced (Bypass >224 KB, Elastic Resize)",
    2: "Action 2: Aggressive (Bypass >112 KB, Proactive Expand)"
}


# --- EXACT PYTORCH ARCHITECTURE MATCHING enhanced_dqn_final.pth ---
class QNetwork(nn.Module):
    def __init__(self, state_dim: int = 8, action_dim: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

    def forward(self, x):
        return self.net(x)


@st.cache_resource
def load_trained_models():
    """Loads the real trained PyTorch Double-DQN and Ridge Regression predictor."""
    dqn_net = QNetwork(state_dim=8, action_dim=3)
    dqn_loaded = False
    if os.path.exists(MODEL_PATH):
        dqn_net.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        dqn_net.eval()
        dqn_loaded = True

    ridge_model = None
    ridge_loaded = False
    if os.path.exists(TRAFFIC_MODEL_PATH):
        ridge_model = joblib.load(TRAFFIC_MODEL_PATH)
        ridge_loaded = True

    meta = {}
    if os.path.exists(META_PATH):
        with open(META_PATH, "r") as f:
            meta = json.load(f)

    return dqn_net, dqn_loaded, ridge_model, ridge_loaded, meta


@st.cache_data
def generate_catalog(n_products: int = 120):
    rng = random.Random(42)
    templates = {
        "Electronics": ["Wireless Headphones", "Gaming Keyboard", "4K Smart TV", "5G Smartphone", "Gaming Laptop", "Bluetooth Speaker", "Smartwatch", "USB-C Hub", "Webcam HD", "SSD 1TB"],
        "Fashion": ["Running Shoes", "Denim Jacket", "Cotton Polo", "Sports Hoodie", "Leather Belt", "Sunglasses", "Backpack Pro", "Casual Sneakers", "Formal Shirt", "Analog Watch"],
        "Home": ["LED Desk Lamp", "Air Purifier", "Memory Foam Pillow", "Vacuum Cleaner", "Wall Clock", "Curtain Set", "Study Table", "Ergonomic Chair", "Room Heater", "Smart Bulb"],
        "Kitchen": ["Coffee Maker", "Air Fryer", "Blender Pro", "Electric Kettle", "Non-Stick Pan", "Toaster 2-Slice", "Water Purifier", "Dinner Set", "Spice Rack", "Pressure Cooker"],
        "Sports": ["Yoga Mat", "Dumbbell Set", "Cricket Bat", "Badminton Racket", "Cycling Helmet", "Gym Gloves", "Skipping Rope", "Football Pro", "Resistance Bands", "Water Bottle"],
        "Books": ["Deep Learning Guide", "Python Mastery", "System Design", "Clean Code", "Data Structures", "Cloud Computing", "AI Fundamentals", "Web Performance", "SQL Cookbook", "Linux Basics"],
    }
    editions = ["Lite", "Standard", "Pro", "Max", "Ultra", "2026 Edition"]
    products, idx = [], 1
    while len(products) < n_products:
        for cat, items in templates.items():
            for base in items:
                if len(products) >= n_products:
                    break
                products.append({
                    "id": f"P{idx:03d}",
                    "name": f"{base} {editions[(idx - 1) % len(editions)]}",
                    "category": cat,
                    "price": f"₹{rng.randint(499, 69999):,}",
                    "size_kb": round(rng.uniform(25.0, 240.0), 1),
                    "db_ms": round(rng.uniform(110.0, 280.0), 1),
                })
                idx += 1
    return products


PRODUCTS = generate_catalog(120)


class LiveDQNCacheServer:
    """
    Live Web Server powered by the real saved Double-DQN (.pth) and Ridge Regression (.pkl).
    Storefront capacity is scaled 1:100 from the 95-135 MB experiment (950-1350 KB)
    so 120 products visibly trigger admissions, priority evictions, and dynamic resizing.
    """
    def __init__(self, dqn_net, ridge_model, meta):
        self.dqn_net = dqn_net
        self.ridge_model = ridge_model
        enh_meta = meta.get("enhanced_dqn", {})
        self.mean_rps = float(enh_meta.get("train_mean_rps", 133.81))
        self.low_thresh = float(enh_meta.get("low_rps_thresh", 125.0))
        self.high_thresh = float(enh_meta.get("high_rps_thresh", 142.0))

        # Scaled 95-135 MB -> 950-1350 KB (exact same ratio as training)
        self.min_cap_kb = 950.0
        self.base_cap_kb = 1000.0
        self.max_cap_kb = 1350.0
        self.capacity_kb = self.base_cap_kb
        self.used_kb = 0.0
        self.clock_L = 0.0

        self.cache = OrderedDict()
        self.freq = defaultdict(int)
        self.hits = 0
        self.misses = 0
        self.db_requests = 0
        self.evictions_total = 0
        self.bypassed_total = 0
        self.total_latency = 0.0
        self.logs = []

        # Observed traffic buffer (last 5 seconds of RPS for Ridge Regression lag_1..lag_5)
        self.rps_history = deque([118.0, 122.0, 119.0, 125.0, 121.0], maxlen=5)
        self.current_rps = 121.0
        self.predicted_rps = self._predict_next_rps()
        self.prediction_error = round(self.current_rps - self.predicted_rps, 2)
        self.traffic_level = self._classify_traffic(self.predicted_rps)

        # Rolling window stats for the exact 8-feature DQN state
        self.win_hits = deque(maxlen=50)
        self.win_lats = deque(maxlen=50)
        self.win_saved = deque(maxlen=50)
        self.win_repeats = deque(maxlen=50)
        self.win_sizes = deque(maxlen=50)

        self.last_state = np.zeros(8, dtype=np.float32)
        self.last_q_values = [0.0, 0.0, 0.0]
        self.last_action = 1
        self.last_priority = 0.0
        self.last_resize_event = f"Initialized at {self.capacity_kb:.0f} KB (Scaled 100 MB baseline)"

    def _predict_next_rps(self) -> float:
        if self.ridge_model is None:
            return float(np.mean(self.rps_history))
        lags = list(self.rps_history)[::-1]  # lag_1 is most recent
        feat_df = pd.DataFrame([{
            "lag_1": lags[0], "lag_2": lags[1], "lag_3": lags[2],
            "lag_4": lags[3], "lag_5": lags[4],
            "roll_mean_5": float(np.mean(lags)),
            "roll_std_5": float(np.std(lags, ddof=1)) if len(lags) > 1 else 0.0
        }])
        pred = float(np.clip(self.ridge_model.predict(feat_df)[0], 1.0, None))
        return round(pred, 2)

    def _classify_traffic(self, pred_rps: float) -> str:
        if pred_rps >= self.high_thresh:
            return "HIGH"
        elif pred_rps <= self.low_thresh:
            return "LOW"
        return "NORMAL"

    def update_observed_traffic(self, observed_rps: float):
        """Feeds real observed RPS into the Ridge Regression predictor."""
        self.current_rps = round(float(observed_rps), 2)
        self.prediction_error = round(self.current_rps - self.predicted_rps, 2)
        self.rps_history.append(self.current_rps)
        self.predicted_rps = self._predict_next_rps()
        self.traffic_level = self._classify_traffic(self.predicted_rps)

    def _build_8d_state(self) -> np.ndarray:
        n = max(len(self.win_hits), 1)
        hr = sum(self.win_hits) / n
        avg_lat_norm = min((sum(self.win_lats) / n) / 200.0, 1.0)
        fill_ratio = min(self.used_kb / max(self.capacity_kb, 1.0), 1.0)
        repeat_rate = sum(self.win_repeats) / n
        avg_size_norm = min((sum(self.win_sizes) / n) / 100.0, 1.0)
        pred_ratio = min(self.predicted_rps / (2.0 * self.mean_rps), 1.0)
        cap_ratio = self.capacity_kb / self.max_cap_kb
        lat_saved_norm = min((sum(self.win_saved) / n) / 50.0, 1.0)
        return np.array([hr, avg_lat_norm, fill_ratio, repeat_rate, avg_size_norm, pred_ratio, cap_ratio, lat_saved_norm], dtype=np.float32)

    def _infer_dqn_action(self):
        state = self._build_8d_state()
        self.last_state = state
        with torch.no_grad():
            q_vals = self.dqn_net(torch.tensor(state, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
        action = int(np.argmax(q_vals))
        self.last_q_values = [round(float(q), 4) for q in q_vals]
        self.last_action = action
        return action

    def _compute_priority(self, prod_id: str, size_kb: float, db_ms: float) -> float:
        # Standardized GDSF Priority Formula (identical to Stage 2 training)
        freq_val = self.freq[prod_id]
        lat_factor = 1.0 + 0.15 * min(max(db_ms, 50.0) / 500.0, 1.0)
        traffic_boost = 1.0 + 0.15 * min(self.predicted_rps / self.mean_rps, 1.5)
        size_cost = np.log2(max(size_kb, 1.0) + 2.0)
        return round(float(self.clock_L + (freq_val * lat_factor * traffic_boost) / size_cost), 3)

    def _evict_lowest_priority(self):
        evict_id = min(self.cache.keys(), key=lambda k: self.cache[k]["priority"])
        evicted = self.cache.pop(evict_id)
        self.used_kb -= evicted["size_kb"]
        self.clock_L = evicted["priority"]
        self.evictions_total += 1
        return evicted["name"]

    def _apply_dynamic_resize(self, action: int):
        old_cap = self.capacity_kb
        if self.predicted_rps >= self.high_thresh:
            target_kb = 1350.0 if action in (1, 2) else 1200.0
        elif self.predicted_rps <= self.low_thresh:
            target_kb = 950.0 if action == 0 else 1000.0
        else:
            target_kb = 1150.0 if action == 2 else 1050.0

        self.capacity_kb = float(np.clip(target_kb, self.min_cap_kb, self.max_cap_kb))
        evicted_resize = 0
        while self.used_kb > self.capacity_kb and self.cache:
            self._evict_lowest_priority()
            evicted_resize += 1

        if self.capacity_kb != old_cap:
            verb = "Expanded" if self.capacity_kb > old_cap else "Shrunk"
            self.last_resize_event = f"{verb}: {old_cap:.0f} KB → {self.capacity_kb:.0f} KB (Pred: {self.predicted_rps} req/s, {self.traffic_level}, {evicted_resize} evicted)"

    def request_product(self, prod: dict):
        pid = prod["id"]
        size_kb = prod["size_kb"]
        db_ms = prod["db_ms"]

        # 1. Real PyTorch DQN Inference
        action = self._infer_dqn_action()
        # 2. Traffic + Action Driven Dynamic Resizing
        self._apply_dynamic_resize(action)

        self.freq[pid] += 1
        prio = self._compute_priority(pid, size_kb, db_ms)
        self.last_priority = prio
        evicted_items = []

        if pid in self.cache:
            is_hit = True
            source = "CACHE MEMORY (RAM)"
            latency_ms = 1.5
            saved_ms = db_ms - 1.5
            self.hits += 1
            self.cache.move_to_end(pid)
            self.cache[pid]["priority"] = prio
            self.cache[pid]["hits"] += 1
            outcome = f"HIT (A{action}: Keep)"
        else:
            is_hit = False
            source = "BACKEND DATABASE"
            latency_ms = db_ms
            saved_ms = 0.0
            self.misses += 1
            self.db_requests += 1

            # Selective admission rule from trained DQN action
            bypass = False
            if size_kb > self.capacity_kb:
                bypass = True
            elif self.used_kb + size_kb > self.capacity_kb and self.freq[pid] == 1:
                if (action in (0, 2) and size_kb > 112.0) or (action == 1 and size_kb > 224.0):
                    bypass = True

            if bypass:
                self.bypassed_total += 1
                outcome = f"MISS (A{action}: Bypassed {size_kb} KB)"
            else:
                while self.used_kb + size_kb > self.capacity_kb and self.cache:
                    evicted_items.append(self._evict_lowest_priority())
                self.cache[pid] = {
                    "id": pid, "name": prod["name"], "category": prod["category"],
                    "size_kb": size_kb, "priority": prio, "hits": 1
                }
                self.used_kb += size_kb
                outcome = f"MISS (A{action}: Evict {len(evicted_items)} & Admit)" if evicted_items else f"MISS (A{action}: Admit)"

        self.total_latency += latency_ms
        self.win_hits.append(1 if is_hit else 0)
        self.win_lats.append(latency_ms)
        self.win_saved.append(saved_ms)
        self.win_repeats.append(1 if self.freq[pid] > 1 else 0)
        self.win_sizes.append(size_kb)

        event = {
            "time": time.strftime("%H:%M:%S"),
            "product": f"{pid} - {prod['name']}",
            "cache_hit": is_hit,
            "dqn_action": f"Action {action}",
            "q_values": str(self.last_q_values),
            "outcome": outcome,
            "latency_ms": latency_ms,
            "priority": prio,
            "evicted": ", ".join(evicted_items) if evicted_items else "None",
        }
        self.logs.insert(0, event)
        if len(self.logs) > 200:
            self.logs = self.logs[:200]
        return event


# --- INITIALIZE REAL MODELS ---
dqn_net, dqn_loaded, ridge_model, ridge_loaded, meta = load_trained_models()

if "server" not in st.session_state:
    st.session_state.server = LiveDQNCacheServer(dqn_net, ridge_model, meta)
if "last_event" not in st.session_state:
    st.session_state.last_event = None

st.title("⚡ Enhanced Double-DQN Intelligent Web Cache Management")

# Model Load Status Bar
s1, s2 = st.columns(2)
with s1:
    if dqn_loaded:
        st.success(f"PyTorch Model Loaded: `{MODEL_PATH}` (8-D State → 3 Actions)")
    else:
        st.error(f"Missing `{MODEL_PATH}`! Extract `results_final.zip` into `{RESULTS_DIR}/`.")
with s2:
    if ridge_loaded:
        st.success(f"Ridge Predictor Loaded: `{TRAFFIC_MODEL_PATH}` (Live RPS Inference)")
    else:
        st.error(f"Missing `{TRAFFIC_MODEL_PATH}`! Extract `results_final.zip` into `{RESULTS_DIR}/`.")

tab1, tab2, tab3 = st.tabs([
    "🛒 Live Web Server & Cache Monitor",
    "📊 Training & Model Evaluation",
    "📈 Traffic Prediction & Dynamic Resizing"
])

# ==============================================================================
# TAB 1: LIVE WEB SERVER & CACHE MONITOR
# ==============================================================================
with tab1:
    server = st.session_state.server

    c1, c2, c3 = st.columns([2.5, 1.3, 1])
    with c1:
        sim_rps = st.slider(
            "Observed Storefront Traffic Input (Simulated RPS fed into real Ridge Predictor):",
            min_value=70.0, max_value=190.0, value=float(server.current_rps), step=2.0
        )
        if sim_rps != server.current_rps:
            server.update_observed_traffic(sim_rps)
    with c2:
        if st.button("⚡ Simulate 50 User Requests", width="stretch"):
            weights = [8.0 if i < 15 else 1.0 for i in range(len(PRODUCTS))]
            for _ in range(50):
                # Add slight realistic traffic jitter fed into Ridge predictor
                server.update_observed_traffic(max(70.0, sim_rps + random.uniform(-6.0, 6.0)))
                chosen = random.choices(PRODUCTS, weights=weights, k=1)[0]
                st.session_state.last_event = server.request_product(chosen)
            st.rerun()
    with c3:
        if st.button("🔄 Reset Cache", width="stretch"):
            st.session_state.server = LiveDQNCacheServer(dqn_net, ridge_model, meta)
            st.session_state.last_event = None
            st.rerun()

    # Row 1: Core Metrics
    total_reqs = server.hits + server.misses
    hit_ratio = (server.hits / total_reqs * 100.0) if total_reqs > 0 else 0.0
    avg_lat = (server.total_latency / total_reqs) if total_reqs > 0 else 0.0
    mem_pct = (server.used_kb / server.capacity_kb * 100.0) if server.capacity_kb > 0 else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Cache Hit Ratio", f"{hit_ratio:.1f}%", f"{server.hits}H / {server.misses}M")
    k2.metric("Avg Response Time", f"{avg_lat:.1f} ms")
    k3.metric("Backend DB Requests", f"{server.db_requests}")
    k4.metric("Memory Utilization", f"{mem_pct:.1f}%", f"{server.used_kb:.0f}/{server.capacity_kb:.0f} KB")
    k5.metric("Dynamic Capacity", f"{server.capacity_kb:.0f} KB", f"{server.traffic_level}")

    # Row 2: Real AI Inference Telemetry
    t1, t2, t3, t4, t5 = st.columns(5)
    t1.metric("Observed Traffic", f"{server.current_rps:.1f} req/s")
    t2.metric("Ridge Predicted RPS", f"{server.predicted_rps:.1f} req/s", f"Err: {server.prediction_error:+.1f}")
    t3.metric("Last GDSF Priority", f"{server.last_priority:.3f}")
    t4.metric("Live DQN Action", f"Action {server.last_action}")
    t5.metric("Live Q-Values [A0,A1,A2]", f"{server.last_q_values}")

    st.info(f"**Active DQN Policy:** {ACTION_LABELS[server.last_action]}  |  **Last Resize:** {server.last_resize_event}")

    if st.session_state.last_event:
        ev = st.session_state.last_event
        if ev["cache_hit"]:
            st.success(f"**CACHE HIT: True** | **{ev['product']}** | **{ev['outcome']}** | Latency: **{ev['latency_ms']} ms** | Priority: **{ev['priority']}**")
        else:
            st.error(f"**CACHE HIT: False (Miss)** | **{ev['product']}** | **{ev['outcome']}** | Latency: **{ev['latency_ms']} ms** | Evicted: **{ev['evicted']}**")

    # Storefront (120 Products)
    st.subheader("Web Storefront (120 Products)")
    f1, f2, f3 = st.columns([2, 1.5, 1])
    with f1:
        search_q = st.text_input("Search product by name or ID:", "")
    with f2:
        cats = ["All"] + sorted(list({p["category"] for p in PRODUCTS}))
        sel_cat = st.selectbox("Category:", cats)
    with f3:
        filtered = [p for p in PRODUCTS if (sel_cat == "All" or p["category"] == sel_cat) and (search_q.lower() in p["name"].lower() or search_q.lower() in p["id"].lower())]
        total_pages = max(1, (len(filtered) + 11) // 12)
        page = st.number_input(f"Page (1–{total_pages})", min_value=1, max_value=total_pages, value=1, step=1)

    page_items = filtered[(page - 1) * 12 : page * 12]
    cols = st.columns(4)
    for idx, prod in enumerate(page_items):
        badge = "🟢 In Cache (`True`)" if prod["id"] in server.cache else "⚪ Not Cached (`False`)"
        with cols[idx % 4]:
            with st.container(border=True):
                st.markdown(f"**{prod['id']} — {prod['name']}**")
                st.caption(f"{prod['category']} • {prod['price']} • {prod['size_kb']} KB")
                st.markdown(f"**Cached:** {badge}")
                if st.button("Open Product", key=f"btn_{prod['id']}", width="stretch"):
                    st.session_state.last_event = server.request_product(prod)
                    st.rerun()

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader(f"📦 Current Cache Memory ({len(server.cache)} items | {server.used_kb:.0f}/{server.capacity_kb:.0f} KB)")
        if server.cache:
            st.dataframe(pd.DataFrame(server.cache.values()).sort_values(by="priority", ascending=False), width="stretch", hide_index=True)
        else:
            st.info("Cache is empty. Click a product or simulate requests above.")
    with c_right:
        st.subheader("📜 Live DQN Decision & Eviction Log")
        if server.logs:
            st.dataframe(pd.DataFrame(server.logs[:20]), width="stretch", hide_index=True)
        else:
            st.info("No requests yet.")

# ==============================================================================
# TAB 2: TRAINING & MODEL EVALUATION (EXPERIMENTS A & B)
# ==============================================================================
with tab2:
    enh_meta = meta.get("enhanced_dqn", {})
    st.subheader("🧠 Final Training Telemetry (from `training_metadata_final.json`)")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Status", enh_meta.get("status", "N/A"))
    m2.metric("Episodes", enh_meta.get("episodes_completed", "N/A"))
    m3.metric("Requests Trained", f"{enh_meta.get('total_requests_processed', 0):,}")
    m4.metric("Optimizer Updates", f"{enh_meta.get('optimizer_updates', 0):,}")
    m5.metric("Replay Buffer", f"{enh_meta.get('replay_buffer_size', 0):,} / {enh_meta.get('replay_buffer_capacity', 20000):,}")
    m6.metric("Final Epsilon (ε)", enh_meta.get("final_epsilon", "N/A"))

    hist_path = os.path.join(RESULTS_DIR, "training_history_final.csv")
    if os.path.exists(hist_path):
        hist_df = pd.read_csv(hist_path)
        t_left, t_right = st.columns(2)
        with t_left:
            st.plotly_chart(px.line(hist_df, x="episode", y="total_reward", color="model", markers=True, title="Episode Reward Convergence"), width="stretch")
        with t_right:
            st.plotly_chart(px.line(hist_df, x="episode", y="avg_loss", color="model", markers=True, title="Average Smooth L1 Training Loss"), width="stretch")

    exp_a_path = os.path.join(RESULTS_DIR, "experiment_a_equal_memory.csv")
    exp_b_path = os.path.join(RESULTS_DIR, "experiment_b_dynamic_capacity.csv")
    ts_path = os.path.join(RESULTS_DIR, "all_models_timeseries_final.csv")

    if os.path.exists(exp_a_path) and os.path.exists(exp_b_path):
        exp_a = pd.read_csv(exp_a_path)
        exp_b = pd.read_csv(exp_b_path)

        st.subheader("Experiment A: Fair Equal-Memory Comparison (Strictly 100 MB)")
        st.dataframe(exp_a, width="stretch", hide_index=True)

        st.subheader("Experiment B: Dynamic-Capacity Evaluation (95–135 MB)")
        st.dataframe(exp_b, width="stretch", hide_index=True)

        combined = pd.concat([exp_a, exp_b], ignore_index=True)
        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(px.bar(combined, x="Model", y="Hit Ratio (%)", color="Model", text="Hit Ratio (%)", title="Hit Ratio (%) — Higher is Better"), width="stretch")
        with g2:
            st.plotly_chart(px.bar(combined, x="Model", y="DB Requests", color="Model", text="DB Requests", title="Backend DB Requests — Lower is Better"), width="stretch")

        if os.path.exists(ts_path):
            ts_df = pd.read_csv(ts_path)
            g3, g4 = st.columns(2)
            with g3:
                st.plotly_chart(px.line(ts_df, x="step", y="avg_latency_ms", color="model", title="Avg Response Time (ms) Over 50k Test Requests"), width="stretch")
            with g4:
                st.plotly_chart(px.line(ts_df, x="step", y="memory_util_pct", color="model", title="Memory Utilization (%) Over 50k Test Requests"), width="stretch")
    else:
        st.warning(f"Extract `results_final.zip` into `{RESULTS_DIR}/` to display Experiments A and B.")

# ==============================================================================
# TAB 3: TRAFFIC PREDICTION & DYNAMIC RESIZING
# ==============================================================================
with tab3:
    pred_path = os.path.join(RESULTS_DIR, "test_traffic_predictions_final.csv")
    if os.path.exists(pred_path):
        pred_df = pd.read_csv(pred_path)
        mae = float(np.mean(np.abs(pred_df["prediction_error"])))
        rmse = float(np.sqrt(np.mean(pred_df["prediction_error"] ** 2)))
        mape = float(np.mean(np.abs(pred_df["prediction_error"] / np.maximum(pred_df["actual_rps"], 1.0))) * 100.0)

        p1, p2, p3, p4 = st.columns(4)
        p1.metric("MAE", f"{mae:.2f} req/s")
        p2.metric("RMSE", f"{rmse:.2f} req/s")
        p3.metric("MAPE", f"{mape:.2f}%")
        p4.metric("Forecast Accuracy", f"{100.0 - mape:.2f}%")

        fig_p = go.Figure()
        fig_p.add_trace(go.Scatter(x=pred_df["timestamp"], y=pred_df["actual_rps"], mode="lines", name="Actual RPS"))
        fig_p.add_trace(go.Scatter(x=pred_df["timestamp"], y=pred_df["predicted_rps"], mode="lines", name="Predicted RPS"))
        fig_p.update_layout(title="Actual vs. Predicted Traffic (Unseen Test Trace)", xaxis_title="Time (s)", yaxis_title="Requests / Sec")
        st.plotly_chart(fig_p, width="stretch")

        st.plotly_chart(px.line(pred_df, x="timestamp", y="prediction_error", title="Prediction Error (Actual − Predicted RPS)"), width="stretch")

        if os.path.exists(os.path.join(RESULTS_DIR, "all_models_timeseries_final.csv")):
            ts_df = pd.read_csv(os.path.join(RESULTS_DIR, "all_models_timeseries_final.csv"))
            dyn_ts = ts_df[ts_df["model"] == "Enhanced Double-DQN (Dynamic)"]
            st.plotly_chart(px.area(dyn_ts, x="step", y="capacity_mb", title="Experiment B: Dynamic Cache Capacity (95–135 MB) Over Time"), width="stretch")
    else:
        st.warning(f"Could not find `test_traffic_predictions_final.csv` in `{RESULTS_DIR}/`.")