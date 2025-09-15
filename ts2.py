# sih25022_mvp.py
# SIH25022 MVP: Simulated section, baseline FIFO controller, ML ETA predictor, CP-SAT optimizer, Streamlit dashboard
# Requirements: streamlit, simpy, ortools, scikit-learn, pandas, plotly, numpy

import streamlit as st
import simpy
import pandas as pd
import numpy as np
import plotly.express as px
import time
import json
from datetime import datetime
from ortools.sat.python import cp_model
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# ------------------------------
# Utility & Data Structures
# ------------------------------

def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# Train dataclass-like structure using dicts
def make_train(train_id, scheduled_arrival, travel_time, priority, name=None):
    return {
        "id": train_id,
        "name": name or f"Train-{train_id}",
        "scheduled_arrival": scheduled_arrival,  # timestamp in minutes from 0
        "travel_time": travel_time,  # minutes to clear the section
        "priority": priority,  # integer priority: lower number = higher priority (1 is highest)
        "type": "Passenger" if priority <= 2 else "Freight",
    }

# Safety separation matrix (in minutes) depending on lead & follower train types
def safety_separation(lead_train, follow_train):
    # Conservative defaults:
    # passenger -> passenger : 3 min
    # passenger -> freight : 4 min
    # freight -> passenger : 5 min
    # freight -> freight : 6 min
    if lead_train["type"] == "Passenger" and follow_train["type"] == "Passenger":
        return 3
    if lead_train["type"] == "Passenger" and follow_train["type"] == "Freight":
        return 4
    if lead_train["type"] == "Freight" and follow_train["type"] == "Passenger":
        return 5
    return 6

# ------------------------------
# Simulation & Baseline Controller
# ------------------------------

def simulate_section(trains, disruption=None):
    """
    Simulate simple section occupancy using a FIFO (by scheduled arrival) baseline or injection events.
    Returns a dataframe with actual start times, end times, delay (start - scheduled), and logs.
    """
    # Sort by scheduled arrival (baseline controller)
    trains_sorted = sorted(trains, key=lambda t: (t["scheduled_arrival"], t["priority"]))
    current_time = 0.0
    records = []
    log = []
    for t in trains_sorted:
        sched = t["scheduled_arrival"]
        # if arrival earlier than current_time, train waits until section is free
        arrival = sched
        # apply disruption if specified: disruption is dict with {"train_id", "delay"} or {"time","block_duration"}
        extra_delay = 0.0
        if disruption:
            if disruption.get("type") == "train_delay" and disruption.get("train_id") == t["id"]:
                extra_delay += disruption.get("delay", 0.0)
                log.append(f"[{now_str()}] Injected delay {extra_delay}min into {t['name']}")
            if disruption.get("type") == "time_block":
                # if arrival inside blocked interval, push
                block_start = disruption.get("time")
                block_duration = disruption.get("block_duration")
                block_end = block_start + block_duration
                if arrival >= block_start and arrival < block_end:
                    extra_delay += (block_end - arrival)
                    log.append(f"[{now_str()}] Section blocked {block_start}->{block_end}: pushing {t['name']} by {extra_delay}min")
        arrival += extra_delay
        # start time is max(arrival, section free time)
        start = max(arrival, current_time)
        end = start + t["travel_time"]
        # apply safety separation after end before next can start
        current_time = end  # baseline simply blocks until end; separation to next will consider lead/follow in optimize but baseline uses simple block
        delay = start - t["scheduled_arrival"]
        records.append({
            "id": t["id"],
            "name": t["name"],
            "scheduled": t["scheduled_arrival"],
            "start": start,
            "end": end,
            "delay": delay,
            "priority": t["priority"],
            "type": t["type"],
            "travel_time": t["travel_time"]
        })
    df = pd.DataFrame(records)
    return df, log

# ------------------------------
# Predictor (train on synthetic history)
# ------------------------------

def generate_training_history(num_samples=1000, seed=42):
    """
    Generate synthetic training data linking features -> actual delay.
    Features: scheduled_arrival, travel_time, priority, injected_noise, time_of_day_bucket
    Target: realized arrival delay (minutes)
    """
    rng = np.random.RandomState(seed)
    rows = []
    for i in range(num_samples):
        scheduled = rng.randint(0, 24*60)  # minute-of-day
        travel_time = rng.choice([4,5,6,8,10,12,15])
        priority = rng.choice([1,2,3,4])
        # time-of-day effect: rush hours more congestion -> higher delay
        tod_bucket = (scheduled // 60)  # hour
        tod_factor = 1.0
        if tod_bucket in [7,8,9,17,18]:  # morning/evening peaks
            tod_factor = 1.5
        # random incidents with some probability
        incident = rng.binomial(1, 0.08)
        base_delay = rng.normal(loc=0.5 * (priority), scale=1.0)  # higher priority tends to less delay
        delay = max(0.0, base_delay * tod_factor + incident * rng.uniform(2,8) + rng.normal(0,1.0))
        rows.append([scheduled, travel_time, priority, tod_bucket, delay])
    df = pd.DataFrame(rows, columns=["scheduled", "travel_time", "priority", "tod", "delay"])
    return df

class ETAPredictor:
    def __init__(self):
        self.model = None
        self.trained = False

    def train_on_synthetic(self, n=1500):
        df = generate_training_history(n, seed=123)
        X = df[["scheduled", "travel_time", "priority", "tod"]].values
        y = df["delay"].values
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.model.fit(X_train, y_train)
        preds = self.model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        self.trained = True
        return mae

    def predict_delay(self, train):
        if not self.trained:
            raise RuntimeError("Predictor not trained")
        scheduled = train["scheduled_arrival"] % (24*60)  # minute-of-day
        tod = scheduled // 60
        feat = np.array([[scheduled, train["travel_time"], train["priority"], tod]])
        pred_delay = float(self.model.predict(feat)[0])
        return max(0.0, pred_delay)

# ------------------------------
# Optimizer (CP-SAT using OR-Tools)
# ------------------------------

def optimize_schedule(trains, predicted_delays, horizon_buffer=120, time_limit_seconds=10):
    """
    Build CP-SAT model that decides start times for each train.
    - start_i >= scheduled_i + predicted_delay_i
    - For each pair (i,j): start_j >= start_i + travel_time_i + separation_ij OR vice-versa
      We linearize by binary order variables order_ij.
    Objective: minimize weighted sum of delays (delay = start - scheduled) with priority weights.
    """
    n = len(trains)
    model = cp_model.CpModel()
    max_sched = max(t["scheduled_arrival"] for t in trains)
    max_travel = max(t["travel_time"] for t in trains)
    horizon = int(max_sched + max_travel + horizon_buffer)

    # Variables
    starts = {}
    delays = {}
    for t in trains:
        tid = t["id"]
        earliest = int(np.floor(t["scheduled_arrival"] + predicted_delays.get(tid, 0.0)))
        # variable domain: [0, horizon]
        starts[tid] = model.NewIntVar(0, horizon, f"start_{tid}")
        # delay var
        delays[tid] = model.NewIntVar(0, horizon, f"delay_{tid}")
        # enforce delay = start - scheduled, or >= 0
        model.Add(starts[tid] - earliest >= 0)
        model.Add(delays[tid] == starts[tid] - int(t["scheduled_arrival"]))  # delay from scheduled

    # Precedence binary vars for each unordered pair
    order = {}
    bigM = horizon + 1000
    for i in range(n):
        for j in range(i+1, n):
            ti = trains[i]
            tj = trains[j]
            a = ti["id"]; b = tj["id"]
            order[(a,b)] = model.NewBoolVar(f"{a}_before_{b}")
            # if a before b: start_b >= start_a + travel_time_a + sep_ab
            sep_ab = int(safety_separation(ti, tj))
            model.Add(starts[b] >= starts[a] + int(ti["travel_time"]) + sep_ab).OnlyEnforceIf(order[(a,b)])
            # else b before a:
            sep_ba = int(safety_separation(tj, ti))
            model.Add(starts[a] >= starts[b] + int(tj["travel_time"]) + sep_ba).OnlyEnforceIf(order[(a,b)].Not())
            # one of the two must hold (enforced by boolean selection above)
    # Objective: weighted sum of delays. weight = priority weight (lower number -> higher importance).
    # We'll assign weight = (max_priority - priority + 1) to favor small priority numbers.
    max_priority = max(t["priority"] for t in trains)
    obj_terms = []
    for t in trains:
        w = (max_priority - t["priority"] + 1)  # passenger gets higher weight
        obj_terms.append(w * delays[t["id"]])
    model.Minimize(sum(obj_terms))

    # Solve
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_seconds
    solver.parameters.num_search_workers = 8
    result = solver.Solve(model)
    if result not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError("No feasible solution found by optimizer")

    plan = {}
    for t in trains:
        tid = t["id"]
        s = solver.Value(starts[tid])
        plan[tid] = {
            "start": float(s),
            "end": float(s + t["travel_time"]),
            "delay": float(s - t["scheduled_arrival"])
        }
    objective_value = solver.ObjectiveValue()
    return plan, objective_value

# ------------------------------
# KPI & Visualization Helpers
# ------------------------------

def compute_kpis(df):
    """
    df contains columns: scheduled, start, end, delay
    Returns throughput (trains per hour), avg delay, on-time %
 (delay <= 2 minutes)
    """
    if df.empty:
        return {}
    total_trains = len(df)
    duration = df["end"].max() - df["start"].min()
    if duration <= 0:
        throughput = 0.0
    else:
        throughput = total_trains / (duration / 60.0)  # trains per hour
    avg_delay = df["delay"].mean()
    ontime_pct = (df["delay"] <= 2.0).sum() / total_trains * 100.0
    p95_delay = np.percentile(df["delay"], 95)
    return {
        "throughput_tph": throughput,
        "avg_delay_min": avg_delay,
        "on_time_pct": ontime_pct,
        "p95_delay": p95_delay
    }

def df_from_plan(trains, plan):
    records = []
    for t in trains:
        tid = t["id"]
        rec = {
            "id": tid,
            "name": t["name"],
            "scheduled": t["scheduled_arrival"],
            "start": plan[tid]["start"],
            "end": plan[tid]["end"],
            "delay": plan[tid]["delay"],
            "priority": t["priority"],
            "type": t["type"],
            "travel_time": t["travel_time"]
        }
        records.append(rec)
    return pd.DataFrame(records)

def gantt_chart(df, title="Section Timeline"):
    # convert minutes to absolute time strings for readability (minute offset -> hh:mm)
    df_viz = df.copy()
    # map minute-of-day to hh:mm if scheduled within day, otherwise show minutes
    def as_time(x):
        hh = int(x) // 60
        mm = int(x) % 60
        return f"{hh:02d}:{mm:02d}"
    df_viz["Start_str"] = df_viz["start"].apply(as_time)
    df_viz["End_str"] = df_viz["end"].apply(as_time)
    # For Gantt, use start and duration
    df_viz["duration"] = df_viz["end"] - df_viz["start"]
    fig = px.timeline(df_viz, x_start="start", x_end="end", y="name", color="type", hover_data=["scheduled","delay","priority","travel_time"])
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=title, xaxis_title="Time (minutes)", height=400)
    return fig

# ------------------------------
# Demo / Streamlit App
# ------------------------------

st.set_page_config(page_title="AURA", layout="wide")
st.title("AURA (AI - powered Unified Railway Assistant)")

# Sidebar controls
st.sidebar.header("Simulation Controls")
num_trains = st.sidebar.slider("Number of trains", min_value=4, max_value=20, value=8, step=1)
seed = st.sidebar.number_input("Random seed", min_value=0, max_value=9999, value=42)
mix = st.sidebar.selectbox("Traffic mix", ["Mixed (Passenger+Freight)", "Mostly Passenger", "Mostly Freight"])
inject_disruption = st.sidebar.checkbox("Inject disruption (what-if)")
disruption_type = None
if inject_disruption:
    disruption_type = st.sidebar.radio("Disruption Type", ["Train delay", "Section block"])
    if disruption_type == "Train delay":
        disruption_train_index = st.sidebar.slider("Delay which train index (0-based)", 0, max(0, num_trains-1), 0)
        disruption_delay = st.sidebar.number_input("Injected delay (minutes)", min_value=1, max_value=60, value=8)
    else:
        block_time = st.sidebar.number_input("Block start time (minute)", min_value=0, max_value=24*60, value=30)
        block_duration = st.sidebar.number_input("Block duration (minutes)", min_value=1, max_value=180, value=20)

st.sidebar.markdown("---")
st.sidebar.write("Predictor & Optimizer settings")
time_limit = st.sidebar.slider("Optimizer time limit (s)", min_value=1, max_value=30, value=8)
train_predictor = st.sidebar.button("(Re)train predictor on synthetic history")

# generate trains
rng = np.random.RandomState(seed)
trains = []
base = 8 * 60  # start around 8:00 (minutes)
for i in range(num_trains):
    # random spacing in scheduled arrivals
    delta = int(rng.exponential(scale=10))  # mean gap 10 minutes
    if i == 0:
        sched = base + delta
    else:
        sched = trains[-1]["scheduled_arrival"] + delta
    # decide type/priority based on mix
    if mix == "Mostly Passenger":
        p = rng.choice([1,1,2,3])  # more passenger
    elif mix == "Mostly Freight":
        p = rng.choice([3,4,4,3,2])
    else:
        p = rng.choice([1,2,3,4])
    # travel time depends on type
    travel_time = int(rng.choice([4,5,6,8,10]) if p <= 2 else rng.choice([8,10,12,15]))
    trains.append(make_train(i, scheduled_arrival=sched, travel_time=travel_time, priority=p, name=f"T{i}-{ 'P' if p<=2 else 'F' }"))

# instantiate predictor
if "predictor" not in st.session_state:
    st.session_state["predictor"] = ETAPredictor()
    mae = st.session_state["predictor"].train_on_synthetic(n=1200)
    st.session_state["predictor_mae"] = mae

if train_predictor:
    mae = st.session_state["predictor"].train_on_synthetic(n=2000)
    st.session_state["predictor_mae"] = mae
    st.sidebar.success(f"Retrained predictor (MAE={mae:.2f} min)")

st.sidebar.write(f"Predictor MAE (on synthetic test): {st.session_state.get('predictor_mae',0):.2f} minutes")

# Prepare disruption object if requested
disruption = None
if inject_disruption:
    if disruption_type == "Train delay":
        disruption = {"type": "train_delay", "train_id": disruption_train_index, "delay": disruption_delay}
    else:
        disruption = {"type": "time_block", "time": block_time, "block_duration": block_duration}

# Buttons to run baseline / optimizer
col1, col2, col3 = st.columns([1,1,1])
with col1:
    if st.button("Run Baseline Simulation (FIFO)"):
        df_base, log = simulate_section(trains, disruption=disruption)
        st.session_state["baseline_df"] = df_base
        st.session_state["baseline_log"] = log
        st.success("Baseline simulation completed")
with col2:
    if st.button("Run Optimizer"):
        # Predict delays for each train
        pred_delays = {}
        for t in trains:
            pred = st.session_state["predictor"].predict_delay(t)
            pred_delays[t["id"]] = pred
        plan, obj = optimize_schedule(trains, pred_delays, time_limit_seconds=time_limit)
        df_opt = df_from_plan(trains, plan)
        st.session_state["opt_df"] = df_opt
        st.session_state["pred_delays"] = pred_delays
        st.session_state["opt_objective"] = obj
        st.success("Optimization completed")
with col3:
    if st.button("Run All (Baseline + Optimized)"):
        df_base, log = simulate_section(trains, disruption=disruption)
        st.session_state["baseline_df"] = df_base
        pred_delays = {}
        for t in trains:
            pred = st.session_state["predictor"].predict_delay(t)
            pred_delays[t["id"]] = pred
        plan, obj = optimize_schedule(trains, pred_delays, time_limit_seconds=time_limit)
        df_opt = df_from_plan(trains, plan)
        st.session_state["opt_df"] = df_opt
        st.session_state["pred_delays"] = pred_delays
        st.session_state["opt_objective"] = obj
        st.session_state["baseline_log"] = log
        st.success("Ran baseline and optimizer")

# Display logs & audit
st.markdown("## Audit & Logs")
colA, colB = st.columns([2,1])
with colA:
    logs = st.session_state.get("baseline_log", [])
    if logs:
        for l in logs:
            st.write(l)
    else:
        st.write("No simulation logs yet. Run a simulation to see logs.")
with colB:
    st.write("Actions & Audit Trail")
    if st.session_state.get("opt_df") is not None:
        # show recommendations as audit items
        df_audit = st.session_state["opt_df"].sort_values("start")
        for idx, r in df_audit.iterrows():
            st.write(f"Recommendation: {r['name']} -> start at {r['start']:.1f} (delay {r['delay']:.1f} min)")
    else:
        st.write("No optimizer recommendations yet.")

# Visualizations & KPI comparisons
st.markdown("## Results & Comparison")
col1, col2 = st.columns([2,1])
with col1:
    if st.session_state.get("baseline_df") is not None:
        fig1 = gantt_chart(st.session_state["baseline_df"], title="Baseline Timeline (FIFO)")
        st.plotly_chart(fig1, use_container_width=True)
    if st.session_state.get("opt_df") is not None:
        fig2 = gantt_chart(st.session_state["opt_df"], title="Optimized Timeline (AI)")
        st.plotly_chart(fig2, use_container_width=True)
with col2:
    if st.session_state.get("baseline_df") is not None:
        k1 = compute_kpis(st.session_state["baseline_df"])
        st.metric("Baseline Throughput (trains/hr)", f"{k1['throughput_tph']:.2f}")
        st.metric("Baseline Avg Delay (min)", f"{k1['avg_delay_min']:.2f}")
        st.metric("Baseline On-time %", f"{k1['on_time_pct']:.1f}%")
    else:
        st.write("Run baseline to see KPIs")
    st.write("---")
    if st.session_state.get("opt_df") is not None:
        k2 = compute_kpis(st.session_state["opt_df"])
        st.metric("Optimized Throughput (trains/hr)", f"{k2['throughput_tph']:.2f}")
        st.metric("Optimized Avg Delay (min)", f"{k2['avg_delay_min']:.2f}")
        st.metric("Optimized On-time %", f"{k2['on_time_pct']:.1f}%")
    else:
        st.write("Run optimizer to see KPIs")

# Show table comparisons
st.markdown("### Tabular comparison (Baseline vs Optimized)")
if st.session_state.get("baseline_df") is not None and st.session_state.get("opt_df") is not None:
    b = st.session_state["baseline_df"].set_index("id")[["name","scheduled","start","end","delay","priority","type"]]
    o = st.session_state["opt_df"].set_index("id")[["start","end","delay"]]
    comp = b.join(o, rsuffix="_opt")
    comp = comp.reset_index()
    comp = comp.rename(columns={"start":"start_baseline","end":"end_baseline","delay":"delay_baseline","start_opt":"start_opt","end_opt":"end_opt","delay_opt":"delay_opt"})
    comp["delay_reduction"] = comp["delay_baseline"] - comp["delay_opt"]
    st.dataframe(comp.sort_values("start_opt"))
else:
    st.write("Run both baseline and optimizer to compare")

# What-if scenario modal (quick)
st.markdown("## What-if Scenarios")
st.write("You can modify a train's predicted delay or inject a new incident and re-run the optimizer to see how recommendations change.")
if st.session_state.get("opt_df") is not None:
    with st.form("whatif_form"):
        st.write("Adjust predicted delay for a selected train (minutes):")
        t_ids = [t["id"] for t in trains]
        selected = st.selectbox("Select train", t_ids, format_func=lambda x: f"Train {x}")
        new_pred = st.number_input("New predicted delay (min)", min_value=0.0, value=float(st.session_state["pred_delays"][selected]))
        submitted = st.form_submit_button("Apply what-if and re-optimize")
        if submitted:
            # copy predicted delays and apply change
            new_preds = st.session_state["pred_delays"].copy()
            new_preds[selected] = float(new_pred)
            plan, obj = optimize_schedule(trains, new_preds, time_limit_seconds=time_limit)
            df_opt2 = df_from_plan(trains, plan)
            st.session_state["opt_df_whatif"] = df_opt2
            st.success("What-if optimization completed")
            st.write("What-if optimized timeline:")
            figw = gantt_chart(df_opt2, title="What-if Optimized Timeline")
            st.plotly_chart(figw, use_container_width=True)
            st.write("Compare KPIs:")
            k_original = compute_kpis(st.session_state["opt_df"])
            k_new = compute_kpis(df_opt2)
            st.write(pd.DataFrame([k_original, k_new], index=["Original Optimized","What-if Optimized"]).T)

