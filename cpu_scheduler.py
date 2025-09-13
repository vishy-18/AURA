import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import heapq

# -------------------------------
# Utility function to calculate metrics
def calculate_metrics(df):
    df["TAT"] = df["CT"] - df["AT"]
    df["WT"] = df["TAT"] - df["BT"]
    avg_tat = df["TAT"].mean()
    avg_wt = df["WT"].mean()
    return df, avg_tat, avg_wt

# -------------------------------
# FCFS
def fcfs(processes):
    processes = processes.sort_values(by="AT").reset_index(drop=True)
    time = 0
    ct = []
    for i in range(len(processes)):
        if time < processes.loc[i, "AT"]:
            time = processes.loc[i, "AT"]
        time += processes.loc[i, "BT"]
        ct.append(time)
    processes["CT"] = ct
    return calculate_metrics(processes)

# -------------------------------
# SJF Non-preemptive (optimized with heap)
def sjf_non_preemptive(processes):
    processes = processes.sort_values(by="AT").reset_index(drop=True)
    n = len(processes)
    time, i = 0, 0
    ct = [0]*n
    pq = []  # (BT, index)

    while i < n or pq:
        while i < n and processes.loc[i,"AT"] <= time:
            heapq.heappush(pq, (processes.loc[i,"BT"], i))
            i += 1
        if pq:
            bt, idx = heapq.heappop(pq)
            time += bt
            ct[idx] = time
        else:
            time = processes.loc[i,"AT"]
    processes["CT"] = ct
    return calculate_metrics(processes)

# -------------------------------
# Priority Scheduling (non-preemptive)
def priority_scheduling(processes):
    processes = processes.sort_values(by="AT").reset_index(drop=True)
    n = len(processes)
    time, i = 0, 0
    ct = [0]*n
    pq = []  # (Priority, index)

    while i < n or pq:
        while i < n and processes.loc[i,"AT"] <= time:
            heapq.heappush(pq, (processes.loc[i,"Priority"], i))
            i += 1
        if pq:
            _, idx = heapq.heappop(pq)
            time += processes.loc[idx,"BT"]
            ct[idx] = time
        else:
            time = processes.loc[i,"AT"]
    processes["CT"] = ct
    return calculate_metrics(processes)

# -------------------------------
# Gantt Chart (limit for large n)
def plot_gantt(df, algo_name, max_processes=20):
    fig, ax = plt.subplots(figsize=(10,2))
    start = 0
    subset = df.head(max_processes)
    for i, row in subset.iterrows():
        ax.broken_barh([(start, row["BT"])], (10, 9), facecolors="tab:blue")
        ax.text(start + row["BT"]/2, 14, row["PID"], ha="center", va="center", color="white", fontsize=8)
        start += row["BT"]
    ax.set_ylim(5, 35)
    ax.set_xlim(0, subset["CT"].max() + 1)
    ax.set_xlabel("Time")
    ax.set_yticks([])
    ax.set_title(f"Gantt Chart (first {max_processes} processes) - {algo_name}")
    st.pyplot(fig)

# -------------------------------
# Streamlit App
st.title("⚡ Process Scheduling Simulator (Large File Support)")

uploaded_file = st.file_uploader("Upload CSV/Excel file with PID, AT, BT, Priority", type=["csv", "xlsx"])

if uploaded_file:
    if uploaded_file.name.endswith(".csv"):
        processes = pd.read_csv(uploaded_file)
    else:
        processes = pd.read_excel(uploaded_file)
else:
    st.info("Using default sample data (edit or upload your own).")
    default_data = {
        "PID": [f"P{i+1}" for i in range(10)],
        "AT": [i for i in range(10)],
        "BT": [5,3,8,6,2,4,7,9,3,5],
        "Priority": [2,1,3,2,4,3,1,2,5,4]
    }
    processes = pd.DataFrame(default_data)

st.write("### Input Processes")
st.dataframe(processes)

if st.button("Run Scheduling Algorithms"):
    results = {}
    results["FCFS"] = fcfs(processes.copy())
    results["SJF (Non-preemptive)"] = sjf_non_preemptive(processes.copy())
    results["Priority"] = priority_scheduling(processes.copy())
    # (Round Robin and SJF Preemptive can be added similarly)

    comparison = []
    for algo, (df_algo, tat, wt) in results.items():
        st.subheader(f"{algo} Results")
        st.dataframe(df_algo)
        st.write(f"**Avg TAT:** {tat:.2f}, **Avg WT:** {wt:.2f}")
        plot_gantt(df_algo, algo, max_processes=20)
        comparison.append([algo, tat, wt])

    comp_df = pd.DataFrame(comparison, columns=["Algorithm", "Avg TAT", "Avg WT"])
    st.subheader("📊 Algorithm Comparison")
    st.dataframe(comp_df)

    st.bar_chart(comp_df.set_index("Algorithm")[["Avg TAT","Avg WT"]])

    best_algo = comp_df.loc[comp_df["Avg WT"].idxmin(), "Algorithm"]
    st.success(f"✅ Best Algorithm: **{best_algo}** (minimum Avg WT)")
