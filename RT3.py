# ===================================================================
#  REAL-TIME SCHEDULING SIMULATOR
#  - Fixed Round Robin (single-core)
#  - Modified Dynamic Round Robin (bounded average remaining quantum)
#
#  Features:
#   * Reads process set + parameters from config.txt
#   * Simulates Fixed RR and Dynamic RR
#   * Computes average waiting & turnaround time, context switches, idle time
#   * Generates Gantt charts (fixed_gantt.png, dynamic_gantt.png)
#   * Logs dynamic quantum evolution over time
# ===================================================================

# Import matplotlib for plotting Gantt charts
import matplotlib.pyplot as plt

# Import numpy for generating evenly spaced tick marks on X-axis
import numpy as np


# ============================================================
#  PROCESS CLASS
#  - Represents a single process in the scheduling simulation
# ============================================================
class Process:
    def __init__(self, pid, arrival, burst):
        # Unique process identifier (e.g., "P1", "P2")
        self.pid = pid

        # Time at which the process arrives to the ready queue
        self.arrival = arrival

        # Total CPU burst time required by the process
        self.burst = burst

        # Remaining CPU time; decreases as the process executes
        self.remaining = burst

        # Accumulated waiting time (total time spent in ready queue)
        self.waiting = 0

        # Time at which the process completes its execution
        self.finish_time = 0


# ============================================================
#  LOAD CONFIG.TXT
#  - Reads algorithm selection, fixed quantum, output filename,
#    and the list of processes (arrival + burst)
# ============================================================
def load_config(filename="config.txt"):
    # List to store Process objects created from config file
    processes = []

    # Default algorithm: run both Fixed RR and Dynamic RR
    algo = "both"

    # Default fixed RR quantum if not overridden in config
    quantum = 2

    # Default output file name for metrics
    output_file = "results.txt"

    # Open the configuration file and read all lines
    with open(filename, "r") as f:
        lines = f.readlines()

    # Flag indicating whether we are currently reading process lines
    reading_processes = False

    # Iterate over each line in the config file
    for line in lines:
        # Remove leading/trailing whitespace and newline characters
        line = line.strip()

        # Skip empty lines or commented lines (starting with "#")
        if not line or line.startswith("#"):
            continue

        # Read which algorithm to run: "fixed", "dynamic", or "both"
        if line.startswith("algorithm"):
            # Split at '=' and take the right side, then strip spaces
            algo = line.split("=")[1].strip()

        # Read the fixed quantum value for standard Round Robin
        elif line.startswith("fixed_quantum"):
            quantum = int(line.split("=")[1].strip())

        # Read output filename for results
        elif line.startswith("output"):
            output_file = line.split("=")[1].strip()

        # Start reading process lines after the "processes" keyword
        elif line.startswith("processes"):
            reading_processes = True
            continue

        # When in process-reading mode, each line is "PID ARRIVAL BURST"
        elif reading_processes:
            pid, at, bt = line.split()
            # Convert arrival and burst to float for flexibility
            processes.append(Process(pid, float(at), float(bt)))

    # Return the configuration parameters and process list
    return algo, quantum, processes, output_file


# ============================================================
#  FIXED ROUND ROBIN
#  - Uses a constant time quantum for all processes
# ============================================================
def fixed_rr(processes, quantum):
    # Global simulation clock (time starts at 0)
    time = 0

    # Ready queue to hold processes ready to run
    ready = []

    # Count of context switches performed by the scheduler
    context = 0

    # Total CPU idle time (when no process is ready)
    idle = 0

    # Gantt chart data: list of tuples (PID, start_time, end_time)
    gantt = []

    # Create a deep copy of the processes so we don't alter the original list
    procs = [Process(p.pid, p.arrival, p.burst) for p in processes]

    # Main simulation loop
    while True:

        # ----------------------------------------------------
        # Add processes that arrive exactly at the current time
        # ----------------------------------------------------
        for p in procs:
            if p.arrival == time:
                ready.append(p)

        # ----------------------------------------------------
        # If the ready queue is empty, CPU is idle
        # ----------------------------------------------------
        if not ready:
            # If all processes have finished, exit the loop
            if all(p.remaining == 0 for p in procs):
                break

            # Otherwise, CPU stays idle for 1 time unit
            gantt.append(("IDLE", time, time + 1))
            idle += 1
            time += 1
            continue  # Go to next iteration

        # ----------------------------------------------------
        # Select the next process from the ready queue (FIFO)
        # ----------------------------------------------------
        p = ready.pop(0)   # Remove first process in queue
        context += 1       # Count this as a context switch

        # The process runs for at most "quantum" units or until it finishes
        run = min(quantum, p.remaining)

        # Start and end time of this CPU burst for process p
        start = time
        end = time + run

        # Record this slice in Gantt chart
        gantt.append((p.pid, start, end))

        # All other ready processes are waiting while p runs
        for other in ready:
            if other.remaining > 0:
                other.waiting += run   # Increase waiting by the run time

        # Advance global time and reduce remaining CPU time of p
        time = end
        p.remaining -= run

        # ----------------------------------------------------
        # Check for new arrivals during the execution window
        # We consider integer times in [start, end)
        # ----------------------------------------------------
        for t in range(int(start), int(end)):
            for proc in procs:
                if proc.arrival == t and proc.remaining > 0 and proc not in ready:
                    ready.append(proc)

        # If p is not finished, put it back into the ready queue (RR behavior)
        if p.remaining > 0:
            ready.append(p)
        else:
            # If completed, record finish time for turnaround calculation
            p.finish_time = time

    # --------------------------------------------------------
    # Compute average waiting time and turnaround time
    # --------------------------------------------------------
    avg_wait = sum(p.waiting for p in procs) / len(procs)
    avg_turn = sum(p.finish_time - p.arrival for p in procs) / len(procs)

    # Return metrics and Gantt data
    return avg_wait, avg_turn, context, idle, gantt


# ============================================================
#  MODIFIED DYNAMIC ROUND ROBIN
#  - Quantum = bounded average remaining burst time of ready queue
#  - Uses Q_MIN and Q_MAX to avoid pathological tiny/huge quanta
# ============================================================
# Recalculate the dynamic quantum at each step after a process completes
def dynamic_rr(processes):
    # Minimum quantum allowed (prevents tiny sub-unit time slices)
    Q_MIN = 2

    # Maximum quantum allowed (prevents a single process from hogging CPU)
    Q_MAX = 8

    # Initialize global simulation clock
    time = 0

    # Ready queue for dynamic RR scheduling
    ready = []

    # Number of context switches performed
    context = 0

    # Total CPU idle time
    idle = 0

    # Gantt chart entries for dynamic RR
    gantt = []

    # Log of (time, quantum) pairs showing how quantum evolves
    quantum_log = []

    # Make a deep copy of the process list
    procs = [Process(p.pid, p.arrival, p.burst) for p in processes]

    while True:
        # Add newly arrived processes at the current time
        for p in procs:
            if p.arrival == time:
                ready.append(p)

        # If ready queue is empty, check if all processes finished
        if not ready:
            if all(p.remaining == 0 for p in procs):
                break
            gantt.append(("IDLE", time, time + 1))
            idle += 1
            time += 1
            continue

        # --------------------------------------------------------
        # Recalculate the average remaining burst time (Q_avg)
        # Only consider processes that still have remaining burst time
        rem = [p.remaining for p in ready if p.remaining > 0]

        # If there are processes to schedule, calculate the new quantum
        if rem:
            avg_q = sum(rem) / len(rem)  # Average remaining burst time
            quantum = max(Q_MIN, min(Q_MAX, avg_q))  # Clamp quantum between Q_MIN and Q_MAX
            quantum = round(quantum)
        else:
            quantum = 2  # Default quantum if no processes are in the ready queue

        # If the remaining burst time of the process is less than the quantum, set quantum to that value
        current_process_remaining = ready[0].remaining  # Check the first process in ready queue
        if current_process_remaining < quantum:
            quantum = current_process_remaining

        # Log the quantum at this point (to log in results.txt)
        quantum_log.append((time, quantum))

        # Select the next process from ready queue (FIFO)
        p = ready.pop(0)
        context += 1

        # The process executes for up to "quantum" or until it finishes
        run = min(quantum, p.remaining)  # Run for the smaller of the quantum or remaining burst time

        start = time
        end = time + run
        gantt.append((p.pid, start, end))

        # Update waiting time for other ready processes
        for other in ready:
            if other.remaining > 0:
                other.waiting += run

        # Update global clock and reduce the remaining time of the running process
        time = end
        p.remaining -= run

        # Add processes that arrive during [start, end)
        for t in range(int(start), int(end)):
            for proc in procs:
                if proc.arrival == t and proc.remaining > 0 and proc not in ready:
                    ready.append(proc)

        # If process still has remaining time, push it back into ready queue
        if p.remaining > 0:
            ready.append(p)
        else:
            p.finish_time = time

    # After loop: all processes are finished

    # Compute average waiting time
    avg_wait = sum(p.waiting for p in procs) / len(procs)

    # Compute average turnaround time = finish_time - arrival_time
    avg_turn = sum(p.finish_time - p.arrival for p in procs) / len(procs)

    return avg_wait, avg_turn, context, idle, gantt, quantum_log

# ============================================================
#  GANTT CHART GENERATOR
#  - Draws one horizontal lane per PID (plus IDLE)
#  - Colors, legend, and 1-second time ticks
# ============================================================
def generate_gantt_image(gantt_data, filename, title="Gantt Chart"):
    # Create a new matplotlib figure and axis
    fig, ax = plt.subplots(figsize=(14, 4))

    # Extract the set of unique process IDs in order of appearance,
    # skipping "IDLE" first so we can place it at the end
    processes = list(dict.fromkeys([pid for pid, _, _ in gantt_data if pid != "IDLE"]))
    processes.append("IDLE")  # Append IDLE as a separate lane

    # Assign a vertical position (row index) for each PID
    y_positions = {pid: i for i, pid in enumerate(processes)}

    # Use a colormap to assign colors to each process
    cmap = plt.get_cmap("tab20")
    color_map = {pid: cmap(i % 20) for i, pid in enumerate(processes)}

    # --------------------------------------------------------
    # Draw one bar segment for each (PID, start, end) triple
    # --------------------------------------------------------
    for pid, start, end in gantt_data:
        y = y_positions[pid]   # Y-position for this process lane

        # Draw a horizontal bar representing CPU time interval [start, end]
        ax.barh(
            y,                      # y-position (row)
            end - start,           # width = duration
            left=start,            # left = start time
            height=0.40,           # thickness of the bar
            color=color_map[pid],  # color based on PID
            edgecolor="black"      # black border for clarity
        )

    # --------------------------------------------------------
    # Add PID text labels inside each bar
    # --------------------------------------------------------
    for pid, start, end in gantt_data:
        y = y_positions[pid]
        # Place text in the middle of the bar segment
        ax.text(
            start + (end - start) / 2,   # middle of x-interval
            y,                           # y-row
            pid,                         # text label (PID)
            color="white",               # text color
            ha="center",                 # horizontal alignment center
            va="center",                 # vertical alignment center
            fontsize=7                   # small font size
        )

    # --------------------------------------------------------
    # Configure Y-axis to show one label per process (including IDLE)
    # --------------------------------------------------------
    ax.set_yticks(list(y_positions.values()))
    ax.set_yticklabels(list(y_positions.keys()))

    # Label for X-axis indicating time unit (seconds)
    ax.set_xlabel("Time (s)")

    # Title of the Gantt chart figure
    ax.set_title(title)

    # --------------------------------------------------------
    # Force X-axis ticks at 1-second intervals for clarity
    # --------------------------------------------------------
    max_time = max(end for _, _, end in gantt_data)   # last finishing time
    ax.set_xticks(np.arange(0, int(max_time) + 1, 1)) # ticks from 0 to max_time

    # --------------------------------------------------------
    # Build a legend mapping each color to the corresponding PID
    # --------------------------------------------------------
    legend_handles = [
        plt.Line2D([0], [0], color=color_map[pid], linewidth=10, label=pid)
        for pid in processes
    ]

    ax.legend(
        handles=legend_handles,     # entries for each process
        title="Process Legend",     # legend title
        bbox_to_anchor=(1.05, 1),   # position: right side of plot
        loc="upper left"            # anchor at upper left of the bbox
    )

    # Adjust layout so that labels and legend fit nicely
    plt.tight_layout()

    # Save the figure to a PNG file with high resolution
    plt.savefig(filename, dpi=300, bbox_inches="tight")

    # Close the figure to free memory
    plt.close()
    print(f"Gantt chart saved: {filename}")


# ============================================================
#  SAVE OUTPUT
#  - Writes the aggregated metrics and quantum timeline to file
# ============================================================
def save_output(filename, text):
    # Open the file in write mode (overwrite if it exists)
    with open(filename, "w") as f:
        # Write the entire result string to the file
        f.write(text)


# ============================================================
#  MAIN ENTRY POINT
#  - Loads config, runs selected algorithms, saves results
# ============================================================
if __name__ == "__main__":
    # Load algorithm choice, RR quantum, process list, and output file name
    algo, fixed_q, processes, out_file = load_config("config.txt")

    # Buffer to accumulate output text (will be written to out_file)
    output = ""

    # ---------------- RUN FIXED ROUND ROBIN ----------------
    if algo in ("fixed", "both"):
        # Run the fixed quantum RR scheduler
        fw, ft, fc, fidle, fg = fixed_rr(processes, fixed_q)

        # Append results for Fixed RR to output text
        output += "=== FIXED ROUND ROBIN ===\n"
        output += f"Quantum = {fixed_q}\n"
        output += f"Avg Waiting Time: {fw:.2f}\n"
        output += f"Avg Turnaround: {ft:.2f}\n"
        output += f"Context Switches: {fc}\n"
        output += f"CPU Idle Time: {fidle:.2f}\n\n"

        # Generate Gantt chart image for Fixed RR
        generate_gantt_image(fg, "fixed_gantt.png", "Fixed RR Gantt Chart")

    # ---------------- RUN DYNAMIC ROUND ROBIN --------------
    if algo in ("dynamic", "both"):
        # Run the modified dynamic RR scheduler
        dw, dt, dc, didle, dg, dq = dynamic_rr(processes)

        # Append results for Dynamic RR to output text
        output += "=== DYNAMIC ROUND ROBIN ===\n"
        output += f"Avg Waiting Time: {dw:.2f}\n"
        output += f"Avg Turnaround: {dt:.2f}\n"
        output += f"Context Switches: {dc}\n"
        output += f"CPU Idle Time: {didle:.2f}\n\n"

        # Log how the quantum changes over time
        output += "Dynamic Quantum Timeline:\n"
        for t, q in dq:
            output += f"Time {t:.2f}: Quantum = {q}\n"
        output += "\n"

        # Generate Gantt chart for Dynamic RR
        generate_gantt_image(dg, "dynamic_gantt.png", "Dynamic RR Gantt Chart")

    # Write all collected results into the configured output file
    save_output(out_file, output)

    # Print completion message to console
    print("Simulation completed. Results saved.\n")
