import tkinter as tk
from tkinter import ttk, font
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# --- 0. HELPER CLASS FOR TOOLTIPS ---
class ToolTip:
    """
    Create a tooltip for a given widget.
    """

    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tooltip_window = None
        self.widget.bind("<Enter>", self.show_tooltip)
        self.widget.bind("<Leave>", self.hide_tooltip)

    def show_tooltip(self, event):
        x, y, _, _ = self.widget.bbox("insert")
        x += self.widget.winfo_rootx() + 25
        y += self.widget.winfo_rooty() + 25

        self.tooltip_window = tk.Toplevel(self.widget)
        self.tooltip_window.wm_overrideredirect(True)
        self.tooltip_window.wm_geometry(f"+{x}+{y}")

        label = tk.Label(self.tooltip_window, text=self.text, justify='left',
                         background="#ffffe0", relief='solid', borderwidth=1,
                         font=("tahoma", "8", "normal"))
        label.pack(ipadx=1)

    def hide_tooltip(self, event):
        if self.tooltip_window:
            self.tooltip_window.destroy()
        self.tooltip_window = None


# --- 1. CORE SIMULATION LOGIC ---

def get_psych_inputs(t, i_mid, p_initial, p_decay, p_baseline, c_mid):
    """
    Simulates Intimacy, Passion, and Commitment over time using user-defined parameters.
    """
    intimacy = 1 / (1 + np.exp(-1 * (t - i_mid)))
    passion = p_initial * np.exp(-p_decay * t) + p_baseline
    commitment = 1 / (1 + np.exp(-0.5 * (t - c_mid)))
    return intimacy, passion, commitment


def f_Psych(I, P, C):
    epsilon = 1e-9
    return 3 / ((1 / (I + epsilon)) + (1 / (P + epsilon)) + (1 / (C + epsilon)))


def g_Neuro(t):
    attraction_phase = 0.8 * np.exp(-0.5 * t)
    attachment_phase = 0.4 / (1 + np.exp(-0.5 * (t - 3)))
    return attraction_phase + attachment_phase


def h_Behav(t):
    cooperation = 0.8 / (1 + np.exp(-0.4 * (t - 4))) + 0.2
    return cooperation


def get_weights(t):
    w_N = np.exp(-0.2 * t)
    w_P = 1 - np.exp(-0.15 * t)
    w_B = 0.5 + (0.5 / (1 + np.exp(-0.3 * (t - 5))))
    total_weight = w_P + w_N + w_B
    return w_P / total_weight, w_N / total_weight, w_B / total_weight


def love_dynamics(t, y, alpha, lambda_, i_mid, p_initial, p_decay, p_baseline, c_mid):
    L_D, H = y
    I, P, C = get_psych_inputs(t, i_mid, p_initial, p_decay, p_baseline, c_mid)
    w_P, w_N, w_B = get_weights(t)

    psych_term = w_P * f_Psych(I, P, C)
    neuro_term = w_N * g_Neuro(t)
    behav_term = w_B * h_Behav(t)
    core_drivers = psych_term + neuro_term + behav_term

    history_amplifier = (1 + alpha * H)
    E_t = np.random.normal(0, 0.01)

    dL_dt = core_drivers * history_amplifier - lambda_ * L_D + E_t
    dH_dt = L_D
    return [dL_dt, dH_dt]


# --- 2. TKINTER GUI APPLICATION ---

class LoveSimApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Dynamic Love Equation Simulator")

        style = ttk.Style(self.root)
        style.theme_use('clam')
        style.configure("TLabel", font=("Helvetica", 10))
        style.configure("Bold.TLabel", font=("Helvetica", 11, "bold"))
        style.configure("Sub.TLabel", font=("Helvetica", 10, "bold"))

        control_frame = ttk.Frame(self.root, padding="15")
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 0))

        plot_frame = ttk.Frame(self.root, padding="10")
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # --- Helper for creating slider with value label ---
        def create_slider_with_label(parent, text, from_, to, var, format_str="{:.2f}"):
            frame = ttk.Frame(parent)
            frame.pack(fill=tk.X, pady=2)
            ttk.Label(frame, text=text, width=22).pack(side=tk.LEFT)

            value_label = ttk.Label(frame, text=format_str.format(var.get()), width=5, anchor='e')
            value_label.pack(side=tk.RIGHT)

            slider = ttk.Scale(frame, from_=from_, to=to, orient=tk.HORIZONTAL, variable=var,
                               command=lambda v: self.update_and_format_label(v, value_label, format_str))
            slider.pack(fill=tk.X, expand=True, padx=5)

            var.trace_add('write', lambda *args: self.update_and_format_label(var.get(), value_label, format_str))
            return slider

        # --- Basic Parameters Section ---
        ttk.Label(control_frame, text="Basic Parameters", style="Bold.TLabel").pack(pady=(0, 10), anchor='w')

        self.alpha_var = tk.DoubleVar(value=0.05)
        alpha_slider = create_slider_with_label(control_frame, "Alpha (History Strength)", 0, 0.2, self.alpha_var)
        ToolTip(alpha_slider, "Controls how much shared history strengthens the bond.\nHigher = more resilient.")

        self.lambda_var = tk.DoubleVar(value=0.1)
        lambda_slider = create_slider_with_label(control_frame, "Lambda (Decay Rate)", 0, 0.5, self.lambda_var)
        ToolTip(lambda_slider,
                "The natural rate the bond weakens without positive input.\nHigher = 'high-maintenance'.")

        self.t_span_var = tk.DoubleVar(value=20)
        t_span_slider = create_slider_with_label(control_frame, "Duration (Years)", 1, 50, self.t_span_var, "{:.0f}")
        ToolTip(t_span_slider, "The total number of years to simulate.")

        self.L0_var = tk.DoubleVar(value=0.1)
        L0_slider = create_slider_with_label(control_frame, "Initial Love State (L0)", 0, 1, self.L0_var, "{:.2f}")
        ToolTip(L0_slider, "The strength of the bond at the very beginning (t=0).")

        # --- Relationship Archetype Section ---
        ttk.Separator(control_frame, orient='horizontal').pack(fill='x', pady=20)
        ttk.Label(control_frame, text="Relationship Archetype", style="Bold.TLabel").pack(pady=(0, 10), anchor='w')

        ttk.Label(control_frame, text="Intimacy", style="Sub.TLabel").pack(anchor=tk.W, pady=(10, 0))
        self.i_mid_var = tk.DoubleVar(value=2.0)
        i_mid_slider = create_slider_with_label(control_frame, "Growth Midpoint (Yrs)", 0, 10, self.i_mid_var, "{:.1f}")
        ToolTip(i_mid_slider, "The point in years where intimacy growth is fastest.\nLower = faster connection.")

        ttk.Label(control_frame, text="Passion", style="Sub.TLabel").pack(anchor=tk.W, pady=(10, 0))
        self.p_initial_var = tk.DoubleVar(value=0.8)
        p_initial_slider = create_slider_with_label(control_frame, "Initial Intensity", 0, 1, self.p_initial_var)
        ToolTip(p_initial_slider, "The strength of passion at the start of the relationship.")

        self.p_decay_var = tk.DoubleVar(value=0.2)
        p_decay_slider = create_slider_with_label(control_frame, "Decay Rate", 0, 1, self.p_decay_var)
        ToolTip(p_decay_slider, "How quickly the initial passion fades.\nHigher = faster decay.")

        self.p_baseline_var = tk.DoubleVar(value=0.2)
        p_baseline_slider = create_slider_with_label(control_frame, "Baseline Level", 0, 0.5, self.p_baseline_var)
        ToolTip(p_baseline_slider, "The long-term, stable level of passion.")

        ttk.Label(control_frame, text="Commitment", style="Sub.TLabel").pack(anchor=tk.W, pady=(10, 0))
        self.c_mid_var = tk.DoubleVar(value=5.0)
        c_mid_slider = create_slider_with_label(control_frame, "Decision Midpoint (Yrs)", 0, 15, self.c_mid_var,
                                                "{:.1f}")
        ToolTip(c_mid_slider,
                "The point in years where the decision to commit is strongest.\nLower = earlier commitment.")

        # --- Matplotlib Canvas ---
        self.fig = plt.figure(figsize=(8, 6), facecolor='#f0f0f0')
        gs = self.fig.add_gridspec(2, 2, height_ratios=[3, 2], width_ratios=[40, 1])
        self.ax1 = self.fig.add_subplot(gs[0, 0])
        self.ax2 = self.fig.add_subplot(gs[1, 0], sharex=self.ax1)
        self.cax = self.fig.add_subplot(gs[:, 1])

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.update_plots()

    def update_and_format_label(self, value, label, format_str):
        # This function now handles updates from all sliders
        label.config(text=format_str.format(float(value)))
        self.update_plots()

    def get_params_from_ui(self):
        params = {}
        try:
            params['alpha'] = self.alpha_var.get()
            params['lambda_'] = self.lambda_var.get()
            # CHANGED: Directly get value from DoubleVar
            params['t_max'] = self.t_span_var.get()
            params['L0'] = self.L0_var.get()
            params['i_mid'] = self.i_mid_var.get()
            params['p_initial'] = self.p_initial_var.get()
            params['p_decay'] = self.p_decay_var.get()
            params['p_baseline'] = self.p_baseline_var.get()
            params['c_mid'] = self.c_mid_var.get()
            return params
        except (ValueError, tk.TclError):
            # This error is less likely now with sliders, but good to keep
            return None

    def update_plots(self, _=None):
        params = self.get_params_from_ui()
        if not params: return

        t_span = [0, params['t_max']]
        t_eval = np.linspace(t_span[0], t_span[1], 300)
        initial_conditions = [params['L0'], 0.0]

        solver_args = (params['alpha'], params['lambda_'], params['i_mid'],
                       params['p_initial'], params['p_decay'],
                       params['p_baseline'], params['c_mid'])

        sol = solve_ivp(
            love_dynamics, t_span, initial_conditions,
            args=solver_args, dense_output=True, t_eval=t_eval
        )

        t_points = sol.t
        L_D_result = sol.y[0]
        L_D_result[L_D_result < 0] = 0

        self.ax1.clear()
        self.cax.clear()

        points = np.array([t_points, L_D_result]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)

        # --- Define Fixed Color Scheme ---
        cmap = ListedColormap(
            ['#8A2BE2', '#4682B4', '#3CB371', '#FFD700'])  # BlueViolet, SteelBlue, MediumSeaGreen, Gold
        bounds = [0, 1.5, 3.0, 4.5, max(6, L_D_result.max())]
        norm = BoundaryNorm(bounds, cmap.N)

        lc = LineCollection(segments, cmap=cmap, norm=norm)
        lc.set_array(L_D_result)
        lc.set_linewidth(3)

        self.ax1.add_collection(lc)
        colorbar = self.fig.colorbar(lc, cax=self.cax, label='Love State Strength', boundaries=bounds)

        tick_locs = [b + (bounds[i + 1] - b) / 2 for i, b in enumerate(bounds[:-1])]
        colorbar.set_ticks(tick_locs)
        colorbar.set_ticklabels(['Fragile', 'Developing', 'Stable', 'Thriving'])

        self.ax1.set_xlim(t_points.min(), t_points.max())
        self.ax1.set_ylim(0, L_D_result.max() * 1.1 if L_D_result.max() > 0 else 1)
        self.ax1.set_title("Simulation of the Dynamic State of Love", fontsize=14)
        self.ax1.set_ylabel("Love State ($L_D$)")
        self.ax1.grid(True, linestyle='--')

        I, P, C = get_psych_inputs(t_eval, params['i_mid'], params['p_initial'],
                                   params['p_decay'], params['p_baseline'], params['c_mid'])

        self.ax2.clear()
        self.ax2.plot(t_eval, I, label="Intimacy", color='royalblue')
        self.ax2.plot(t_eval, P, label="Passion", color='darkorange')
        self.ax2.plot(t_eval, C, label="Commitment", color='forestgreen')
        self.ax2.set_title("Psychological Component Preview", fontsize=12)
        self.ax2.set_xlabel("Time (Years)")
        self.ax2.set_ylabel("Component Strength")
        self.ax2.legend()
        self.ax2.grid(True, linestyle='--')
        self.ax2.set_ylim(0, 1.1)

        self.fig.tight_layout(rect=[0, 0, 0.95, 1])
        self.canvas.draw()


# --- 3. MAIN EXECUTION BLOCK ---

if __name__ == "__main__":
    root = tk.Tk()
    app = LoveSimApp(root)
    root.mainloop()
