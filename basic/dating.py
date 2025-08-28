import tkinter as tk
from tkinter import ttk, font
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.patches as patches
from collections import OrderedDict


# --- 0. HELPER CLASS FOR TOOLTIPS ---
# This is a utility class to show helpful explanations when hovering over sliders.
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


# --- 1. CORE EQUATION LOGIC ---
# These functions directly implement the mathematical model you defined.

def sigmoid(x):
    """The ubiquitous sigmoid function to map any real input to a value between 0 and 1."""
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


def calculate_breakup_risk(params, return_contributions=False):
    """
    Calculates the Breakup_Risk_Potential(t) score and optionally returns individual factor contributions.
    """
    time = params['t']

    contributions = OrderedDict()
    contributions['Baseline Propensity'] = params['beta0']
    contributions['Relationship Dismissal'] = params['w_RD'] * params['RD']
    contributions['High Negativity Threshold'] = params['w_TN'] * params['TN']
    contributions['Sexual Incompatibility'] = params['w_SI'] * params['SI']
    contributions['Insecure Attachment'] = params['w_AI'] * params['AI']
    contributions['Conflict Freq./Intensity'] = params['w_CFI'] * params['CFI']
    contributions['Strategic Defection'] = params['w_DT'] * params['DT']
    contributions['Demographic Mismatch'] = params['w_DM'] * params['DM']
    contributions['Core Compatibility'] = -params['w_CC'] * params['CC']
    contributions['Commitment Intent'] = -params['w_CI'] * params['CI']
    contributions['Effective Communication'] = -params['w_CR'] * params['CR']
    contributions['Shared Positive History'] = -params['w_PH'] * params['PH']
    contributions['Cooperative Behavior'] = -params['w_CB'] * params['CB']
    contributions['Intimacy & Passion'] = -params['w_IP'] * params['IP']
    contributions['Reciprocal Attractiveness'] = -params['w_RA'] * params['RA']
    contributions['Positive Illusions'] = -params['w_PI'] * params['PI']
    contributions['Neurochemical Balance'] = -params['w_NB'] * params['NB']
    contributions['Social Support'] = -params['w_SS'] * params['SS']
    contributions['Health & Wellbeing'] = -params['w_HW'] * params['HW']
    contributions['Net External Shocks'] = params['w_ES'] * params['ES']
    contributions['Implicit Decay'] = params['w_Decay'] * (params['Decay'] * time)

    risk_potential = sum(contributions.values())

    if return_contributions:
        return risk_potential, contributions
    return risk_potential


# --- 2. TKINTER GUI APPLICATION ---

class BreakupSimApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Breakup Probability Equation Simulator")
        self.root.geometry("1100x900")

        style = ttk.Style(self.root)
        style.theme_use('clam')
        style.configure("TNotebook.Tab", font=("Helvetica", 10))
        style.configure("TLabel", font=("Helvetica", 10))
        style.configure("Bold.TLabel", font=("Helvetica", 10, "bold"))

        self.title_font = font.Font(family="Helvetica", size=14, weight="bold")
        self.header_font = font.Font(family="Helvetica", size=11, weight="bold")
        self.risk_font = font.Font(family="Helvetica", size=12)
        self.factor_font = font.Font(family="Helvetica", size=9)

        main_frame = ttk.Frame(root, padding="15")
        main_frame.pack(fill=tk.BOTH, expand=True)

        controls_frame = ttk.Frame(main_frame)
        controls_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 20), expand=True)

        output_frame = ttk.Frame(main_frame)
        output_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.params = {}
        notebook = ttk.Notebook(controls_frame)
        notebook.pack(fill="both", expand=True)

        tabs = {
            "Risk Factors": self.populate_risk_factors,
            "Stability Factors": self.populate_stability_factors,
            "Dynamic Factors": self.populate_dynamic_factors,
            "Weights": self.populate_weights
        }
        for text, populate_func in tabs.items():
            tab_frame = ttk.Frame(notebook, padding="10")
            notebook.add(tab_frame, text=text)
            populate_func(tab_frame)

        # --- Global Time Control (Moved from Dynamic Factors tab) ---
        time_frame = ttk.Frame(controls_frame)
        time_frame.pack(fill=tk.X, pady=(15, 0))
        ttk.Separator(time_frame).pack(fill=tk.X, expand=True, pady=(0, 10))
        ttk.Label(time_frame, text="Global Time Control", font=self.header_font).pack(anchor='w')
        self.create_slider(time_frame, 't', 'Time (t)', 5, 0, 20, "Current point in time for the calculation.")

        ttk.Label(output_frame, text="Simulation Output", font=self.title_font, anchor="center").pack(pady=(0, 10))

        self.fig_gauge = plt.Figure(figsize=(4, 2.2), dpi=100, facecolor='#f0f0f0')
        self.ax_gauge = self.fig_gauge.add_subplot(111)
        self.canvas_gauge = FigureCanvasTkAgg(self.fig_gauge, master=output_frame)
        self.canvas_gauge.get_tk_widget().pack()
        self.risk_label = ttk.Label(output_frame, text="Calculating...", font=self.risk_font, anchor="center")
        self.risk_label.pack()
        self.risk_score_label = ttk.Label(output_frame, text="", font=self.factor_font, anchor="center")
        self.risk_score_label.pack(pady=(0, 10))

        # --- Factor Analysis Display ---
        analysis_frame = ttk.Frame(output_frame, padding=10, relief="groove")
        analysis_frame.pack(fill=tk.X, pady=10)
        ttk.Label(analysis_frame, text="Key Factor Analysis", style="Bold.TLabel").grid(row=0, column=0, columnspan=2,
                                                                                        pady=(0, 5))

        ttk.Label(analysis_frame, text="Top Risk Factors:", style="Bold.TLabel", foreground="#d62728").grid(row=1,
                                                                                                            column=0,
                                                                                                            sticky='nw')
        self.top_risk_factors_label = ttk.Label(analysis_frame, text="1. ...\n2. ...\n3. ...", font=self.factor_font,
                                                justify=tk.LEFT)
        self.top_risk_factors_label.grid(row=2, column=0, sticky='nw', padx=5)

        ttk.Label(analysis_frame, text="Top Stability Factors:", style="Bold.TLabel", foreground="#2ca02c").grid(row=1,
                                                                                                                 column=1,
                                                                                                                 sticky='nw')
        self.top_stability_factors_label = ttk.Label(analysis_frame, text="1. ...\n2. ...\n3. ...",
                                                     font=self.factor_font, justify=tk.LEFT)
        self.top_stability_factors_label.grid(row=2, column=1, sticky='nw', padx=5)
        analysis_frame.columnconfigure(0, weight=1)
        analysis_frame.columnconfigure(1, weight=1)

        self.fig_plot = plt.Figure(figsize=(6, 4), dpi=100)
        self.ax_plot = self.fig_plot.add_subplot(111)
        self.canvas_plot = FigureCanvasTkAgg(self.fig_plot, master=output_frame)
        self.canvas_plot.get_tk_widget().pack(fill=tk.BOTH, expand=True, pady=(10, 0))

        self.update_simulation()

    def draw_gauge(self, probability):
        self.ax_gauge.clear()
        self.ax_gauge.set_xlim(-1.5, 1.5);
        self.ax_gauge.set_ylim(-0.1, 1.5)
        self.ax_gauge.set_aspect('equal');
        self.ax_gauge.axis('off')

        if probability < 0.33:
            color, risk_text = "#2ca02c", "Low Risk"
        elif probability < 0.66:
            color, risk_text = "#ff7f0e", "Moderate Risk"
        else:
            color, risk_text = "#d62728", "High Risk"

        self.risk_label.config(text=risk_text, foreground=color)
        background = patches.Wedge((0, 0), 1, 180, 360, width=0.3, facecolor='#e0e0e0', edgecolor='lightgrey')
        self.ax_gauge.add_patch(background)
        angle = 180 + probability * 180
        data_wedge = patches.Wedge((0, 0), 1, 180, angle, width=0.3, facecolor=color, edgecolor=color)
        self.ax_gauge.add_patch(data_wedge)
        self.ax_gauge.text(0, 0.4, f"{probability:.1%}", fontdict={'fontsize': 36, 'fontweight': 'bold'}, ha='center',
                           va='center', color=color)
        self.fig_gauge.tight_layout()
        self.canvas_gauge.draw()

    def create_slider(self, parent, name, text, default_val, from_, to, tooltip_text):
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=5)
        ttk.Label(frame, text=text, width=28).pack(side=tk.LEFT)
        self.params[name] = tk.DoubleVar(value=default_val)
        value_label = ttk.Label(frame, text=f"{default_val:.2f}", width=5)
        value_label.pack(side=tk.RIGHT, padx=(5, 0))
        slider = ttk.Scale(frame, from_=from_, to=to, orient=tk.HORIZONTAL, variable=self.params[name],
                           command=lambda v, label=value_label: self.update_slider_label(v, label))
        slider.pack(fill=tk.X, expand=True)
        ToolTip(slider, tooltip_text)

    def update_slider_label(self, value, label):
        label.config(text=f"{float(value):.2f}")
        self.update_simulation()

    def populate_risk_factors(self, parent):
        ttk.Label(parent, text="Factors Increasing Breakup Risk (0-10)", font=self.header_font).pack(anchor='w', pady=5)
        self.create_slider(parent, 'RD', 'Relationship Dismissal', 5, 0, 10,
                           "Devaluing the importance of relationships.")
        self.create_slider(parent, 'TN', 'High Negativity Threshold', 5, 0, 10,
                           "Allowing minor issues to fester and escalate.")
        self.create_slider(parent, 'SI', 'Sexual Incompatibility', 5, 0, 10,
                           "Lack of sexual chemistry or mismatched attitudes.")
        self.create_slider(parent, 'AI', 'Insecure Attachment', 5, 0, 10,
                           "Attachment styles leading to self-destructive behavior.")
        self.create_slider(parent, 'CFI', 'Conflict Freq./Intensity', 5, 0, 10,
                           "High frequency and intensity of conflicts.")
        self.create_slider(parent, 'DT', 'Strategic Defection', 5, 0, 10,
                           "Prioritizing self-interest over cooperation.")
        self.create_slider(parent, 'DM', 'Demographic Mismatch', 5, 0, 10,
                           "Significant misalignments in age, values, etc.")

    def populate_stability_factors(self, parent):
        ttk.Label(parent, text="Factors Decreasing Breakup Risk (0-10)", font=self.header_font).pack(anchor='w', pady=5)
        self.create_slider(parent, 'CC', 'Core Compatibility', 5, 0, 10,
                           "Shared values, goals, and emotional intelligence.")
        self.create_slider(parent, 'CI', 'Commitment Intent', 5, 0, 10,
                           "Conscious decision to maintain the relationship.")
        self.create_slider(parent, 'CR', 'Effective Communication', 5, 0, 10,
                           "Ability to constructively resolve conflicts.")
        self.create_slider(parent, 'PH', 'Shared Positive History', 5, 0, 10,
                           "Cumulative positive experiences strengthening the bond.")
        self.create_slider(parent, 'CB', 'Cooperative Behavior', 5, 0, 10,
                           "Consistent patterns of trust and mutual support.")
        self.create_slider(parent, 'IP', 'Intimacy & Passion', 5, 0, 10,
                           "Closeness, sharing, romance, and physical attraction.")
        self.create_slider(parent, 'RA', 'Reciprocal Attractiveness', 5, 0, 10,
                           "Mutual physical attraction and unique liking.")
        self.create_slider(parent, 'PI', 'Positive Illusions', 5, 0, 10,
                           "Tendency for partners to idealize each other.")
        self.create_slider(parent, 'NB', 'Neurochemical Balance', 5, 0, 10,
                           "Optimal interplay of bonding neurochemicals.")
        self.create_slider(parent, 'SS', 'Social Support', 5, 0, 10,
                           "Support from external social networks (family, friends).")
        self.create_slider(parent, 'HW', 'Health & Wellbeing', 5, 0, 10,
                           "Beneficial impact of the relationship on health.")

    def populate_dynamic_factors(self, parent):
        ttk.Label(parent, text="Baseline and Dynamic Factors", font=self.header_font).pack(anchor='w', pady=5)
        self.create_slider(parent, 'beta0', 'Baseline Propensity (β0)', 0, -5, 5,
                           "Inherent baseline probability of dissolution.")
        self.create_slider(parent, 'ES', 'Net External Shocks', 0, -10, 10,
                           "Impact of external events (job loss, shared success).")
        self.create_slider(parent, 'Decay', 'Implicit Decay Rate', 0.1, 0, 1,
                           "Natural decay if not actively maintained.")

    def populate_weights(self, parent):
        ttk.Label(parent, text="Factor Importance Weights (0-1)", font=self.header_font).pack(anchor='w', pady=5)
        canvas = tk.Canvas(parent, highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas, padding=(0, 0, 15, 0))
        scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        weight_factors = {
            'w_RD': 'w (Dismissal)', 'w_TN': 'w (Negativity)', 'w_SI': 'w (Sex. Incompatibility)',
            'w_AI': 'w (Attachment)', 'w_CFI': 'w (Conflict)', 'w_DT': 'w (Defection)',
            'w_DM': 'w (Mismatch)', 'w_CC': 'w (Compatibility)', 'w_CI': 'w (Commitment)',
            'w_CR': 'w (Communication)', 'w_PH': 'w (History)', 'w_CB': 'w (Cooperation)',
            'w_IP': 'w (Intimacy/Passion)', 'w_RA': 'w (Attractiveness)', 'w_PI': 'w (Illusions)',
            'w_NB': 'w (Neurochemical)', 'w_SS': 'w (Social Support)', 'w_HW': 'w (Health Impact)',
            'w_ES': 'w (External Shocks)', 'w_Decay': 'w (Decay)'
        }
        for name, text in weight_factors.items():
            self.create_slider(scrollable_frame, name, text, 0.5, 0, 1, f"Weight for {text[3:]}")

    def update_simulation(self):
        current_params = {name: var.get() for name, var in self.params.items()}
        if not current_params: return

        risk_score, contributions = calculate_breakup_risk(current_params, return_contributions=True)
        probability = sigmoid(risk_score)

        self.draw_gauge(probability)
        self.risk_score_label.config(text=f"Risk Potential Score: {risk_score:.2f}")

        # --- Update Factor Analysis ---
        sorted_factors = sorted(contributions.items(), key=lambda item: item[1])
        top_stability = [f"{i + 1}. {name}" for i, (name, val) in enumerate(sorted_factors[:3]) if val < 0]
        top_risk = [f"{i + 1}. {name}" for i, (name, val) in enumerate(reversed(sorted_factors[-3:])) if val > 0]
        self.top_stability_factors_label.config(text="\n".join(top_stability) if top_stability else "None")
        self.top_risk_factors_label.config(text="\n".join(top_risk) if top_risk else "None")

        # --- Update Plot with Color Coding ---
        self.ax_plot.clear()
        time_range = np.linspace(0, 20, 200)
        prob_over_time = np.array(
            [sigmoid(calculate_breakup_risk({**current_params, 't': t_point})) for t_point in time_range])

        self.ax_plot.plot(time_range, prob_over_time, color='black', linewidth=1.0)
        self.ax_plot.fill_between(time_range, 0, prob_over_time, where=prob_over_time < 0.33, color='#2ca02c',
                                  alpha=0.5, interpolate=True)
        self.ax_plot.fill_between(time_range, 0, prob_over_time,
                                  where=(prob_over_time >= 0.33) & (prob_over_time < 0.66), color='#ff7f0e', alpha=0.5,
                                  interpolate=True)
        self.ax_plot.fill_between(time_range, 0, prob_over_time, where=prob_over_time >= 0.66, color='#d62728',
                                  alpha=0.5, interpolate=True)

        current_t = current_params['t']
        self.ax_plot.plot(current_t, probability, 'o', markersize=8, color="black", markerfacecolor="white",
                          label=f'Current Time (t={current_t:.1f})')

        self.ax_plot.set_title("Breakup Probability Over Time")
        self.ax_plot.set_xlabel("Time (Years)")
        self.ax_plot.set_ylabel("Probability P_BU(t)")
        self.ax_plot.set_ylim(-0.05, 1.05)
        self.ax_plot.set_xlim(0, 20)
        self.ax_plot.grid(True, linestyle='--', alpha=0.6)
        self.ax_plot.legend(loc="upper left")
        self.fig_plot.tight_layout()
        self.canvas_plot.draw()


# --- 3. MAIN EXECUTION BLOCK ---
if __name__ == "__main__":
    root = tk.Tk()
    app = BreakupSimApp(root)
    root.mainloop()
