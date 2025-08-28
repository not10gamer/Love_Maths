# Partner Finding Probability Simulator
#
# This program implements the conceptual equation for finding a partner (P_FP)
# based on a logistic regression model (sigmoid function). It allows users
# to interactively adjust various physical, mental, sexual, and external
# factors and their weights to see the impact on the final probability.
#
# Required libraries:
# - tkinter: For the GUI (standard with Python)
# - numpy: For numerical operations (pip install numpy)
# - matplotlib: For plotting (pip install matplotlib)

import tkinter as tk
from tkinter import ttk, font
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.patches as patches


# --- 0. HELPER CLASSES ---

class ToolTip:
    """
    Creates a tooltip pop-up for a given widget to display help text.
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


class ScrollableFrame(ttk.Frame):
    """
    A scrollable frame widget that can contain other widgets.
    """

    def __init__(self, container, *args, **kwargs):
        super().__init__(container, *args, **kwargs)
        canvas = tk.Canvas(self, highlightthickness=0, background='#f0f0f0')
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        self.scrollable_frame = ttk.Frame(canvas, style="TFrame")
        
        style = ttk.Style()
        style.configure("TFrame", background='#f0f0f0')


        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")


# --- 1. CORE EQUATION LOGIC ---

def sigmoid(x):
    """Sigmoid function to map any real value to a probability between 0 and 1."""
    # Add a clip to prevent overflow with large negative exponents
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


def calculate_partner_probability(params):
    """
    Calculates the final probability P_FP based on the derived equation.
    Z = beta_0 + sum(w*Trait) + epsilon
    P_FP = sigmoid(Z)
    """
    # Calculate the weighted sum for each category
    physical_sum = (params['w_p1'] * params['A_Consensus'] +
                    params['w_p2'] * params['A_Unique'] +
                    params['w_p3'] * params['A_Reciprocity'] +
                    params['w_p4'] * params['A_BioSignal'])

    mental_sum = (params['w_m1'] * params['C_Core'] +
                  params['w_m2'] * params['C_Intent'] +
                  params['w_m3'] * params['C_Strategy'] +
                  params['w_m4'] * params['C_Flexibility'])

    sexual_sum = (params['w_s1'] * params['S_Drive'] +
                  params['w_s2'] * params['S_ReproValue'] +
                  params['w_s3'] * params['S_Chemistry'])

    external_sum = (params['w_e1'] * params['E_Demog'] +
                    params['w_e2'] * params['E_Opportunity'] +
                    params['w_e3'] * params['E_TechInfluence'])

    # Calculate the total Z-score
    z_score = (params['beta_0'] +
               physical_sum +
               mental_sum +
               sexual_sum +
               external_sum +
               params['epsilon'])

    # Calculate the final probability using the sigmoid function
    final_prob = sigmoid(z_score)

    return {
        'Z_Score': z_score,
        'P_Final': final_prob,
        'Physical_Contrib': physical_sum,
        'Mental_Contrib': mental_sum,
        'Sexual_Contrib': sexual_sum,
        'External_Contrib': external_sum,
    }


# --- 2. TKINTER GUI APPLICATION ---

class PartnerSimApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Partner Finding Probability Simulator (P_FP)")
        self.root.geometry("1300x900")
        self.root.configure(background='#f0f0f0')

        # --- Style ---
        style = ttk.Style(self.root)
        style.theme_use('clam')
        style.configure("TLabel", font=("Helvetica", 10), background='#f0f0f0')
        style.configure("Bold.TLabel", font=("Helvetica", 11, "bold"), background='#f0f0f0')
        style.configure("TFrame", background='#f0f0f0')
        style.configure("TScale", background='#f0f0f0')


        # --- Main layout frames ---
        control_panel = ScrollableFrame(self.root)
        control_panel.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)
        control_frame = control_panel.scrollable_frame

        plot_frame = ttk.Frame(self.root, padding="10")
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.vars = {}
        self.create_all_controls(control_frame)

        # --- Matplotlib Canvas Setup ---
        self.fig = plt.figure(figsize=(8, 8), tight_layout=True, facecolor='#f0f0f0')
        gs = self.fig.add_gridspec(2, 1, height_ratios=[1, 1.2])
        self.ax1 = self.fig.add_subplot(gs[0])  # For bar chart
        self.ax2 = self.fig.add_subplot(gs[1])  # For gauge

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.update_plots()

    def create_slider(self, parent, text, from_, to, initial_value, tooltip_text, is_weight=False):
        """Helper function to create a labeled slider."""
        key = text.split('(')[0].strip().replace(' ', '_')
        if "β₀" in text: key = 'beta_0'
        elif "ε" in text: key = 'epsilon'

        if is_weight:
            if "Consensus" in text: key = "w_p1"
            elif "Unique" in text: key = "w_p2"
            elif "Reciprocity" in text: key = "w_p3"
            elif "BioSignal" in text: key = "w_p4"
            elif "Core" in text: key = "w_m1"
            elif "Intent" in text: key = "w_m2"
            elif "Strategy" in text: key = "w_m3"
            elif "Flexibility" in text: key = "w_m4"
            elif "Drive" in text: key = "w_s1"
            elif "ReproValue" in text: key = "w_s2"
            elif "Chemistry" in text: key = "w_s3"
            elif "Demog" in text: key = "w_e1"
            elif "Opportunity" in text: key = "w_e2"
            elif "TechInfluence" in text: key = "w_e3"

        var = tk.DoubleVar(value=initial_value)
        self.vars[key] = var

        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=2, padx=5)

        label_text = text if not is_weight else "└─ Weight"
        label_width = 25 if not is_weight else 10
        label_anchor = 'w' if not is_weight else 'e'
        label = ttk.Label(frame, text=label_text, width=label_width, anchor=label_anchor)
        label.pack(side=tk.LEFT)

        value_label = ttk.Label(frame, text=f"{var.get():.2f}", width=5, anchor='e')
        value_label.pack(side=tk.RIGHT, padx=(5, 0))

        slider = ttk.Scale(frame, from_=from_, to=to, orient=tk.HORIZONTAL, variable=var,
                           command=lambda v, lbl=value_label: self.update_label_and_plots(v, lbl))
        slider.pack(fill=tk.X, expand=True)

        ToolTip(slider, tooltip_text)
        return var

    def create_all_controls(self, parent):
        """Creates and organizes all the UI sliders."""

        ttk.Label(parent, text="Global Parameters", style="Bold.TLabel").pack(pady=(0, 5), anchor='w')
        self.create_slider(parent, "β₀ (Intercept)", -5.0, 5.0, -1.0,
                           "Baseline propensity for finding a partner, independent of traits.")
        self.create_slider(parent, "ε (Stochasticity)", -3.0, 3.0, 0.0,
                           "Represents random chance or 'luck'. Positive is good luck, negative is bad luck.")
        ttk.Separator(parent, orient='horizontal').pack(fill='x', pady=10)

        ttk.Label(parent, text="I. Physical Traits", style="Bold.TLabel").pack(pady=(0, 5), anchor='w')
        self.create_slider(parent, "A_Consensus", 0, 1, 0.7, "Widely perceived attractiveness (e.g., facial symmetry).")
        self.create_slider(parent, "Weight: P (Consensus)", -1, 1, 0.5, "Importance of consensual attractiveness.", is_weight=True)
        self.create_slider(parent, "A_Unique", 0, 1, 0.5, "Polarizing traits that are highly attractive to a niche group.")
        self.create_slider(parent, "Weight: P (Unique)", -1, 1, 0.2, "Importance of unique appeal.", is_weight=True)
        self.create_slider(parent, "A_Reciprocity", 0, 1, 0.8, "How well your attractiveness level matches a potential partner's.")
        self.create_slider(parent, "Weight: P (Reciprocity)", -1, 1, 0.4, "Importance of matching attractiveness levels.", is_weight=True)
        self.create_slider(parent, "A_BioSignal", 0, 1, 0.4, "Subconscious signals like pheromones or stress responses.")
        self.create_slider(parent, "Weight: P (BioSignal)", -1, 1, 0.1, "Importance of biological signals.", is_weight=True)
        ttk.Separator(parent, orient='horizontal').pack(fill='x', pady=10)

        ttk.Label(parent, text="II. Mental/Psychological Traits", style="Bold.TLabel").pack(pady=(0, 5), anchor='w')
        self.create_slider(parent, "C_Core", 0, 1, 0.8, "Shared values, emotional intelligence, and communication skills.")
        self.create_slider(parent, "Weight: M (Core)", -1, 1, 0.8, "Importance of core compatibility.", is_weight=True)
        self.create_slider(parent, "C_Intent", 0, 1, 0.9, "Genuine desire for a committed relationship.")
        self.create_slider(parent, "Weight: M (Intent)", -1, 1, 0.6, "Importance of shared relationship intent.", is_weight=True)
        self.create_slider(parent, "C_Strategy", 0, 1, 0.6, "Effective use of dating strategies (e.g., taking initiative).")
        self.create_slider(parent, "Weight: M (Strategy)", -1, 1, 0.3, "Importance of strategic engagement.", is_weight=True)
        self.create_slider(parent, "C_Flexibility", 0, 1, 0.7, "Willingness to relax rigid 'deal-breaker' criteria.")
        self.create_slider(parent, "Weight: M (Flexibility)", -1, 1, 0.4, "Importance of preference flexibility.", is_weight=True)
        ttk.Separator(parent, orient='horizontal').pack(fill='x', pady=10)

        ttk.Label(parent, text="III. Sexual Traits", style="Bold.TLabel").pack(pady=(0, 5), anchor='w')
        self.create_slider(parent, "S_Drive", 0, 1, 0.7, "Level of sexual desire and permissiveness.")
        self.create_slider(parent, "Weight: S (Drive)", -1, 1, 0.5, "Importance of sexual drive.", is_weight=True)
        self.create_slider(parent, "S_ReproValue", 0, 1, 0.6, "Indicators of health, fertility, and genetic compatibility.")
        self.create_slider(parent, "Weight: S (ReproValue)", -1, 1, 0.3, "Importance of reproductive value.", is_weight=True)
        self.create_slider(parent, "S_Chemistry", 0, 1, 0.8, "The intangible 'spark' or sexual chemistry.")
        self.create_slider(parent, "Weight: S (Chemistry)", -1, 1, 0.7, "Importance of sexual chemistry.", is_weight=True)
        ttk.Separator(parent, orient='horizontal').pack(fill='x', pady=10)

        ttk.Label(parent, text="IV. External/Contextual Factors", style="Bold.TLabel").pack(pady=(0, 5), anchor='w')
        self.create_slider(parent, "E_Demog", 0, 1, 0.8, "Compatibility in age, culture, and life situation.")
        self.create_slider(parent, "Weight: E (Demog)", -1, 1, 0.5, "Importance of demographic alignment.", is_weight=True)
        self.create_slider(parent, "E_Opportunity", 0, 1, 0.6, "Size of the local dating pool and chances to meet people.")
        self.create_slider(parent, "Weight: E (Opportunity)", -1, 1, 0.7, "Importance of opportunity and proximity.", is_weight=True)
        self.create_slider(parent, "E_TechInfluence", 0, 1, 0.5, "Impact of dating apps and algorithms.")
        self.create_slider(parent, "Weight: E (TechInfluence)", -1, 1, 0.2, "Importance of technological factors.", is_weight=True)

    def update_label_and_plots(self, value, label):
        """A single callback for all sliders to update their value display and refresh plots."""
        label.config(text=f"{float(value):.2f}")
        self.update_plots()

    def get_params_from_ui(self):
        """Retrieve all current values from the UI variables."""
        return {key: var.get() for key, var in self.vars.items()}

    def update_plots(self):
        """Recalculate and redraw all visualizations."""
        params = self.get_params_from_ui()
        results = calculate_partner_probability(params)

        # --- Plot 1: Bar chart of component contributions to Z-score ---
        self.ax1.clear()
        components = ['Physical', 'Mental', 'Sexual', 'External']
        values = [results['Physical_Contrib'], results['Mental_Contrib'],
                  results['Sexual_Contrib'], results['External_Contrib']]
        colors = ['#1f77b4' if v >= 0 else '#d62728' for v in values]

        bars = self.ax1.bar(components, values, color=colors)
        self.ax1.set_title("Weighted Contribution to Z-Score", fontsize=14, weight='bold')
        self.ax1.set_ylabel("Contribution Value", fontsize=12)
        self.ax1.axhline(0, color='black', linewidth=0.8)
        self.ax1.grid(axis='y', linestyle='--', alpha=0.6)

        for bar in bars:
            yval = bar.get_height()
            self.ax1.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.05 * np.sign(yval),
                          f'{yval:.2f}', ha='center', va='bottom' if yval >= 0 else 'top')

        max_val = max(abs(v) for v in values) if values else 1
        self.ax1.set_ylim(-max_val * 1.2, max_val * 1.2)

        # --- Plot 2: Final Probability Gauge ---
        self.ax2.clear()
        final_prob = results['P_Final']

        if final_prob < 0.33: risk_text = "Low Probability"
        elif final_prob < 0.66: risk_text = "Moderate Probability"
        else: risk_text = "High Probability"
        color = plt.cm.RdYlGn(final_prob)

        self.ax2.set_xlim(-0.5, 1.5); self.ax2.set_ylim(-0.1, 1.0)
        self.ax2.set_aspect('equal'); self.ax2.axis('off')

        background = patches.Wedge((0.5, 0.1), 0.8, 0, 180, width=0.2, facecolor='#e0e0e0', edgecolor='lightgrey')
        self.ax2.add_patch(background)
        angle = final_prob * 180
        data_wedge = patches.Wedge((0.5, 0.1), 0.8, 0, angle, width=0.2, facecolor=color, edgecolor=color)
        self.ax2.add_patch(data_wedge)

        self.ax2.text(0.5, 0.4, f"{final_prob:.1%}", fontdict={'fontsize': 36, 'fontweight': 'bold'}, ha='center', va='center', color=color)
        self.ax2.text(0.5, 0.25, risk_text, fontdict={'fontsize': 12}, ha='center', va='center')
        
        self.ax2.set_title("Final Probability of Finding a Partner: $P_{FP}$", fontsize=16, weight='bold', pad=20)

        z_score_text = f"Z-Score: {results['Z_Score']:.2f}"
        epsilon_val = params['epsilon']
        epsilon_color = 'green' if epsilon_val >= 0 else 'red'
        self.ax2.text(0.5, 0.0, z_score_text, ha='center', va='center', fontsize=12)
        self.ax2.text(0.5, -0.1, f"ε: {epsilon_val:.2f}", ha='center', va='center', fontsize=12, color=epsilon_color)

        self.canvas.draw()


# --- 3. MAIN EXECUTION BLOCK ---
if __name__ == "__main__":
    root = tk.Tk()
    app = PartnerSimApp(root)
    root.mainloop()