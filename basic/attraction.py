import tkinter as tk
from tkinter import ttk, font
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.patches as patches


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


# --- 1. CORE EQUATION LOGIC ---

def sigmoid(x):
    """Sigmoid function to normalize scores into a probability."""
    return 1 / (1 + np.exp(-x))


def calculate_dating_probability(params):
    """
    Calculates the final probability P_D(A, B) based on the derived equation.
    """
    # P_Avail: Product of all filter probabilities
    p_avail = (params['p_prox'] * params['p_status'] * params['p_age'] * params['p_dealbreak'])

    # P_Attr: Weighted sum of attraction scores, normalized by sigmoid
    # The raw score is scaled to be in a reasonable range for the sigmoid, e.g., -5 to 5
    attr_score = (params['w_p'] * params['E_partner'] +
                  params['w_r'] * params['E_rel'] +
                  params['w_a'] * params['E_actor'])
    p_attr = sigmoid(10 * (attr_score - 0.5))  # Scale and center the score

    # P_Comp: Weighted sum of compatibility scores, normalized by sigmoid
    comp_score = (params['alpha'] * params['f_psych'] +
                  params['beta'] * params['g_neuro'] +
                  params['gamma'] * params['h_behav'])
    p_comp = sigmoid(10 * (comp_score - 0.5))  # Scale and center the score

    # P_Strat: Probability of successful strategic engagement
    # P(Init_A and Resp_B) + P(Init_B and Resp_A)
    # Assuming independence for simplicity in this model: P(A and B) = P(A) * P(B)
    term1 = params['p_init_a'] * params['p_resp_b']
    term2 = params['p_init_b'] * params['p_resp_a']
    p_strat = term1 + term2

    # Final Probability Calculation
    # The core probability is the product of the four main components
    core_prob = p_avail * p_attr * p_comp * p_strat

    # Apply the exogenous shock factor
    final_prob = core_prob * params['p_exog']

    # Clamp the final probability between 0 and 1
    final_prob = np.clip(final_prob, 0, 1)

    return {
        'P_Avail': p_avail,
        'P_Attr': p_attr,
        'P_Comp': p_comp,
        'P_Strat': p_strat,
        'P_Exog_Multiplier': params['p_exog'],
        'P_Final': final_prob
    }


# --- 2. TKINTER GUI APPLICATION ---

class DatingSimApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Conceptual Dating Probability Simulator")
        self.root.geometry("1200x800")

        # --- Style ---
        style = ttk.Style(self.root)
        style.theme_use('clam')
        style.configure("TLabel", font=("Helvetica", 10))
        style.configure("Bold.TLabel", font=("Helvetica", 11, "bold"))

        # --- Main layout frames ---
        control_frame = ttk.Frame(self.root, padding="15")
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 0))

        output_frame = ttk.Frame(self.root, padding="10")
        output_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # --- Fonts ---
        self.header_font = font.Font(family="Helvetica", size=11, weight="bold")

        # --- Helper for creating sliders ---
        def create_slider_with_label(parent, text, from_, to, initial_value, tooltip_text):
            var = tk.DoubleVar(value=initial_value)
            frame = ttk.Frame(parent)
            frame.pack(fill=tk.X, pady=2, padx=5)

            label = ttk.Label(frame, text=text, width=25)
            label.pack(side=tk.LEFT)

            value_label = ttk.Label(frame, text=f"{var.get():.2f}", width=5, anchor='e')
            value_label.pack(side=tk.RIGHT, padx=(5, 0))

            slider = ttk.Scale(frame, from_=from_, to=to, orient=tk.HORIZONTAL, variable=var,
                               command=lambda v, lbl=value_label: self.update_label_and_plots(v, lbl))
            slider.pack(fill=tk.X, expand=True)

            ToolTip(slider, tooltip_text)
            return var

        # --- Create all UI controls ---
        self.vars = {}

        # P_Avail Section
        ttk.Label(control_frame, text="1. Availability Filters", style="Bold.TLabel").pack(pady=(0, 5), anchor='w')
        self.vars['p_prox'] = create_slider_with_label(control_frame, "Geographic Proximity", 0, 1, 0.8,
                                                       "Likelihood of being in the same area.")
        self.vars['p_status'] = create_slider_with_label(control_frame, "Relationship Status", 0, 1, 0.9,
                                                         "Likelihood both are single/seeking.")
        self.vars['p_age'] = create_slider_with_label(control_frame, "Age Compatibility", 0, 1, 0.95,
                                                      "Likelihood of matching age preferences.")
        self.vars['p_dealbreak'] = create_slider_with_label(control_frame, "Met Deal-breakers", 0, 1, 0.7,
                                                            "Likelihood of meeting core non-negotiables.")

        ttk.Separator(control_frame, orient='horizontal').pack(fill='x', pady=10)

        # P_Attr Section
        ttk.Label(control_frame, text="2. Mutual Attraction", style="Bold.TLabel").pack(pady=(0, 5), anchor='w')
        self.vars['E_partner'] = create_slider_with_label(control_frame, "Partner Effect (Desirability)", 0, 1, 0.7,
                                                          "Consensual desirability (e.g., attractiveness).")
        self.vars['E_rel'] = create_slider_with_label(control_frame, "Relationship Effect (Chemistry)", 0, 1, 0.8,
                                                      "Unique 'spark' or chemistry between A and B.")
        self.vars['E_actor'] = create_slider_with_label(control_frame, "Actor Effect (Openness)", 0, 1, 0.6,
                                                        "General openness to attraction.")
        self.vars['w_p'] = create_slider_with_label(control_frame, "Weight: Partner", 0, 1, 0.4,
                                                    "Importance of general desirability.")
        self.vars['w_r'] = create_slider_with_label(control_frame, "Weight: Relationship", 0, 1, 0.5,
                                                    "Importance of unique chemistry.")
        self.vars['w_a'] = create_slider_with_label(control_frame, "Weight: Actor", 0, 1, 0.1,
                                                    "Importance of general openness.")

        ttk.Separator(control_frame, orient='horizontal').pack(fill='x', pady=10)

        # P_Comp Section
        ttk.Label(control_frame, text="3. Deeper Compatibility", style="Bold.TLabel").pack(pady=(0, 5), anchor='w')
        self.vars['f_psych'] = create_slider_with_label(control_frame, "Psychological Alignment", 0, 1, 0.75,
                                                        "Shared values, emotional intelligence, etc.")
        self.vars['g_neuro'] = create_slider_with_label(control_frame, "Neurochemical Bond", 0, 1, 0.6,
                                                        "Hormonal/neurotransmitter compatibility.")
        self.vars['h_behav'] = create_slider_with_label(control_frame, "Behavioral Strategy", 0, 1, 0.8,
                                                        "Cooperation, positive illusions, etc.")
        self.vars['alpha'] = create_slider_with_label(control_frame, "Weight: Psych", 0, 1, 0.5,
                                                      "Importance of psychological factors.")
        self.vars['beta'] = create_slider_with_label(control_frame, "Weight: Neuro", 0, 1, 0.2,
                                                     "Importance of neurochemical factors.")
        self.vars['gamma'] = create_slider_with_label(control_frame, "Weight: Behav", 0, 1, 0.3,
                                                      "Importance of behavioral factors.")

        ttk.Separator(control_frame, orient='horizontal').pack(fill='x', pady=10)

        # P_Strat Section
        ttk.Label(control_frame, text="4. Strategic Engagement", style="Bold.TLabel").pack(pady=(0, 5), anchor='w')
        self.vars['p_init_a'] = create_slider_with_label(control_frame, "P(A Initiates)", 0, 1, 0.5,
                                                         "Probability that person A will make a move.")
        self.vars['p_resp_b'] = create_slider_with_label(control_frame, "P(B Responds | A Initiates)", 0, 1, 0.7,
                                                         "Probability B responds positively if A initiates.")
        self.vars['p_init_b'] = create_slider_with_label(control_frame, "P(B Initiates)", 0, 1, 0.4,
                                                         "Probability that person B will make a move.")
        self.vars['p_resp_a'] = create_slider_with_label(control_frame, "P(A Responds | B Initiates)", 0, 1, 0.8,
                                                         "Probability A responds positively if B initiates.")

        ttk.Separator(control_frame, orient='horizontal').pack(fill='x', pady=10)

        # P_Exog Section
        ttk.Label(control_frame, text="5. Exogenous Factors", style="Bold.TLabel").pack(pady=(0, 5), anchor='w')
        self.vars['p_exog'] = create_slider_with_label(control_frame, "Stochastic Shock (Luck)", 0.5, 1.5, 1.0,
                                                       "External random events. >1 is good luck, <1 is bad luck.")

        # --- Matplotlib Canvas Setup ---
        self.fig = plt.figure(figsize=(8, 8), tight_layout=True, facecolor='#f0f0f0')
        gs = self.fig.add_gridspec(2, 1, height_ratios=[1, 1.2])
        self.ax1 = self.fig.add_subplot(gs[0])  # For bar chart
        self.ax2 = self.fig.add_subplot(gs[1])  # For gauge

        self.canvas = FigureCanvasTkAgg(self.fig, master=output_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.update_plots()

    def update_label_and_plots(self, value, label):
        """A single callback for all sliders."""
        label.config(text=f"{float(value):.2f}")
        self.update_plots()

    def get_params_from_ui(self):
        """Retrieve all current values from the UI variables."""
        return {key: var.get() for key, var in self.vars.items()}

    def update_plots(self):
        """Recalculate and redraw all visualizations."""
        params = self.get_params_from_ui()
        results = calculate_dating_probability(params)

        # --- Plot 1: Bar chart of components ---
        self.ax1.clear()
        components = ['Availability', 'Attraction', 'Compatibility', 'Strategy']
        values = [results['P_Avail'], results['P_Attr'], results['P_Comp'], results['P_Strat']]

        bars = self.ax1.barh(components, values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
        self.ax1.set_title("Probability Component Breakdown", fontsize=14, weight='bold')
        self.ax1.set_xlabel("Probability", fontsize=12)
        self.ax1.set_xlim(0, 1)
        self.ax1.invert_yaxis()
        self.ax1.grid(axis='x', linestyle='--', alpha=0.6)

        # Add value labels to bars
        for bar in bars:
            width = bar.get_width()
            self.ax1.text(width + 0.01, bar.get_y() + bar.get_height() / 2.,
                          f'{width:.2f}', va='center', fontsize=10)

        # --- Plot 2: Final Probability Gauge ---
        self.ax2.clear()
        final_prob = results['P_Final']

        # Determine color and text based on probability
        if final_prob < 0.33:
            risk_text = "Low Probability"
        elif final_prob < 0.66:
            risk_text = "Moderate Probability"
        else:
            risk_text = "High Probability"
        color = plt.cm.RdYlGn(final_prob)

        # Use patches for a modern gauge
        self.ax2.set_xlim(-0.5, 1.5)
        self.ax2.set_ylim(-0.1, 1.0)
        self.ax2.set_aspect('equal')
        self.ax2.axis('off')

        # Background arc
        background = patches.Wedge((0.5, 0.1), 0.8, 0, 180, width=0.2, facecolor='#e0e0e0', edgecolor='lightgrey')
        self.ax2.add_patch(background)

        # Data arc
        angle = final_prob * 180
        data_wedge = patches.Wedge((0.5, 0.1), 0.8, 0, angle, width=0.2, facecolor=color, edgecolor=color)
        self.ax2.add_patch(data_wedge)

        # Text in the middle
        self.ax2.text(0.5, 0.4, f"{final_prob:.1%}", fontdict={'fontsize': 36, 'fontweight': 'bold'}, ha='center',
                      va='center', color=color)
        self.ax2.text(0.5, 0.25, risk_text, fontdict={'fontsize': 12}, ha='center', va='center')

        self.ax2.set_title("Final Probability of Dating: $P_D(A, B)$", fontsize=16, weight='bold', pad=20)

        # Exogenous factor text
        exog_mult = results['P_Exog_Multiplier']
        exog_text = f"Luck Factor: {exog_mult:.2f}x"
        exog_color = 'green' if exog_mult >= 1.0 else 'red'
        self.ax2.text(0.5, 0.0, exog_text, ha='center', va='center', fontsize=12, color=exog_color)

        self.canvas.draw()


# --- 3. MAIN EXECUTION BLOCK ---
if __name__ == "__main__":
    root = tk.Tk()
    app = DatingSimApp(root)
    root.mainloop()