"""
Sankey Energy Flow Diagram
Visualizes energy allocation dynamics across Heavy, Mixed, and Light usage scenarios
"""

import plotly.graph_objects as go
import numpy as np

# ============================================================================
# Data Definition: Energy Breakdown by Scenario
# ============================================================================

# Energy distribution percentages (will be normalized to battery capacity)
# Format: [Screen%, CPU%, Network%, Idle%]
heavy_dist = [40, 40, 15, 5]   # Heavy: High screen + compute usage
mixed_dist = [50, 20, 20, 10]  # Mixed: Balanced usage pattern
light_dist = [30, 10, 10, 50]  # Light: Mostly idle with occasional use

# Normalize to ensure each scenario sums to 100%
heavy_dist = np.array(heavy_dist) / sum(heavy_dist) * 100
mixed_dist = np.array(mixed_dist) / sum(mixed_dist) * 100
light_dist = np.array(light_dist) / sum(light_dist) * 100

# Scenario weights (assume equal distribution across scenarios for visualization)
scenario_weights = [33.33, 33.33, 33.34]  # Heavy, Mixed, Light

# ============================================================================
# Node Definition
# ============================================================================

node_labels = [
    # Level 1: Source
    "Total Battery<br>Capacity (100%)",
    
    # Level 2: Scenarios
    "Heavy Usage<br>Scenario",
    "Mixed Usage<br>Scenario", 
    "Light Usage<br>Scenario",
    
    # Level 3: Components (Heavy)
    "Screen Energy<br>(Heavy)",
    "CPU/GPU Energy<br>(Heavy)",
    "Network/Connectivity<br>(Heavy)",
    "Base/Idle Drain<br>(Heavy)",
    
    # Level 3: Components (Mixed)
    "Screen Energy<br>(Mixed)",
    "CPU/GPU Energy<br>(Mixed)",
    "Network/Connectivity<br>(Mixed)",
    "Base/Idle Drain<br>(Mixed)",
    
    # Level 3: Components (Light)
    "Screen Energy<br>(Light)",
    "CPU/GPU Energy<br>(Light)",
    "Network/Connectivity<br>(Light)",
    "Base/Idle Drain<br>(Light)",
]

# Node colors (dark, professional palette)
node_colors = [
    "#2C3E50",  # Total Battery - Dark blue-gray
    
    "#C0392B",  # Heavy - Dark red
    "#E67E22",  # Mixed - Dark orange
    "#27AE60",  # Light - Dark green
    
    # Heavy components
    "#F39C12", "#E74C3C", "#3498DB", "#95A5A6",
    
    # Mixed components  
    "#F39C12", "#E74C3C", "#3498DB", "#95A5A6",
    
    # Light components
    "#F39C12", "#E74C3C", "#3498DB", "#95A5A6",
]

# ============================================================================
# Link Definition (The Energy Flows)
# ============================================================================

sources = []
targets = []
values = []
link_colors = []

# Level 1 → Level 2: Total Battery to Scenarios
for i, weight in enumerate(scenario_weights):
    sources.append(0)  # Total Battery
    targets.append(1 + i)  # Heavy/Mixed/Light
    values.append(weight)
    # Semi-transparent scenario colors
    link_colors.append("rgba(192, 57, 43, 0.3)" if i == 0 else 
                       "rgba(230, 126, 34, 0.3)" if i == 1 else 
                       "rgba(39, 174, 96, 0.3)")

# Level 2 → Level 3: Scenarios to Components

# Heavy Scenario → Components
for i, (pct, color) in enumerate(zip(heavy_dist, 
                                      ["rgba(243, 156, 18, 0.5)",  # Screen - Yellow/Orange
                                       "rgba(231, 76, 60, 0.5)",   # CPU - Red
                                       "rgba(52, 152, 219, 0.5)",  # Network - Blue
                                       "rgba(149, 165, 166, 0.4)"])):  # Idle - Gray
    sources.append(1)  # Heavy Scenario
    targets.append(4 + i)  # Heavy components
    values.append(scenario_weights[0] * pct / 100)
    link_colors.append(color)

# Mixed Scenario → Components
for i, (pct, color) in enumerate(zip(mixed_dist,
                                      ["rgba(243, 156, 18, 0.5)",
                                       "rgba(231, 76, 60, 0.5)",
                                       "rgba(52, 152, 219, 0.5)",
                                       "rgba(149, 165, 166, 0.4)"])):
    sources.append(2)  # Mixed Scenario
    targets.append(8 + i)  # Mixed components
    values.append(scenario_weights[1] * pct / 100)
    link_colors.append(color)

# Light Scenario → Components
for i, (pct, color) in enumerate(zip(light_dist,
                                      ["rgba(243, 156, 18, 0.5)",
                                       "rgba(231, 76, 60, 0.5)",
                                       "rgba(52, 152, 219, 0.5)",
                                       "rgba(149, 165, 166, 0.4)"])):
    sources.append(3)  # Light Scenario
    targets.append(12 + i)  # Light components
    values.append(scenario_weights[2] * pct / 100)
    link_colors.append(color)

# ============================================================================
# Create Sankey Diagram
# ============================================================================

fig = go.Figure(data=[go.Sankey(
    node=dict(
        pad=25,
        thickness=30,
        line=dict(color="#1C1C1C", width=2),
        label=node_labels,
        color=node_colors,
        customdata=[f"{label.replace('<br>', ' ')}" for label in node_labels],
        hovertemplate='<b>%{customdata}</b><br>Flow: %{value:.2f}%<extra></extra>',
    ),
    link=dict(
        source=sources,
        target=targets,
        value=values,
        color=link_colors,
        hovertemplate='%{source.label} → %{target.label}<br>Energy: %{value:.2f}%<extra></extra>',
    ),
    arrangement='snap',
    orientation='h',
)])

# ============================================================================
# Layout Styling
# ============================================================================

fig.update_layout(
    title=dict(
        text="<b>Sankey Analysis: Energy Allocation Dynamics Across Usage Profiles</b>",
        font=dict(size=22, family="Arial Black", color="#2C3E50"),
        x=0.5,
        xanchor='center',
        y=0.98,
    ),
    font=dict(size=11, family="Arial", color="#34495E"),
    plot_bgcolor='#F8F9FA',
    paper_bgcolor='#FFFFFF',
    width=1600,
    height=900,
    margin=dict(l=20, r=20, t=80, b=40),
)

# Add annotations with energy percentages
annotations_text = (
    "<b>Energy Distribution:</b><br>"
    "Heavy: Screen 40% | CPU 40% | Network 15% | Idle 5%<br>"
    "Mixed: Screen 50% | CPU 20% | Network 20% | Idle 10%<br>"
    "Light: Screen 30% | CPU 10% | Network 10% | Idle 50%"
)

fig.add_annotation(
    text=annotations_text,
    xref="paper", yref="paper",
    x=0.5, y=-0.02,
    showarrow=False,
    font=dict(size=11, color="#7F8C8D", family="Courier New"),
    align="center",
    xanchor='center',
)

# ============================================================================
# Save Outputs
# ============================================================================

# Save interactive HTML
fig.write_html("sankey_energy_flow.html")
print("✓ Interactive HTML saved: sankey_energy_flow.html")

# Save static image (requires kaleido)
try:
    fig.write_image("sankey_energy_flow.png", width=1600, height=900, scale=2)
    print("✓ High-resolution PNG saved: sankey_energy_flow.png")
except Exception as e:
    print(f"⚠ Could not save PNG (install kaleido: pip install kaleido)")
    print(f"  Error: {e}")

# Display in browser
fig.show()
print("\n✓ Sankey diagram complete! Check the HTML file for interactive version.")
