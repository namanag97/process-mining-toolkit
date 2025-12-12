"""
Visualization Module - Process Mining Toolkit
==============================================

This module provides visualization capabilities for process mining,
creating process maps, charts, and interactive visualizations.

LEARNING NOTE: Why Visualization Matters
------------------------------------------
Process mining generates complex data that's hard to understand in tables.
Visualization transforms this data into actionable insights:

1. PROCESS MAPS: Show how activities connect (the "map" of your process)
2. PERFORMANCE OVERLAYS: Highlight slow paths and bottlenecks
3. FREQUENCY OVERLAYS: Show common vs rare paths
4. COMPARISON VIEWS: Before/after, segment comparisons

Good visualization answers questions at a glance:
- "What's the main flow?"
- "Where are the bottlenecks?"
- "How complex is our process?"

Author: Process Mining Learner
Version: 1.0.0
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Set
from dataclasses import dataclass
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, Normalize
import networkx as nx
from io import BytesIO
import base64
import warnings

# Try to import graphviz for better layouts
try:
    import graphviz
    GRAPHVIZ_AVAILABLE = True
except ImportError:
    GRAPHVIZ_AVAILABLE = False
    warnings.warn("graphviz not installed. Install with: pip install graphviz")

# Try to import plotly for interactive charts
try:
    import plotly.graph_objects as go
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False


# =============================================================================
# COLOR SCHEMES AND STYLING
# =============================================================================

@dataclass
class ColorScheme:
    """
    Color scheme for process visualization.
    
    LEARNING NOTE: Color Psychology in Process Maps
    -------------------------------------------------
    Color choices significantly impact comprehension:
    
    - RED: Traditionally means "bad" - slow, bottleneck, problem
    - GREEN: Traditionally means "good" - fast, normal, optimal
    - BLUE: Neutral, often for frequency/volume
    - GRAY: Low importance, background, rare paths
    
    Edge thickness conveys magnitude:
    - Thick edges = high frequency or long duration
    - Thin edges = rare or quick transitions
    
    We use gradients to show continuous values rather than
    discrete categories.
    """
    # Node colors
    start_node_color: str = '#4CAF50'      # Green - process start
    end_node_color: str = '#F44336'        # Red - process end  
    normal_node_color: str = '#2196F3'     # Blue - regular activity
    highlight_node_color: str = '#FF9800'  # Orange - highlighted
    
    # Edge colors for frequency
    low_frequency_color: str = '#E0E0E0'   # Light gray
    high_frequency_color: str = '#1565C0'  # Dark blue
    
    # Edge colors for performance
    fast_color: str = '#4CAF50'            # Green - fast
    slow_color: str = '#F44336'            # Red - slow
    
    # Background
    background_color: str = '#FFFFFF'
    
    def get_frequency_colormap(self):
        """Get colormap for frequency visualization."""
        return LinearSegmentedColormap.from_list(
            'frequency',
            [self.low_frequency_color, self.high_frequency_color]
        )
    
    def get_performance_colormap(self):
        """Get colormap for performance visualization."""
        return LinearSegmentedColormap.from_list(
            'performance',
            [self.fast_color, '#FFEB3B', self.slow_color]  # Green -> Yellow -> Red
        )


DEFAULT_COLORS = ColorScheme()


# =============================================================================
# PROCESS MAP VISUALIZATION
# =============================================================================

class ProcessMapVisualizer:
    """
    Create process map visualizations from DFG data.
    
    LEARNING NOTE: Process Map Representations
    --------------------------------------------
    Process maps can be rendered in several ways:
    
    1. NETWORKX + MATPLOTLIB: Pure Python, always available
       - Good for static images
       - Less polished but very flexible
       
    2. GRAPHVIZ: Professional-quality graph layouts
       - Best automatic layouts for process flows
       - Requires graphviz installation
       - Exports to SVG, PDF, PNG
       
    3. PLOTLY: Interactive web-based visualizations
       - Zoom, pan, hover for details
       - Good for dashboards
       
    The layout algorithm matters:
    - HIERARCHICAL: Good for one-directional processes
    - SPRING: Good for showing clusters
    - CIRCULAR: Good for cyclic processes
    
    Example Usage:
        >>> visualizer = ProcessMapVisualizer()
        >>> fig = visualizer.draw_dfg(dfg, color_by='frequency')
        >>> fig.savefig('process_map.png', dpi=150)
    """
    
    def __init__(self, color_scheme: Optional[ColorScheme] = None):
        """
        Initialize the visualizer.
        
        Args:
            color_scheme: Custom color scheme (uses default if None)
        """
        self.colors = color_scheme or DEFAULT_COLORS
    
    def dfg_to_networkx(
        self,
        dfg: Any,  # DirectlyFollowsGraph from discovery module
        min_frequency: int = 0
    ) -> nx.DiGraph:
        """
        Convert a DFG to a NetworkX directed graph.
        
        LEARNING NOTE: Graph Representation
        -------------------------------------
        NetworkX DiGraph provides:
        - Efficient graph algorithms (shortest path, cycles, etc.)
        - Flexible attribute storage on nodes and edges
        - Integration with plotting libraries
        
        We store:
        - Node attributes: is_start, is_end, frequency
        - Edge attributes: frequency, performance
        
        Args:
            dfg: DirectlyFollowsGraph object
            min_frequency: Minimum edge frequency to include
            
        Returns:
            NetworkX DiGraph
        """
        G = nx.DiGraph()
        
        # Add nodes with attributes
        for activity in dfg.activities:
            is_start = activity in dfg.start_activities
            is_end = activity in dfg.end_activities
            
            G.add_node(activity, 
                      is_start=is_start,
                      is_end=is_end,
                      start_freq=dfg.start_activities.get(activity, 0),
                      end_freq=dfg.end_activities.get(activity, 0))
        
        # Add edges with attributes
        for (source, target), freq in dfg.edges.items():
            if freq >= min_frequency:
                perf = dfg.edge_performance.get((source, target), {})
                G.add_edge(source, target, 
                          frequency=freq,
                          mean_seconds=perf.get('mean_seconds', 0),
                          median_seconds=perf.get('median_seconds', 0))
        
        return G
    
    def draw_dfg(
        self,
        dfg: Any,
        color_by: str = 'frequency',  # 'frequency' or 'performance'
        min_frequency: int = 0,
        figsize: Tuple[int, int] = (16, 12),
        layout: str = 'hierarchical',  # 'hierarchical', 'spring', 'circular'
        show_edge_labels: bool = True,
        title: Optional[str] = None
    ) -> plt.Figure:
        """
        Draw a process map using matplotlib.
        
        LEARNING NOTE: Process Map Layout Algorithms
        ----------------------------------------------
        Different layouts work better for different process types:
        
        HIERARCHICAL (suggested for most processes):
        - Places activities in levels from left to right
        - Good for linear processes with clear progression
        - Uses DFS-based level assignment
        
        SPRING (force-directed):
        - Simulates physical springs between connected nodes
        - Related activities cluster together
        - Good for complex, non-linear processes
        
        CIRCULAR:
        - Places nodes in a circle
        - Good for cyclic processes or comparing all-to-all connections
        
        Args:
            dfg: DirectlyFollowsGraph object
            color_by: 'frequency' or 'performance' for edge coloring
            min_frequency: Minimum edge frequency to include
            figsize: Figure size in inches
            layout: Layout algorithm to use
            show_edge_labels: Whether to show frequency/time on edges
            title: Optional title for the plot
            
        Returns:
            matplotlib Figure object
        """
        G = self.dfg_to_networkx(dfg, min_frequency)
        
        if len(G.nodes()) == 0:
            fig, ax = plt.subplots(figsize=figsize)
            ax.text(0.5, 0.5, "No activities to display", 
                   ha='center', va='center', fontsize=14)
            return fig
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Calculate layout
        if layout == 'hierarchical':
            pos = self._hierarchical_layout(G)
        elif layout == 'spring':
            pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
        elif layout == 'circular':
            pos = nx.circular_layout(G)
        else:
            pos = nx.kamada_kawai_layout(G)
        
        # Get edge data for coloring
        edges = list(G.edges())
        if color_by == 'frequency':
            edge_values = [G[u][v]['frequency'] for u, v in edges]
            cmap = self.colors.get_frequency_colormap()
            color_label = "Frequency"
        else:  # performance
            edge_values = [G[u][v].get('mean_seconds', 0) for u, v in edges]
            cmap = self.colors.get_performance_colormap()
            color_label = "Avg. Time (seconds)"
        
        # Normalize values for coloring
        if edge_values and max(edge_values) > 0:
            norm = Normalize(vmin=min(edge_values), vmax=max(edge_values))
            edge_colors = [cmap(norm(v)) for v in edge_values]
            # Width proportional to frequency
            max_freq = max(G[u][v]['frequency'] for u, v in edges)
            edge_widths = [1 + 4 * G[u][v]['frequency'] / max_freq for u, v in edges]
        else:
            edge_colors = ['gray'] * len(edges)
            edge_widths = [1] * len(edges)
        
        # Node colors based on start/end
        node_colors = []
        for node in G.nodes():
            if G.nodes[node].get('is_start', False):
                node_colors.append(self.colors.start_node_color)
            elif G.nodes[node].get('is_end', False):
                node_colors.append(self.colors.end_node_color)
            else:
                node_colors.append(self.colors.normal_node_color)
        
        # Draw edges
        nx.draw_networkx_edges(
            G, pos, ax=ax,
            edge_color=edge_colors,
            width=edge_widths,
            alpha=0.7,
            arrows=True,
            arrowsize=20,
            arrowstyle='-|>',
            connectionstyle='arc3,rad=0.1',
            min_source_margin=20,
            min_target_margin=20
        )
        
        # Draw nodes
        nx.draw_networkx_nodes(
            G, pos, ax=ax,
            node_color=node_colors,
            node_size=2000,
            alpha=0.9
        )
        
        # Draw labels (wrap long activity names)
        labels = {node: self._wrap_label(node, 15) for node in G.nodes()}
        nx.draw_networkx_labels(
            G, pos, labels, ax=ax,
            font_size=8,
            font_weight='bold'
        )
        
        # Add edge labels if requested
        if show_edge_labels:
            edge_labels = {}
            for u, v in edges:
                freq = G[u][v]['frequency']
                if color_by == 'performance':
                    time_seconds = G[u][v].get('mean_seconds', 0)
                    if time_seconds > 86400:
                        time_str = f"{time_seconds/86400:.1f}d"
                    elif time_seconds > 3600:
                        time_str = f"{time_seconds/3600:.1f}h"
                    else:
                        time_str = f"{time_seconds/60:.0f}m"
                    edge_labels[(u, v)] = f"{freq}\n({time_str})"
                else:
                    edge_labels[(u, v)] = str(freq)
            
            nx.draw_networkx_edge_labels(
                G, pos, edge_labels, ax=ax,
                font_size=6,
                alpha=0.8
            )
        
        # Add legend
        legend_elements = [
            mpatches.Patch(color=self.colors.start_node_color, label='Start Activity'),
            mpatches.Patch(color=self.colors.end_node_color, label='End Activity'),
            mpatches.Patch(color=self.colors.normal_node_color, label='Activity'),
        ]
        ax.legend(handles=legend_elements, loc='upper left')
        
        # Add colorbar for edge colors
        if edge_values and max(edge_values) > 0:
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax, shrink=0.5, aspect=20)
            cbar.set_label(color_label)
        
        # Title and styling
        if title:
            ax.set_title(title, fontsize=14, fontweight='bold')
        ax.axis('off')
        plt.tight_layout()
        
        return fig
    
    def _hierarchical_layout(self, G: nx.DiGraph) -> Dict[str, Tuple[float, float]]:
        """
        Create a hierarchical (left-to-right) layout.
        
        LEARNING NOTE: Hierarchical Layout Algorithm
        ----------------------------------------------
        This layout places nodes in "levels" based on their position
        in the process flow:
        
        1. Find all start nodes (no incoming edges or marked as start)
        2. Assign level 0 to start nodes
        3. For each node, its level = max(predecessor levels) + 1
        4. Within each level, distribute nodes vertically
        
        This creates a left-to-right flow that matches how we read
        process diagrams.
        """
        if len(G.nodes()) == 0:
            return {}
        
        # Calculate levels using topological sort
        levels = {}
        
        # Start with nodes that are marked as start or have no predecessors
        start_nodes = [n for n in G.nodes() 
                      if G.nodes[n].get('is_start', False) or G.in_degree(n) == 0]
        
        if not start_nodes:
            start_nodes = list(G.nodes())[:1]
        
        for node in start_nodes:
            levels[node] = 0
        
        # BFS to assign levels
        queue = list(start_nodes)
        visited = set(start_nodes)
        
        while queue:
            node = queue.pop(0)
            for successor in G.successors(node):
                new_level = levels[node] + 1
                if successor not in levels or levels[successor] < new_level:
                    levels[successor] = new_level
                if successor not in visited:
                    visited.add(successor)
                    queue.append(successor)
        
        # Handle any unvisited nodes
        for node in G.nodes():
            if node not in levels:
                levels[node] = 0
        
        # Group nodes by level
        level_nodes = {}
        for node, level in levels.items():
            if level not in level_nodes:
                level_nodes[level] = []
            level_nodes[level].append(node)
        
        # Calculate positions
        max_level = max(levels.values()) if levels else 0
        pos = {}
        
        for level, nodes in level_nodes.items():
            x = level / (max_level + 1) if max_level > 0 else 0.5
            n_nodes = len(nodes)
            for i, node in enumerate(sorted(nodes)):
                y = (i + 0.5) / n_nodes if n_nodes > 0 else 0.5
                pos[node] = (x, y)
        
        return pos
    
    def _wrap_label(self, text: str, max_width: int) -> str:
        """Wrap long labels to multiple lines."""
        if len(text) <= max_width:
            return text
        
        words = text.split()
        lines = []
        current_line = []
        current_length = 0
        
        for word in words:
            if current_length + len(word) + 1 <= max_width:
                current_line.append(word)
                current_length += len(word) + 1
            else:
                if current_line:
                    lines.append(' '.join(current_line))
                current_line = [word]
                current_length = len(word)
        
        if current_line:
            lines.append(' '.join(current_line))
        
        return '\n'.join(lines)
    
    def export_to_graphviz(
        self,
        dfg: Any,
        output_path: str = 'process_map',
        format: str = 'png',
        min_frequency: int = 0,
        color_by: str = 'frequency'
    ) -> Optional[str]:
        """
        Export process map using Graphviz for professional quality.
        
        LEARNING NOTE: Graphviz for Process Maps
        ------------------------------------------
        Graphviz produces publication-quality process diagrams using
        the DOT language. It excels at:
        
        - Automatic layout optimization
        - Handling large graphs
        - Multiple output formats (PNG, SVG, PDF)
        - Professional appearance
        
        The DOT layout engine "dot" is specifically designed for
        directed graphs like process maps.
        
        Args:
            dfg: DirectlyFollowsGraph object
            output_path: Path for output (without extension)
            format: Output format ('png', 'svg', 'pdf')
            min_frequency: Minimum edge frequency to include
            color_by: 'frequency' or 'performance'
            
        Returns:
            Path to generated file, or None if graphviz unavailable
        """
        if not GRAPHVIZ_AVAILABLE:
            print("Graphviz not available. Install with: pip install graphviz")
            return None
        
        # Create Graphviz digraph
        dot = graphviz.Digraph(
            name='ProcessMap',
            format=format,
            graph_attr={
                'rankdir': 'LR',  # Left to right
                'splines': 'ortho',  # Orthogonal edges
                'nodesep': '0.5',
                'ranksep': '0.8',
                'bgcolor': 'white'
            },
            node_attr={
                'shape': 'box',
                'style': 'rounded,filled',
                'fontname': 'Helvetica',
                'fontsize': '10'
            },
            edge_attr={
                'fontname': 'Helvetica',
                'fontsize': '8'
            }
        )
        
        # Calculate edge value ranges for coloring
        frequencies = [f for f in dfg.edges.values() if f >= min_frequency]
        max_freq = max(frequencies) if frequencies else 1
        
        times = [dfg.edge_performance.get(e, {}).get('mean_seconds', 0) 
                for e in dfg.edges.keys()]
        max_time = max(times) if times else 1
        
        # Add nodes
        for activity in dfg.activities:
            is_start = activity in dfg.start_activities
            is_end = activity in dfg.end_activities
            
            if is_start:
                color = self.colors.start_node_color
            elif is_end:
                color = self.colors.end_node_color
            else:
                color = self.colors.normal_node_color
            
            dot.node(activity, activity, fillcolor=color, fontcolor='white')
        
        # Add edges
        for (source, target), freq in dfg.edges.items():
            if freq < min_frequency:
                continue
            
            # Calculate edge width
            penwidth = str(1 + 4 * freq / max_freq)
            
            # Calculate edge color
            if color_by == 'performance':
                time_val = dfg.edge_performance.get((source, target), {}).get('mean_seconds', 0)
                ratio = time_val / max_time if max_time > 0 else 0
                # Green to Yellow to Red gradient
                if ratio < 0.5:
                    color = '#4CAF50'  # Green
                elif ratio < 0.75:
                    color = '#FFEB3B'  # Yellow
                else:
                    color = '#F44336'  # Red
            else:
                ratio = freq / max_freq
                # Light to dark blue
                intensity = int(128 + 127 * ratio)
                color = f'#{intensity:02x}{intensity:02x}FF'
            
            # Edge label
            if color_by == 'performance':
                time_seconds = dfg.edge_performance.get((source, target), {}).get('mean_seconds', 0)
                if time_seconds > 86400:
                    label = f"{freq} ({time_seconds/86400:.1f}d)"
                elif time_seconds > 3600:
                    label = f"{freq} ({time_seconds/3600:.1f}h)"
                else:
                    label = f"{freq} ({time_seconds/60:.0f}m)"
            else:
                label = str(freq)
            
            dot.edge(source, target, label=label, color=color, penwidth=penwidth)
        
        # Render
        output_file = dot.render(output_path, cleanup=True)
        print(f"Process map saved to: {output_file}")
        
        return output_file


# =============================================================================
# CHART VISUALIZATIONS
# =============================================================================

class ChartVisualizer:
    """
    Create various charts for process mining analysis.
    
    LEARNING NOTE: Supporting Visualizations
    ------------------------------------------
    Beyond process maps, other charts are essential:
    
    - BAR CHARTS: Activity frequencies, variant counts
    - HISTOGRAMS: Cycle time distribution
    - TIME SERIES: Throughput over time
    - HEATMAPS: Resource-activity matrix
    
    These complementary views provide context that process maps alone cannot.
    """
    
    def __init__(self, color_scheme: Optional[ColorScheme] = None):
        """Initialize with optional color scheme."""
        self.colors = color_scheme or DEFAULT_COLORS
    
    def plot_activity_frequency(
        self,
        df: pd.DataFrame,
        activity_col: str = 'activity',
        top_n: int = 15,
        figsize: Tuple[int, int] = (12, 6)
    ) -> plt.Figure:
        """
        Plot activity frequency as a horizontal bar chart.
        
        Args:
            df: Event log DataFrame
            activity_col: Column name for activity
            top_n: Number of top activities to show
            figsize: Figure size
            
        Returns:
            matplotlib Figure
        """
        activity_counts = df[activity_col].value_counts().head(top_n)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        bars = ax.barh(
            range(len(activity_counts)),
            activity_counts.values,
            color=self.colors.normal_node_color,
            alpha=0.8
        )
        
        ax.set_yticks(range(len(activity_counts)))
        ax.set_yticklabels(activity_counts.index)
        ax.invert_yaxis()  # Top activity on top
        ax.set_xlabel('Frequency')
        ax.set_title(f'Top {top_n} Activities by Frequency')
        
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, activity_counts.values)):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                   f'{val:,}', va='center', fontsize=9)
        
        plt.tight_layout()
        return fig
    
    def plot_cycle_time_distribution(
        self,
        case_durations: pd.DataFrame,
        duration_col: str = 'duration_days',
        bins: int = 50,
        figsize: Tuple[int, int] = (12, 6),
        log_scale: bool = False
    ) -> plt.Figure:
        """
        Plot histogram of case cycle times.
        
        LEARNING NOTE: Cycle Time Distribution Shapes
        -----------------------------------------------
        The shape of the distribution reveals process characteristics:
        
        - NORMAL (bell curve): Consistent, predictable process
        - RIGHT-SKEWED: Most cases fast, some outliers very slow
        - BIMODAL (two peaks): Mix of two different process types
        - LONG TAIL: Problem cases that need investigation
        
        Log scale often helps visualize right-skewed data.
        
        Args:
            case_durations: DataFrame with duration values
            duration_col: Column name for duration
            bins: Number of histogram bins
            figsize: Figure size
            log_scale: Use logarithmic x-axis
            
        Returns:
            matplotlib Figure
        """
        data = case_durations[duration_col].dropna()
        
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.hist(data, bins=bins, color=self.colors.normal_node_color, 
               alpha=0.7, edgecolor='white')
        
        # Add statistics lines
        median_val = data.median()
        mean_val = data.mean()
        p90_val = data.quantile(0.90)
        
        ax.axvline(median_val, color='green', linestyle='--', linewidth=2, 
                  label=f'Median: {median_val:.1f}')
        ax.axvline(mean_val, color='orange', linestyle='--', linewidth=2,
                  label=f'Mean: {mean_val:.1f}')
        ax.axvline(p90_val, color='red', linestyle='--', linewidth=2,
                  label=f'90th %ile: {p90_val:.1f}')
        
        if log_scale:
            ax.set_xscale('log')
        
        ax.set_xlabel(f'Duration ({duration_col})')
        ax.set_ylabel('Number of Cases')
        ax.set_title('Cycle Time Distribution')
        ax.legend()
        
        plt.tight_layout()
        return fig
    
    def plot_variant_frequency(
        self,
        variants: List[Any],  # List of ProcessVariant from discovery
        top_n: int = 10,
        figsize: Tuple[int, int] = (12, 6)
    ) -> plt.Figure:
        """
        Plot top variants by frequency.
        
        Args:
            variants: List of ProcessVariant objects
            top_n: Number of variants to show
            figsize: Figure size
            
        Returns:
            matplotlib Figure
        """
        top_variants = variants[:top_n]
        
        fig, ax = plt.subplots(figsize=figsize)
        
        labels = [f"V{i+1}" for i in range(len(top_variants))]
        frequencies = [v.frequency for v in top_variants]
        
        bars = ax.bar(labels, frequencies, color=self.colors.normal_node_color, alpha=0.8)
        
        ax.set_xlabel('Variant')
        ax.set_ylabel('Frequency')
        ax.set_title(f'Top {top_n} Process Variants')
        
        # Add percentage labels
        total = sum(v.frequency for v in variants)
        for bar, freq in zip(bars, frequencies):
            percentage = freq / total * 100
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                   f'{percentage:.1f}%', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        return fig
    
    def plot_throughput_timeline(
        self,
        throughput_df: pd.DataFrame,
        figsize: Tuple[int, int] = (14, 6)
    ) -> plt.Figure:
        """
        Plot throughput over time.
        
        Args:
            throughput_df: DataFrame from performance.analyze_throughput()
            figsize: Figure size
            
        Returns:
            matplotlib Figure
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)
        
        x = range(len(throughput_df))
        labels = [str(p) for p in throughput_df['period']]
        
        # Top: Started vs Completed
        ax1.bar(x, throughput_df['cases_started'], 
               label='Started', color=self.colors.start_node_color, alpha=0.7, width=0.4)
        ax1.bar([i + 0.4 for i in x], throughput_df['cases_completed'],
               label='Completed', color=self.colors.end_node_color, alpha=0.7, width=0.4)
        ax1.set_ylabel('Cases')
        ax1.set_title('Cases Started vs Completed')
        ax1.legend()
        
        # Bottom: Cumulative open cases
        ax2.fill_between(x, throughput_df['cumulative_open'], 
                        color=self.colors.normal_node_color, alpha=0.5)
        ax2.plot(x, throughput_df['cumulative_open'], 
                color=self.colors.normal_node_color, linewidth=2)
        ax2.set_ylabel('Open Cases')
        ax2.set_xlabel('Period')
        ax2.set_title('Cumulative Open Cases (Backlog)')
        
        # Set x-axis labels (show every nth for readability)
        step = max(1, len(labels) // 10)
        ax2.set_xticks(x[::step])
        ax2.set_xticklabels(labels[::step], rotation=45, ha='right')
        
        plt.tight_layout()
        return fig
    
    def plot_resource_heatmap(
        self,
        df: pd.DataFrame,
        activity_col: str = 'activity',
        resource_col: str = 'resource',
        top_n_resources: int = 20,
        top_n_activities: int = 15,
        figsize: Tuple[int, int] = (14, 10)
    ) -> plt.Figure:
        """
        Plot heatmap showing resource-activity relationships.
        
        LEARNING NOTE: Resource-Activity Heatmaps
        -------------------------------------------
        This visualization reveals:
        - SPECIALIZATION: Resources focused on specific activities
        - GENERALISTS: Resources doing many activity types
        - GAPS: Activities that only few resources can do
        - AUTOMATION: Patterns suggesting batch/automated work
        
        Args:
            df: Event log DataFrame
            activity_col, resource_col: Column names
            top_n_resources, top_n_activities: Limit displayed items
            figsize: Figure size
            
        Returns:
            matplotlib Figure
        """
        if resource_col not in df.columns:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No resource data available", ha='center', va='center')
            return fig
        
        # Create cross-tabulation
        crosstab = pd.crosstab(df[resource_col], df[activity_col])
        
        # Get top resources and activities
        top_resources = df[resource_col].value_counts().head(top_n_resources).index
        top_activities = df[activity_col].value_counts().head(top_n_activities).index
        
        crosstab = crosstab.loc[crosstab.index.isin(top_resources), 
                               crosstab.columns.isin(top_activities)]
        
        fig, ax = plt.subplots(figsize=figsize)
        
        im = ax.imshow(crosstab.values, cmap='Blues', aspect='auto')
        
        ax.set_xticks(range(len(crosstab.columns)))
        ax.set_yticks(range(len(crosstab.index)))
        ax.set_xticklabels(crosstab.columns, rotation=45, ha='right', fontsize=8)
        ax.set_yticklabels(crosstab.index, fontsize=8)
        
        ax.set_xlabel('Activity')
        ax.set_ylabel('Resource')
        ax.set_title('Resource-Activity Heatmap')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Frequency')
        
        plt.tight_layout()
        return fig


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def visualize_dfg(dfg: Any, output_path: Optional[str] = None, **kwargs) -> plt.Figure:
    """
    Convenience function to visualize a DFG.
    
    Args:
        dfg: DirectlyFollowsGraph object
        output_path: If provided, save to this path
        **kwargs: Additional arguments for ProcessMapVisualizer.draw_dfg()
        
    Returns:
        matplotlib Figure
    """
    viz = ProcessMapVisualizer()
    fig = viz.draw_dfg(dfg, **kwargs)
    
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved to: {output_path}")
    
    return fig


def save_all_charts(
    df: pd.DataFrame,
    dfg: Any,
    variants: List[Any],
    output_dir: str = 'charts'
):
    """
    Generate and save all standard charts.
    
    Args:
        df: Event log DataFrame
        dfg: DirectlyFollowsGraph
        variants: List of ProcessVariant
        output_dir: Directory to save charts
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    viz = ProcessMapVisualizer()
    charts = ChartVisualizer()
    
    # Process map
    fig = viz.draw_dfg(dfg, color_by='frequency', title='Process Map (Frequency)')
    fig.savefig(f'{output_dir}/process_map_frequency.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # Activity frequency
    fig = charts.plot_activity_frequency(df)
    fig.savefig(f'{output_dir}/activity_frequency.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # Variant frequency
    fig = charts.plot_variant_frequency(variants)
    fig.savefig(f'{output_dir}/variant_frequency.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print(f"Charts saved to: {output_dir}/")


# =============================================================================
# MAIN EXECUTION (for testing)
# =============================================================================

if __name__ == "__main__":
    """
    Test the visualization module.
    """
    print("=" * 70)
    print("Visualization Module - Process Mining Toolkit")
    print("=" * 70)
    
    from parser import XESParser, sample_cases
    from discovery import ProcessDiscovery
    import sys
    
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
    else:
        filepath = "../data/BPI_Challenge_2019.xes"
    
    print(f"\nLoading event log: {filepath}")
    
    try:
        # Parse and sample
        parser = XESParser(show_progress=True)
        df = parser.parse(filepath)
        df_sample = sample_cases(df, n=500)
        print(f"Sample: {len(df_sample)} events")
        
        # Discover DFG
        discovery = ProcessDiscovery()
        dfg = discovery.dfg_discovery(df_sample)
        variants = discovery.extract_variants(df_sample)
        
        print("\n" + "=" * 70)
        print("GENERATING VISUALIZATIONS")
        print("=" * 70)
        
        # Process map visualizer
        viz = ProcessMapVisualizer()
        
        # Filter for readability (at least 10 occurrences)
        print("\nDrawing process map (matplotlib)...")
        fig = viz.draw_dfg(
            dfg, 
            min_frequency=10,
            color_by='frequency',
            title='Process Map - Frequency View'
        )
        fig.savefig('process_map_test.png', dpi=150, bbox_inches='tight')
        print("  Saved: process_map_test.png")
        plt.close(fig)
        
        # Try graphviz export
        if GRAPHVIZ_AVAILABLE:
            print("\nExporting to Graphviz...")
            viz.export_to_graphviz(dfg, 'process_map_graphviz', min_frequency=10)
        
        # Chart visualizations
        charts = ChartVisualizer()
        
        print("\nDrawing activity frequency chart...")
        fig = charts.plot_activity_frequency(df_sample)
        fig.savefig('activity_frequency_test.png', dpi=150, bbox_inches='tight')
        print("  Saved: activity_frequency_test.png")
        plt.close(fig)
        
        print("\nDrawing variant frequency chart...")
        fig = charts.plot_variant_frequency(variants)
        fig.savefig('variant_frequency_test.png', dpi=150, bbox_inches='tight')
        print("  Saved: variant_frequency_test.png")
        plt.close(fig)
        
        print("\n" + "=" * 70)
        print("Visualization complete!")
        print("=" * 70)
        
    except FileNotFoundError:
        print(f"File not found: {filepath}")
        print("\nTo test, provide the path to your XES file:")
        print("  python visualization.py /path/to/your/file.xes")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
