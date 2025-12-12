"""
Dashboard Module - Process Mining Toolkit
==========================================

This module provides an interactive Streamlit dashboard for process mining.

LEARNING NOTE: Why a Dashboard?
--------------------------------
Static visualizations are useful, but interactive dashboards enable:

1. EXPLORATION: Filter, zoom, drill down into data
2. ACCESSIBILITY: Non-technical stakeholders can explore
3. REAL-TIME: Update as new data arrives
4. EXPORT: Generate reports for meetings and audits

Streamlit is chosen because:
- Pure Python, no JavaScript required
- Fast to develop and iterate
- Built-in widgets and layouts
- Easy deployment options

To run this dashboard:
    streamlit run dashboard.py

Author: Process Mining Learner
Version: 1.0.0
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import io
import base64
from datetime import datetime, timedelta
import matplotlib.pyplot as plt

# Import our modules (assuming running from src directory)
import sys
sys.path.insert(0, str(Path(__file__).parent))

from parser import XESParser, sample_cases
from discovery import ProcessDiscovery
from performance import PerformanceAnalyzer
from conformance import ConformanceChecker
from visualization import ProcessMapVisualizer, ChartVisualizer


# =============================================================================
# PAGE CONFIGURATION
# =============================================================================

st.set_page_config(
    page_title="Process Mining Toolkit",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
    .metric-value {
        font-size: 2em;
        font-weight: bold;
        color: #1f77b4;
    }
    .metric-label {
        color: #666;
        font-size: 0.9em;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# SESSION STATE INITIALIZATION
# =============================================================================

def init_session_state():
    """
    Initialize Streamlit session state.
    
    LEARNING NOTE: Session State
    -----------------------------
    Streamlit reruns the entire script on each interaction.
    Session state persists data across reruns.
    
    We store:
    - df: The parsed event log DataFrame
    - dfg: The discovered DFG
    - variants: Extracted process variants
    - stats: Computed statistics
    """
    if 'df' not in st.session_state:
        st.session_state.df = None
    if 'dfg' not in st.session_state:
        st.session_state.dfg = None
    if 'variants' not in st.session_state:
        st.session_state.variants = None
    if 'stats' not in st.session_state:
        st.session_state.stats = None
    if 'filename' not in st.session_state:
        st.session_state.filename = None


# =============================================================================
# FILE UPLOAD COMPONENT
# =============================================================================

def file_upload_section():
    """
    File upload section with XES parsing.
    """
    st.sidebar.header("📁 Data Upload")
    
    uploaded_file = st.sidebar.file_uploader(
        "Upload XES File",
        type=['xes'],
        help="Upload an XES event log file (e.g., BPI_Challenge_2019.xes)"
    )
    
    # Option to use sample/pre-loaded data
    use_sample = st.sidebar.checkbox("Use sample data (1000 cases)", value=False)
    
    if uploaded_file is not None:
        if st.session_state.filename != uploaded_file.name:
            with st.spinner(f"Parsing {uploaded_file.name}..."):
                try:
                    # Save to temporary file for parsing
                    temp_path = Path("/tmp") / uploaded_file.name
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getvalue())
                    
                    # Parse
                    parser = XESParser(show_progress=False)
                    df = parser.parse(str(temp_path))
                    
                    if use_sample:
                        df = sample_cases(df, n=1000)
                    
                    st.session_state.df = df
                    st.session_state.filename = uploaded_file.name
                    
                    # Clear derived data
                    st.session_state.dfg = None
                    st.session_state.variants = None
                    st.session_state.stats = None
                    
                    st.sidebar.success(f"Loaded {len(df):,} events")
                    
                except Exception as e:
                    st.sidebar.error(f"Error parsing file: {e}")
    
    return st.session_state.df is not None


# =============================================================================
# SIDEBAR FILTERS
# =============================================================================

def sidebar_filters(df: pd.DataFrame):
    """
    Add filter controls to sidebar.
    """
    st.sidebar.header("🔧 Filters")
    
    filters = {}
    
    # Date range filter
    if 'timestamp' in df.columns:
        min_date = df['timestamp'].min()
        max_date = df['timestamp'].max()
        
        if pd.notna(min_date) and pd.notna(max_date):
            date_range = st.sidebar.date_input(
                "Date Range",
                value=(min_date.date(), max_date.date()),
                min_value=min_date.date(),
                max_value=max_date.date()
            )
            if len(date_range) == 2:
                filters['date_range'] = date_range
    
    # Activity filter
    if 'activity' in df.columns:
        activities = sorted(df['activity'].unique())
        selected_activities = st.sidebar.multiselect(
            "Activities",
            activities,
            default=None,
            help="Leave empty to include all"
        )
        if selected_activities:
            filters['activities'] = selected_activities
    
    # Minimum frequency for DFG
    filters['min_frequency'] = st.sidebar.slider(
        "Min Edge Frequency",
        min_value=1,
        max_value=100,
        value=5,
        help="Filter out rare edges in process map"
    )
    
    return filters


def apply_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """Apply filters to DataFrame."""
    filtered = df.copy()
    
    if 'date_range' in filters:
        start_date, end_date = filters['date_range']
        filtered = filtered[
            (filtered['timestamp'].dt.date >= start_date) &
            (filtered['timestamp'].dt.date <= end_date)
        ]
    
    if 'activities' in filters:
        filtered = filtered[filtered['activity'].isin(filters['activities'])]
    
    return filtered


# =============================================================================
# KPI CARDS
# =============================================================================

def render_kpi_cards(df: pd.DataFrame, stats: dict):
    """
    Render KPI summary cards.
    
    LEARNING NOTE: Key Process Indicators
    ---------------------------------------
    These KPIs provide a quick health check of the process:
    
    - Cases: Volume of work
    - Events: Total activity
    - Activities: Process complexity
    - Median Cycle Time: Typical duration
    """
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            "📊 Total Cases",
            f"{stats.get('total_cases', 0):,}"
        )
    
    with col2:
        st.metric(
            "📝 Total Events",
            f"{stats.get('total_events', 0):,}"
        )
    
    with col3:
        st.metric(
            "🏷️ Activities",
            f"{stats.get('unique_activities', 0):,}"
        )
    
    with col4:
        # Calculate median cycle time if available
        if 'events_per_case' in stats:
            avg_events = stats['events_per_case'].get('mean', 0)
            st.metric(
                "📈 Avg Events/Case",
                f"{avg_events:.1f}"
            )
    
    with col5:
        if 'date_range' in stats and stats['date_range'][0]:
            days = (stats['date_range'][1] - stats['date_range'][0]).days
            st.metric(
                "📅 Date Span",
                f"{days:,} days"
            )


# =============================================================================
# PROCESS MAP TAB
# =============================================================================

def render_process_map_tab(df: pd.DataFrame, filters: dict):
    """Render the process map visualization tab."""
    
    st.header("🗺️ Process Map")
    
    col1, col2 = st.columns([3, 1])
    
    with col2:
        color_by = st.selectbox(
            "Color By",
            ["frequency", "performance"],
            index=0
        )
        
        layout = st.selectbox(
            "Layout",
            ["hierarchical", "spring", "circular"],
            index=0
        )
        
        show_labels = st.checkbox("Show Edge Labels", value=True)
    
    # Discover or use cached DFG
    with st.spinner("Generating process map..."):
        if st.session_state.dfg is None:
            discovery = ProcessDiscovery()
            st.session_state.dfg = discovery.dfg_discovery(df)
        
        dfg = st.session_state.dfg
        
        # Create visualization
        viz = ProcessMapVisualizer()
        fig = viz.draw_dfg(
            dfg,
            min_frequency=filters.get('min_frequency', 5),
            color_by=color_by,
            layout=layout,
            show_edge_labels=show_labels,
            title=f"Process Map ({color_by.capitalize()} View)"
        )
    
    with col1:
        st.pyplot(fig)
        plt.close(fig)
    
    # DFG statistics
    st.subheader("📊 Graph Statistics")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Nodes (Activities)", len(dfg.activities))
    with col2:
        st.metric("Edges (Transitions)", len(dfg.edges))
    with col3:
        total_freq = sum(dfg.edges.values())
        st.metric("Total Transitions", f"{total_freq:,}")
    
    # Top edges table
    st.subheader("🔝 Top Transitions")
    top_edges = sorted(dfg.edges.items(), key=lambda x: x[1], reverse=True)[:10]
    
    edge_data = []
    for (source, target), freq in top_edges:
        perf = dfg.edge_performance.get((source, target), {})
        mean_time = perf.get('mean_seconds', 0)
        if mean_time > 86400:
            time_str = f"{mean_time/86400:.1f} days"
        elif mean_time > 3600:
            time_str = f"{mean_time/3600:.1f} hours"
        else:
            time_str = f"{mean_time/60:.1f} min"
        
        edge_data.append({
            'From': source,
            'To': target,
            'Frequency': freq,
            'Avg Time': time_str
        })
    
    st.dataframe(pd.DataFrame(edge_data), hide_index=True)


# =============================================================================
# VARIANTS TAB
# =============================================================================

def render_variants_tab(df: pd.DataFrame):
    """Render the process variants analysis tab."""
    
    st.header("🔀 Process Variants")
    
    # Discover or use cached variants
    with st.spinner("Extracting variants..."):
        if st.session_state.variants is None:
            discovery = ProcessDiscovery()
            st.session_state.variants = discovery.extract_variants(df)
        
        variants = st.session_state.variants
    
    # Summary statistics
    col1, col2, col3, col4 = st.columns(4)
    
    total_cases = sum(v.frequency for v in variants)
    
    with col1:
        st.metric("Unique Variants", len(variants))
    
    with col2:
        top_coverage = variants[0].frequency / total_cases if variants else 0
        st.metric("Top Variant Coverage", f"{top_coverage:.1%}")
    
    with col3:
        top_5_coverage = sum(v.frequency for v in variants[:5]) / total_cases if variants else 0
        st.metric("Top 5 Coverage", f"{top_5_coverage:.1%}")
    
    with col4:
        rework_variants = sum(1 for v in variants if v.has_loops)
        st.metric("Variants with Rework", rework_variants)
    
    # Variant chart
    st.subheader("📊 Variant Frequency Distribution")
    charts = ChartVisualizer()
    fig = charts.plot_variant_frequency(variants, top_n=10)
    st.pyplot(fig)
    plt.close(fig)
    
    # Top variants table
    st.subheader("📋 Top Variants Detail")
    
    top_n = st.slider("Number of variants to show", 5, 30, 10)
    
    variant_data = []
    for i, v in enumerate(variants[:top_n]):
        variant_data.append({
            'Rank': i + 1,
            'Frequency': v.frequency,
            '%': f"{v.frequency/total_cases:.1%}",
            'Length': v.length,
            'Has Rework': '⚠️' if v.has_loops else '✅',
            'Sequence': ' → '.join(v.sequence[:5]) + ('...' if len(v.sequence) > 5 else '')
        })
    
    st.dataframe(pd.DataFrame(variant_data), hide_index=True)
    
    # Expandable full sequence view
    with st.expander("🔍 View Full Sequences"):
        for i, v in enumerate(variants[:top_n]):
            st.markdown(f"**Variant {i+1}** ({v.frequency} cases)")
            st.code(' → '.join(v.sequence))


# =============================================================================
# PERFORMANCE TAB
# =============================================================================

def render_performance_tab(df: pd.DataFrame):
    """Render the performance analysis tab."""
    
    st.header("⏱️ Performance Analysis")
    
    analyzer = PerformanceAnalyzer()
    
    # Cycle time analysis
    st.subheader("📈 Cycle Time Distribution")
    
    case_durations = analyzer.get_case_durations(df)
    
    col1, col2 = st.columns([2, 1])
    
    with col2:
        cycle_stats = analyzer.calculate_cycle_time(df)
        
        st.metric("Median", f"{cycle_stats.median.total_seconds()/86400:.1f} days")
        st.metric("Mean", f"{cycle_stats.mean.total_seconds()/86400:.1f} days")
        st.metric("90th Percentile", f"{cycle_stats.percentile_90.total_seconds()/86400:.1f} days")
        st.metric("Max", f"{cycle_stats.max.total_seconds()/86400:.1f} days")
    
    with col1:
        charts = ChartVisualizer()
        fig = charts.plot_cycle_time_distribution(case_durations)
        st.pyplot(fig)
        plt.close(fig)
    
    # Bottleneck analysis
    st.subheader("🚧 Bottleneck Analysis")
    
    bottlenecks = analyzer.detect_bottlenecks(df, top_n=10)
    
    if bottlenecks:
        bn_data = []
        for bn in bottlenecks:
            avg_days = bn.avg_waiting_time.total_seconds() / 86400
            bn_data.append({
                'Activity': bn.activity,
                'Occurrences': bn.occurrence_count,
                'Avg Wait': f"{avg_days:.1f} days",
                'Impact Score': f"{bn.impact_score/86400:,.0f}",
            })
        
        st.dataframe(pd.DataFrame(bn_data), hide_index=True)
    else:
        st.info("No bottlenecks detected")
    
    # Rework analysis
    st.subheader("🔄 Rework Analysis")
    
    rework_list, rework_stats = analyzer.analyze_rework(df)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Rework Rate", f"{rework_stats['rework_rate']:.1%}")
    with col2:
        st.metric("Cases with Rework", rework_stats['cases_with_any_rework'])
    with col3:
        st.metric("Extra Events", rework_stats['total_extra_events'])
    
    if rework_list:
        rework_data = []
        for r in rework_list[:10]:
            rework_data.append({
                'Activity': r.activity,
                'Cases with Rework': r.cases_with_rework,
                'Extra Repetitions': r.total_repetitions,
                '% of Cases': f"{r.percentage_of_cases_with_rework:.1%}"
            })
        st.dataframe(pd.DataFrame(rework_data), hide_index=True)


# =============================================================================
# CONFORMANCE TAB
# =============================================================================

def render_conformance_tab(df: pd.DataFrame):
    """Render the conformance analysis tab."""
    
    st.header("✅ Conformance Analysis")
    
    checker = ConformanceChecker()
    
    # Happy path identification
    st.subheader("🎯 Happy Path")
    
    happy_path = checker.identify_happy_path(df)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.info(f"**Happy Path** ({happy_path.frequency} cases, {happy_path.percentage:.1%})")
        st.code(' → '.join(happy_path.sequence))
    
    with col2:
        if happy_path.avg_duration:
            st.metric("Avg Duration", f"{happy_path.avg_duration.total_seconds()/86400:.1f} days")
        st.metric("Length", f"{len(happy_path.sequence)} activities")
    
    # Conformance checking
    st.subheader("📊 Conformance Results")
    
    with st.spinner("Checking conformance..."):
        results = checker.check_conformance(df, happy_path)
        summary = checker.get_conformance_summary(results)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Conformance Rate", f"{summary['conformance_rate']:.1%}")
    with col2:
        st.metric("Avg Fitness", f"{summary['fitness']['mean']:.2f}")
    with col3:
        st.metric("Cases with Deviations", summary['deviations']['cases_with_deviations'])
    with col4:
        st.metric("Avg Deviations/Case", f"{summary['deviations']['mean_per_case']:.1f}")
    
    # Common deviations
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Most Common Missing Activities**")
        if summary['common_missing_activities']:
            for act, count in list(summary['common_missing_activities'].items())[:5]:
                st.write(f"- {act}: {count} cases")
        else:
            st.write("None")
    
    with col2:
        st.markdown("**Most Common Extra Activities**")
        if summary['common_extra_activities']:
            for act, count in list(summary['common_extra_activities'].items())[:5]:
                st.write(f"- {act}: {count} cases")
        else:
            st.write("None")
    
    # Process type classification (BPI 2019)
    st.subheader("🏷️ Process Type Classification")
    
    classifications = checker.classify_bpi2019_process_type(df)
    type_summary = checker.get_process_type_summary(classifications)
    
    if type_summary.get('type_distribution'):
        type_data = []
        for ptype, info in type_summary['type_distribution'].items():
            type_data.append({
                'Process Type': ptype,
                'Cases': info['count'],
                'Percentage': f"{info['percentage']:.1%}",
                'Confidence': f"{info['avg_confidence']:.2f}"
            })
        st.dataframe(pd.DataFrame(type_data), hide_index=True)


# =============================================================================
# DATA EXPLORER TAB
# =============================================================================

def render_data_explorer_tab(df: pd.DataFrame):
    """Render raw data exploration tab."""
    
    st.header("🔍 Data Explorer")
    
    # Column info
    st.subheader("📋 Columns")
    col_info = []
    for col in df.columns:
        col_info.append({
            'Column': col,
            'Type': str(df[col].dtype),
            'Non-Null': df[col].notna().sum(),
            'Unique': df[col].nunique() if df[col].dtype != 'float64' else 'N/A'
        })
    st.dataframe(pd.DataFrame(col_info), hide_index=True)
    
    # Sample data
    st.subheader("📊 Sample Data")
    n_rows = st.slider("Rows to display", 10, 100, 20)
    st.dataframe(df.head(n_rows))
    
    # Single case explorer
    st.subheader("🔎 Case Explorer")
    
    case_ids = df['case_id'].unique()
    selected_case = st.selectbox(
        "Select Case ID",
        options=case_ids[:100]  # Limit for performance
    )
    
    if selected_case:
        case_df = df[df['case_id'] == selected_case].sort_values('timestamp')
        
        st.write(f"**Case {selected_case}**: {len(case_df)} events")
        
        # Show sequence
        st.markdown("**Activity Sequence:**")
        st.code(' → '.join(case_df['activity'].tolist()))
        
        # Show events table
        display_cols = ['timestamp', 'activity']
        if 'resource' in case_df.columns:
            display_cols.append('resource')
        st.dataframe(case_df[display_cols].reset_index(drop=True))


# =============================================================================
# EXPORT SECTION
# =============================================================================

def render_export_section(df: pd.DataFrame):
    """Render export/download options."""
    
    st.sidebar.header("📥 Export")
    
    # Export event log as CSV
    if st.sidebar.button("Download Event Log (CSV)"):
        csv = df.to_csv(index=False)
        st.sidebar.download_button(
            label="💾 Download",
            data=csv,
            file_name=f"event_log_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )
    
    # Export statistics
    if st.session_state.stats and st.sidebar.button("Download Statistics (JSON)"):
        import json
        # Convert stats to JSON-serializable format
        stats_json = json.dumps(st.session_state.stats, default=str, indent=2)
        st.sidebar.download_button(
            label="💾 Download",
            data=stats_json,
            file_name=f"statistics_{datetime.now().strftime('%Y%m%d')}.json",
            mime="application/json"
        )


# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    """
    Main application entry point.
    """
    # Initialize
    init_session_state()
    
    # Title
    st.title("🔍 Process Mining Toolkit")
    st.markdown("*Educational process mining dashboard built from scratch*")
    
    # File upload
    has_data = file_upload_section()
    
    if not has_data:
        # Landing page
        st.info("""
        👋 **Welcome to the Process Mining Toolkit!**
        
        This dashboard allows you to:
        - 📊 Visualize process flows as interactive maps
        - 🔀 Analyze process variants (different paths cases take)
        - ⏱️ Identify bottlenecks and performance issues
        - ✅ Check conformance against expected behavior
        
        **To get started:**
        1. Upload an XES file using the sidebar
        2. Explore the various analysis tabs
        
        💡 *This toolkit was built for learning process mining concepts.*
        """)
        return
    
    df = st.session_state.df
    
    # Sidebar filters
    filters = sidebar_filters(df)
    
    # Apply filters
    df_filtered = apply_filters(df, filters)
    
    st.caption(f"Showing {len(df_filtered):,} events from {df_filtered['case_id'].nunique():,} cases")
    
    # Compute and cache statistics
    if st.session_state.stats is None:
        parser = XESParser()
        st.session_state.stats = parser.get_statistics(df_filtered).__dict__
    
    # KPI Cards
    render_kpi_cards(df_filtered, st.session_state.stats)
    
    st.divider()
    
    # Main tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🗺️ Process Map",
        "🔀 Variants", 
        "⏱️ Performance",
        "✅ Conformance",
        "🔍 Data Explorer"
    ])
    
    with tab1:
        render_process_map_tab(df_filtered, filters)
    
    with tab2:
        render_variants_tab(df_filtered)
    
    with tab3:
        render_performance_tab(df_filtered)
    
    with tab4:
        render_conformance_tab(df_filtered)
    
    with tab5:
        render_data_explorer_tab(df_filtered)
    
    # Export section
    render_export_section(df_filtered)
    
    # Footer
    st.sidebar.divider()
    st.sidebar.markdown("""
    ---
    **Process Mining Toolkit** v1.0  
    Built for learning 📚
    """)


if __name__ == "__main__":
    main()
