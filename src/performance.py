"""
Performance Analysis Module - Process Mining Toolkit
=====================================================

This module provides performance analysis capabilities for process mining,
focusing on identifying bottlenecks, measuring cycle times, and analyzing
resource utilization.

LEARNING NOTE: Why Performance Analysis?
-----------------------------------------
While Process Discovery shows WHAT the process looks like, Performance Analysis
shows HOW WELL it's working. Key questions:

1. CYCLE TIME: How long does it take to complete the process?
2. BOTTLENECKS: Where do cases get stuck waiting?
3. THROUGHPUT: How many cases complete per time period?
4. RESOURCES: Are resources overloaded or underutilized?
5. REWORK: How much time is wasted on repeated activities?

Performance analysis connects process mining to business value:
- Identify optimization opportunities
- Measure process improvements
- Set realistic SLAs
- Balance workloads

Author: Process Mining Learner
Version: 1.0.0
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Set
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict
import warnings


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class CycleTimeStats:
    """
    Statistics about case cycle times (total duration from start to end).
    
    LEARNING NOTE: Cycle Time
    --------------------------
    Cycle time (or throughput time) is the total duration from when a case
    starts to when it completes. It includes:
    
    - PROCESSING TIME: Time spent actively working on the case
    - WAITING TIME: Time spent waiting between activities
    
    Cycle Time = Processing Time + Waiting Time
    
    For BPI 2019 (purchase orders):
    - Fast cases: Days (automated, simple purchases)
    - Slow cases: Months (complex approvals, disputes)
    
    The DISTRIBUTION of cycle times reveals:
    - Median: Typical case duration
    - Mean vs Median gap: Indicates outliers/skewness
    - Long tail: Problem cases that need investigation
    """
    mean: timedelta
    median: timedelta
    std: timedelta
    min: timedelta
    max: timedelta
    percentile_25: timedelta
    percentile_75: timedelta
    percentile_90: timedelta
    percentile_95: timedelta
    total_cases: int
    
    def __str__(self) -> str:
        def format_td(td: timedelta) -> str:
            """Format timedelta to readable string."""
            total_seconds = td.total_seconds()
            if total_seconds < 60:
                return f"{total_seconds:.0f} seconds"
            elif total_seconds < 3600:
                return f"{total_seconds/60:.1f} minutes"
            elif total_seconds < 86400:
                return f"{total_seconds/3600:.1f} hours"
            else:
                return f"{total_seconds/86400:.1f} days"
        
        return f"""
╔══════════════════════════════════════════════════════════════╗
║                    CYCLE TIME STATISTICS                      ║
╠══════════════════════════════════════════════════════════════╣
║  Total Cases:     {self.total_cases:>12,}                              ║
╠══════════════════════════════════════════════════════════════╣
║  Mean:            {format_td(self.mean):>20}                    ║
║  Median:          {format_td(self.median):>20}                    ║
║  Std Dev:         {format_td(self.std):>20}                    ║
╠══════════════════════════════════════════════════════════════╣
║  Min:             {format_td(self.min):>20}                    ║
║  25th Percentile: {format_td(self.percentile_25):>20}                    ║
║  75th Percentile: {format_td(self.percentile_75):>20}                    ║
║  90th Percentile: {format_td(self.percentile_90):>20}                    ║
║  95th Percentile: {format_td(self.percentile_95):>20}                    ║
║  Max:             {format_td(self.max):>20}                    ║
╚══════════════════════════════════════════════════════════════╝
"""


@dataclass
class BottleneckInfo:
    """
    Information about a performance bottleneck.
    
    LEARNING NOTE: What is a Bottleneck?
    -------------------------------------
    A bottleneck is a point in the process where flow is constrained,
    causing delays. In process mining, we identify bottlenecks by measuring
    the WAITING TIME before activities.
    
    High waiting time can be caused by:
    1. RESOURCE SCARCITY: Not enough people/systems to handle volume
    2. BATCHING: Work accumulates before being processed together
    3. DEPENDENCIES: Waiting for external inputs/approvals
    4. POOR HANDOFFS: Information not flowing smoothly
    
    Impact of bottlenecks:
    - Increased cycle time
    - Customer/stakeholder frustration
    - Resource stress when finally processing
    
    Identifying bottlenecks is the first step to fixing them.
    """
    activity: str
    avg_waiting_time: timedelta
    median_waiting_time: timedelta
    max_waiting_time: timedelta
    occurrence_count: int
    total_waiting_time: timedelta
    preceding_activities: Dict[str, int]  # Which activities come before
    
    @property
    def impact_score(self) -> float:
        """
        Calculate impact score = frequency × average waiting time.
        
        LEARNING NOTE: Impact Score
        ----------------------------
        Not all bottlenecks are equally important. A bottleneck that:
        - Happens rarely with long wait → Low overall impact
        - Happens frequently with medium wait → HIGH overall impact
        
        The impact score helps prioritize which bottlenecks to address first.
        """
        return self.occurrence_count * self.avg_waiting_time.total_seconds()


@dataclass  
class ReworkInfo:
    """
    Information about rework (repeated activities).
    
    LEARNING NOTE: What is Rework?
    -------------------------------
    Rework occurs when an activity is performed more than once in a case.
    This indicates errors, corrections, or quality issues.
    
    Examples in BPI 2019:
    - "Change Purchase Order" happening multiple times → scope changes
    - "Vendor creates invoice" → "Vendor creates invoice" → resubmission after rejection
    
    Rework is WASTE - it consumes resources without adding value.
    Measuring rework helps identify quality problems at their source.
    
    Rework types:
    1. IMMEDIATE: A→A (same activity repeated immediately)
    2. LOOP: A→B→C→A (returning to earlier stage)
    3. PING-PONG: A→B→A→B (back-and-forth between activities)
    """
    activity: str
    cases_with_rework: int
    total_repetitions: int  # Sum of extra occurrences across all cases
    avg_repetitions_when_rework: float  # Average reps in cases that have rework
    percentage_of_cases_with_rework: float


# =============================================================================
# MAIN PERFORMANCE ANALYSIS CLASS
# =============================================================================

class PerformanceAnalyzer:
    """
    Comprehensive performance analysis for process mining.
    
    LEARNING NOTE: Performance Analysis Approach
    ----------------------------------------------
    We analyze performance at multiple levels:
    
    1. CASE LEVEL: Overall process duration, outliers
    2. ACTIVITY LEVEL: Time spent in each activity
    3. TRANSITION LEVEL: Time between activities (waiting)
    4. RESOURCE LEVEL: Workload distribution
    
    Each level provides different insights:
    - Case level: "Are we meeting SLAs?"
    - Activity level: "Which activities are slow?"
    - Transition level: "Where do cases get stuck?"
    - Resource level: "Who/what is overloaded?"
    
    Example Usage:
        >>> analyzer = PerformanceAnalyzer()
        >>> cycle_stats = analyzer.calculate_cycle_time(event_log)
        >>> bottlenecks = analyzer.detect_bottlenecks(event_log)
        >>> rework = analyzer.analyze_rework(event_log)
    """
    
    def __init__(self):
        """Initialize the PerformanceAnalyzer."""
        pass
    
    def calculate_cycle_time(
        self,
        df: pd.DataFrame,
        case_id_col: str = 'case_id',
        timestamp_col: str = 'timestamp'
    ) -> CycleTimeStats:
        """
        Calculate cycle time statistics for all cases.
        
        LEARNING NOTE: Cycle Time Calculation
        ---------------------------------------
        For each case:
            Cycle Time = Last Event Timestamp - First Event Timestamp
            
        This measures the "wall clock" duration, not just processing time.
        A case that takes 5 days includes nights, weekends, and waiting.
        
        Why different percentiles matter:
        - Median: The "typical" case (50% are faster, 50% slower)
        - 90th percentile: Your worst 10% of cases
        - 95th percentile: Edge cases that might violate SLAs
        
        Args:
            df: Event log DataFrame
            case_id_col: Column name for case identifier
            timestamp_col: Column name for timestamp
            
        Returns:
            CycleTimeStats object with computed metrics
        """
        # Calculate duration for each case
        case_durations = df.groupby(case_id_col)[timestamp_col].agg(['min', 'max'])
        case_durations['duration'] = case_durations['max'] - case_durations['min']
        
        # Filter out invalid durations
        valid_durations = case_durations['duration'].dropna()
        
        if len(valid_durations) == 0:
            return CycleTimeStats(
                mean=timedelta(0), median=timedelta(0), std=timedelta(0),
                min=timedelta(0), max=timedelta(0),
                percentile_25=timedelta(0), percentile_75=timedelta(0),
                percentile_90=timedelta(0), percentile_95=timedelta(0),
                total_cases=0
            )
        
        # Convert to seconds for numpy operations
        durations_seconds = valid_durations.dt.total_seconds()
        
        # Calculate statistics
        return CycleTimeStats(
            mean=timedelta(seconds=float(durations_seconds.mean())),
            median=timedelta(seconds=float(durations_seconds.median())),
            std=timedelta(seconds=float(durations_seconds.std())),
            min=timedelta(seconds=float(durations_seconds.min())),
            max=timedelta(seconds=float(durations_seconds.max())),
            percentile_25=timedelta(seconds=float(np.percentile(durations_seconds, 25))),
            percentile_75=timedelta(seconds=float(np.percentile(durations_seconds, 75))),
            percentile_90=timedelta(seconds=float(np.percentile(durations_seconds, 90))),
            percentile_95=timedelta(seconds=float(np.percentile(durations_seconds, 95))),
            total_cases=len(valid_durations)
        )
    
    def get_case_durations(
        self,
        df: pd.DataFrame,
        case_id_col: str = 'case_id',
        timestamp_col: str = 'timestamp'
    ) -> pd.DataFrame:
        """
        Get the duration of each case for detailed analysis.
        
        LEARNING NOTE: Case-Level Duration Analysis
        ---------------------------------------------
        The distribution of case durations tells a story:
        
        - Uniform distribution: Consistent process
        - Bimodal distribution: Two different processes mixed together
        - Long tail: Some "problem cases" taking much longer
        
        For BPI 2019, we expect different distributions for:
        - 3-way matching (longer, needs goods receipt)
        - 2-way matching (shorter, no goods receipt)
        - Consignment (different pattern altogether)
        
        Returns:
            DataFrame with columns: case_id, start_time, end_time, duration_seconds, duration_days
        """
        case_times = df.groupby(case_id_col)[timestamp_col].agg(['min', 'max'])
        case_times.columns = ['start_time', 'end_time']
        case_times['duration'] = case_times['end_time'] - case_times['start_time']
        case_times['duration_seconds'] = case_times['duration'].dt.total_seconds()
        case_times['duration_days'] = case_times['duration_seconds'] / 86400
        
        return case_times.reset_index()
    
    def detect_bottlenecks(
        self,
        df: pd.DataFrame,
        case_id_col: str = 'case_id',
        activity_col: str = 'activity',
        timestamp_col: str = 'timestamp',
        top_n: int = 10
    ) -> List[BottleneckInfo]:
        """
        Detect bottlenecks based on waiting time before activities.
        
        LEARNING NOTE: Bottleneck Detection Algorithm
        -----------------------------------------------
        For each activity, we measure how long cases WAIT before that activity starts.
        
        Algorithm:
        1. For each case, look at consecutive events (A, B)
        2. Time between A and B is the "waiting time" before B
        3. Aggregate waiting times by target activity
        4. Activities with high average waiting time are bottlenecks
        
        Why waiting time matters:
        - High waiting time = cases piling up before this activity
        - Could mean: not enough capacity, dependency delays, or batch processing
        
        Caveat: In XES, we usually have "complete" timestamps, not "start".
        So our "waiting time" is actually lead time to completion.
        
        Args:
            df: Event log DataFrame
            case_id_col, activity_col, timestamp_col: Column names
            top_n: Number of top bottlenecks to return
            
        Returns:
            List of BottleneckInfo objects, sorted by impact
        """
        # Ensure sorted
        df = df.sort_values([case_id_col, timestamp_col]).reset_index(drop=True)
        
        # Storage for waiting times per activity
        waiting_times: Dict[str, List[float]] = defaultdict(list)
        preceding: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        
        # Calculate waiting times
        for case_id, case_events in df.groupby(case_id_col, sort=False):
            activities = case_events[activity_col].tolist()
            timestamps = case_events[timestamp_col].tolist()
            
            for i in range(1, len(activities)):
                source = activities[i-1]
                target = activities[i]
                t1 = timestamps[i-1]
                t2 = timestamps[i]
                
                if pd.notna(t1) and pd.notna(t2):
                    wait_seconds = (t2 - t1).total_seconds()
                    if wait_seconds >= 0:  # Ignore negative (data errors)
                        waiting_times[target].append(wait_seconds)
                        preceding[target][source] += 1
        
        # Create bottleneck info objects
        bottlenecks = []
        for activity, times in waiting_times.items():
            if times:
                times_arr = np.array(times)
                bottlenecks.append(BottleneckInfo(
                    activity=activity,
                    avg_waiting_time=timedelta(seconds=float(np.mean(times_arr))),
                    median_waiting_time=timedelta(seconds=float(np.median(times_arr))),
                    max_waiting_time=timedelta(seconds=float(np.max(times_arr))),
                    occurrence_count=len(times),
                    total_waiting_time=timedelta(seconds=float(np.sum(times_arr))),
                    preceding_activities=dict(preceding[activity])
                ))
        
        # Sort by impact score (frequency × avg waiting time)
        bottlenecks.sort(key=lambda b: b.impact_score, reverse=True)
        
        return bottlenecks[:top_n]
    
    def analyze_throughput(
        self,
        df: pd.DataFrame,
        case_id_col: str = 'case_id',
        timestamp_col: str = 'timestamp',
        period: str = 'M'  # M=month, W=week, D=day
    ) -> pd.DataFrame:
        """
        Analyze throughput (cases started and completed) over time.
        
        LEARNING NOTE: Throughput Analysis
        ------------------------------------
        Throughput measures process capacity over time:
        - ARRIVALS: How many new cases start each period?
        - COMPLETIONS: How many cases finish each period?
        - IN-PROGRESS: How many cases are open at any time?
        
        If arrivals > completions consistently → backlog is growing!
        If arrivals < completions → catching up or decreasing demand
        
        Seasonal patterns in throughput reveal:
        - End-of-month spikes (financial processes)
        - Holiday slowdowns
        - Batch processing schedules
        
        For BPI 2019 (purchase orders):
        - Expect patterns around fiscal quarters
        - Batch vs human user patterns
        
        Args:
            df: Event log DataFrame
            case_id_col, timestamp_col: Column names
            period: Aggregation period ('D'=day, 'W'=week, 'M'=month)
            
        Returns:
            DataFrame with columns: period, cases_started, cases_completed, net_change
        """
        # Get start and end times for each case
        case_times = df.groupby(case_id_col)[timestamp_col].agg(['min', 'max'])
        case_times.columns = ['start', 'end']
        
        # Count cases starting in each period
        starts = case_times['start'].dt.to_period(period).value_counts().sort_index()
        ends = case_times['end'].dt.to_period(period).value_counts().sort_index()
        
        # Combine into a DataFrame
        throughput = pd.DataFrame({
            'cases_started': starts,
            'cases_completed': ends
        }).fillna(0).astype(int)
        
        throughput['net_change'] = throughput['cases_started'] - throughput['cases_completed']
        throughput['cumulative_open'] = throughput['net_change'].cumsum()
        
        throughput = throughput.reset_index()
        throughput.columns = ['period', 'cases_started', 'cases_completed', 'net_change', 'cumulative_open']
        
        return throughput
    
    def analyze_resource_utilization(
        self,
        df: pd.DataFrame,
        activity_col: str = 'activity',
        resource_col: str = 'resource',
        timestamp_col: str = 'timestamp'
    ) -> Dict[str, Any]:
        """
        Analyze resource (user/system) utilization.
        
        LEARNING NOTE: Resource Analysis
        ----------------------------------
        Understanding who does what helps with:
        - WORKLOAD BALANCING: Are some resources overloaded?
        - SPECIALIZATION: Do certain resources do specific activities?
        - AUTOMATION: Which activities are done by systems vs humans?
        
        For BPI 2019:
        - Resources starting with "BATCH" are automated systems
        - Others are human users
        - Compare batch vs human activity patterns
        
        Key metrics:
        - Events per resource: Who is busiest?
        - Unique activities per resource: Who is a generalist?
        - Active days per resource: Who works consistently?
        
        Args:
            df: Event log DataFrame
            activity_col, resource_col, timestamp_col: Column names
            
        Returns:
            Dictionary with resource utilization metrics
        """
        if resource_col not in df.columns:
            return {'error': 'No resource column found'}
        
        # Basic counts
        events_per_resource = df[resource_col].value_counts()
        
        # Activities per resource
        activities_per_resource = df.groupby(resource_col)[activity_col].nunique()
        
        # Active time span per resource
        resource_time_span = df.groupby(resource_col)[timestamp_col].agg(['min', 'max'])
        resource_time_span['span'] = (resource_time_span['max'] - resource_time_span['min']).dt.days
        
        # Detect batch vs human
        batch_resources = [r for r in df[resource_col].unique() 
                         if pd.notna(r) and str(r).upper().startswith('BATCH')]
        human_resources = [r for r in df[resource_col].unique() 
                          if pd.notna(r) and not str(r).upper().startswith('BATCH')]
        
        batch_events = df[df[resource_col].isin(batch_resources)].shape[0] if batch_resources else 0
        human_events = df[df[resource_col].isin(human_resources)].shape[0] if human_resources else 0
        
        return {
            'total_resources': df[resource_col].nunique(),
            'batch_resources': len(batch_resources),
            'human_resources': len(human_resources),
            'batch_events': batch_events,
            'human_events': human_events,
            'batch_percentage': batch_events / len(df) if len(df) > 0 else 0,
            'top_10_resources': events_per_resource.head(10).to_dict(),
            'resource_activity_diversity': activities_per_resource.describe().to_dict()
        }
    
    def analyze_rework(
        self,
        df: pd.DataFrame,
        case_id_col: str = 'case_id',
        activity_col: str = 'activity'
    ) -> Tuple[List[ReworkInfo], Dict[str, Any]]:
        """
        Analyze rework patterns (repeated activities within cases).
        
        LEARNING NOTE: Rework Analysis
        --------------------------------
        Rework is a key indicator of process quality:
        
        Types of rework:
        1. SELF-LOOPS: Activity repeats immediately (A→A)
        2. CYCLES: Activity appears again later in the case
        
        Causes of rework:
        - Errors requiring correction
        - Incomplete information requiring resubmission
        - Scope changes or amendments
        - Quality rejections
        
        Measuring rework helps:
        - Identify quality problems at source
        - Calculate "hidden factory" costs
        - Prioritize improvement efforts
        
        For BPI 2019:
        - "Change" activities occurring often = scope changes
        - Repeated "Create invoice" = rejections and resubmissions
        
        Args:
            df: Event log DataFrame
            case_id_col, activity_col: Column names
            
        Returns:
            Tuple of (list of ReworkInfo by activity, overall statistics)
        """
        # Count activity occurrences per case
        activity_counts = df.groupby([case_id_col, activity_col]).size().reset_index(name='count')
        
        # Filter to only cases with repetitions (count > 1)
        rework_cases = activity_counts[activity_counts['count'] > 1]
        
        # Aggregate by activity
        rework_by_activity = {}
        total_cases = df[case_id_col].nunique()
        
        for activity in df[activity_col].unique():
            activity_rework = rework_cases[rework_cases[activity_col] == activity]
            if len(activity_rework) > 0:
                rework_by_activity[activity] = ReworkInfo(
                    activity=activity,
                    cases_with_rework=len(activity_rework),
                    total_repetitions=int(activity_rework['count'].sum() - len(activity_rework)),
                    avg_repetitions_when_rework=float(activity_rework['count'].mean()),
                    percentage_of_cases_with_rework=len(activity_rework) / total_cases
                )
        
        # Sort by total repetitions
        rework_list = sorted(
            rework_by_activity.values(),
            key=lambda r: r.total_repetitions,
            reverse=True
        )
        
        # Overall statistics
        cases_with_any_rework = rework_cases[case_id_col].nunique()
        total_extra_events = rework_cases['count'].sum() - len(rework_cases)
        
        overall_stats = {
            'total_cases': total_cases,
            'cases_with_any_rework': cases_with_any_rework,
            'rework_rate': cases_with_any_rework / total_cases if total_cases > 0 else 0,
            'total_extra_events': int(total_extra_events),
            'activities_with_rework': len(rework_by_activity)
        }
        
        return rework_list, overall_stats
    
    def identify_outliers(
        self,
        df: pd.DataFrame,
        case_id_col: str = 'case_id',
        timestamp_col: str = 'timestamp',
        method: str = 'iqr',  # 'iqr' or 'zscore'
        threshold: float = 1.5  # For IQR method
    ) -> Dict[str, Any]:
        """
        Identify outlier cases based on cycle time.
        
        LEARNING NOTE: Outlier Detection
        -----------------------------------
        Outliers are cases with unusually long or short cycle times.
        They're valuable because:
        
        - LONG OUTLIERS: Problem cases worth investigating
        - SHORT OUTLIERS: Might be data quality issues or canceled cases
        
        Detection methods:
        
        1. IQR (Interquartile Range):
           - Q1 = 25th percentile, Q3 = 75th percentile
           - IQR = Q3 - Q1
           - Outlier if: value < Q1 - 1.5*IQR or value > Q3 + 1.5*IQR
           
        2. Z-Score:
           - Calculate how many standard deviations from mean
           - Typically: |z| > 3 is an outlier
           
        IQR is more robust to existing outliers (recommended).
        
        Args:
            df: Event log DataFrame
            case_id_col, timestamp_col: Column names
            method: 'iqr' or 'zscore'
            threshold: Sensitivity threshold
            
        Returns:
            Dictionary with outlier information
        """
        # Get case durations
        case_durations = self.get_case_durations(df, case_id_col, timestamp_col)
        durations = case_durations['duration_seconds'].dropna()
        
        if method == 'iqr':
            q1 = durations.quantile(0.25)
            q3 = durations.quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - threshold * iqr
            upper_bound = q3 + threshold * iqr
            
            short_outliers = case_durations[case_durations['duration_seconds'] < lower_bound]
            long_outliers = case_durations[case_durations['duration_seconds'] > upper_bound]
            
        elif method == 'zscore':
            mean = durations.mean()
            std = durations.std()
            
            case_durations['zscore'] = (case_durations['duration_seconds'] - mean) / std
            short_outliers = case_durations[case_durations['zscore'] < -threshold]
            long_outliers = case_durations[case_durations['zscore'] > threshold]
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return {
            'method': method,
            'threshold': threshold,
            'total_cases': len(case_durations),
            'short_outliers': {
                'count': len(short_outliers),
                'percentage': len(short_outliers) / len(case_durations) * 100,
                'case_ids': short_outliers[case_id_col].tolist()[:20]  # First 20
            },
            'long_outliers': {
                'count': len(long_outliers),
                'percentage': len(long_outliers) / len(case_durations) * 100,
                'case_ids': long_outliers[case_id_col].tolist()[:20],  # First 20
                'max_duration_days': long_outliers['duration_days'].max() if len(long_outliers) > 0 else 0
            }
        }
    
    def compare_segments(
        self,
        df: pd.DataFrame,
        segment_col: str,
        case_id_col: str = 'case_id',
        timestamp_col: str = 'timestamp'
    ) -> pd.DataFrame:
        """
        Compare cycle time statistics across segments (e.g., by vendor, item type).
        
        LEARNING NOTE: Segment Comparison
        -----------------------------------
        Comparing performance across segments reveals variations:
        
        For BPI 2019, useful segmentations:
        - By Item Type: Standard vs Consignment vs Service
        - By Vendor: Which vendors have slow processes?
        - By Company Code: Different departments/entities
        - By process type: 3-way vs 2-way matching
        
        This helps answer:
        - "Why do some segments perform worse?"
        - "Which vendors consistently cause delays?"
        - "Should we treat segments differently?"
        
        Args:
            df: Event log DataFrame
            segment_col: Column to segment by (must be case-level attribute)
            case_id_col, timestamp_col: Column names
            
        Returns:
            DataFrame with statistics per segment
        """
        # Get case-level segment and duration
        case_data = df.groupby(case_id_col).agg({
            timestamp_col: ['min', 'max'],
            segment_col: 'first'  # Assuming case-level attribute
        })
        case_data.columns = ['start', 'end', 'segment']
        case_data['duration_days'] = (case_data['end'] - case_data['start']).dt.total_seconds() / 86400
        
        # Calculate statistics per segment
        segment_stats = case_data.groupby('segment')['duration_days'].agg([
            'count',
            'mean',
            'median',
            'std',
            'min',
            'max'
        ]).round(2)
        
        # Add percentiles
        segment_stats['p75'] = case_data.groupby('segment')['duration_days'].quantile(0.75).round(2)
        segment_stats['p90'] = case_data.groupby('segment')['duration_days'].quantile(0.90).round(2)
        
        segment_stats = segment_stats.sort_values('median', ascending=False)
        
        return segment_stats
    
    def get_activity_processing_time(
        self,
        df: pd.DataFrame,
        case_id_col: str = 'case_id',
        activity_col: str = 'activity',
        timestamp_col: str = 'timestamp'
    ) -> pd.DataFrame:
        """
        Calculate the time spent at each activity (time until next activity).
        
        LEARNING NOTE: Activity Processing Time
        -----------------------------------------
        In most event logs, we only have "complete" timestamps, not "start".
        So we measure the time FROM this activity TO the next one.
        
        This "activity time" includes:
        - Actual processing of the activity
        - Any waiting before the next activity starts
        
        For more accurate analysis, you'd need "lifecycle:transition" 
        attributes with both "start" and "complete" events.
        
        Returns:
            DataFrame with activity time statistics
        """
        df = df.sort_values([case_id_col, timestamp_col]).reset_index(drop=True)
        
        activity_times: Dict[str, List[float]] = defaultdict(list)
        
        for case_id, case_events in df.groupby(case_id_col, sort=False):
            activities = case_events[activity_col].tolist()
            timestamps = case_events[timestamp_col].tolist()
            
            for i in range(len(activities) - 1):
                t1 = timestamps[i]
                t2 = timestamps[i + 1]
                
                if pd.notna(t1) and pd.notna(t2):
                    duration = (t2 - t1).total_seconds()
                    if duration >= 0:
                        activity_times[activities[i]].append(duration)
        
        # Create summary DataFrame
        stats = []
        for activity, times in activity_times.items():
            times_arr = np.array(times)
            stats.append({
                'activity': activity,
                'count': len(times),
                'mean_seconds': np.mean(times_arr),
                'median_seconds': np.median(times_arr),
                'std_seconds': np.std(times_arr),
                'min_seconds': np.min(times_arr),
                'max_seconds': np.max(times_arr),
                'mean_hours': np.mean(times_arr) / 3600,
                'mean_days': np.mean(times_arr) / 86400
            })
        
        return pd.DataFrame(stats).sort_values('mean_seconds', ascending=False)


# =============================================================================
# CONVENIENCE FUNCTIONS  
# =============================================================================

def quick_performance_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Get a quick performance summary of an event log.
    
    Args:
        df: Event log DataFrame
        
    Returns:
        Dictionary with key performance metrics
    """
    analyzer = PerformanceAnalyzer()
    
    cycle_stats = analyzer.calculate_cycle_time(df)
    bottlenecks = analyzer.detect_bottlenecks(df, top_n=5)
    rework_list, rework_stats = analyzer.analyze_rework(df)
    
    return {
        'cycle_time': {
            'median_days': cycle_stats.median.total_seconds() / 86400,
            'mean_days': cycle_stats.mean.total_seconds() / 86400,
            'p90_days': cycle_stats.percentile_90.total_seconds() / 86400
        },
        'top_bottleneck': {
            'activity': bottlenecks[0].activity if bottlenecks else None,
            'avg_wait_days': bottlenecks[0].avg_waiting_time.total_seconds() / 86400 if bottlenecks else 0
        },
        'rework_rate': rework_stats['rework_rate']
    }


# =============================================================================
# MAIN EXECUTION (for testing)
# =============================================================================

if __name__ == "__main__":
    """
    Test the performance analysis module.
    """
    print("=" * 70)
    print("Performance Analysis Module - Process Mining Toolkit")  
    print("=" * 70)
    
    from parser import XESParser, sample_cases
    import sys
    
    # Check for file path argument
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
    else:
        filepath = "../data/BPI_Challenge_2019.xes"
    
    print(f"\nLoading event log: {filepath}")
    
    try:
        # Parse XES file
        parser = XESParser(show_progress=True)
        df = parser.parse(filepath)
        
        # Sample for testing
        print("\nSampling 1000 cases for quick testing...")
        df_sample = sample_cases(df, n=1000)
        print(f"Sample size: {len(df_sample)} events")
        
        # Create analyzer
        analyzer = PerformanceAnalyzer()
        
        # Cycle time analysis
        print("\n" + "=" * 70)
        print("CYCLE TIME ANALYSIS")
        print("=" * 70)
        cycle_stats = analyzer.calculate_cycle_time(df_sample)
        print(cycle_stats)
        
        # Bottleneck detection
        print("\n" + "=" * 70)
        print("BOTTLENECK DETECTION")
        print("=" * 70)
        bottlenecks = analyzer.detect_bottlenecks(df_sample, top_n=5)
        
        for i, bn in enumerate(bottlenecks, 1):
            avg_days = bn.avg_waiting_time.total_seconds() / 86400
            print(f"\n{i}. {bn.activity}")
            print(f"   Occurrences: {bn.occurrence_count}")
            print(f"   Avg waiting time: {avg_days:.1f} days")
            print(f"   Impact score: {bn.impact_score/86400:,.0f} case-days")
        
        # Rework analysis
        print("\n" + "=" * 70)
        print("REWORK ANALYSIS")
        print("=" * 70)
        rework_list, rework_stats = analyzer.analyze_rework(df_sample)
        
        print(f"\nOverall rework rate: {rework_stats['rework_rate']:.1%}")
        print(f"Cases with any rework: {rework_stats['cases_with_any_rework']}")
        print(f"Total extra events from rework: {rework_stats['total_extra_events']}")
        
        print("\nTop 5 activities with rework:")
        for r in rework_list[:5]:
            print(f"  {r.activity}: {r.cases_with_rework} cases, {r.total_repetitions} extra events")
        
        # Throughput analysis  
        print("\n" + "=" * 70)
        print("THROUGHPUT ANALYSIS")
        print("=" * 70)
        throughput = analyzer.analyze_throughput(df_sample, period='M')
        print("\nMonthly throughput (first 5 months):")
        print(throughput.head())
        
        # Resource analysis
        print("\n" + "=" * 70)
        print("RESOURCE ANALYSIS")
        print("=" * 70)
        
        resource_col = 'resource'
        if resource_col not in df_sample.columns:
            # Try to find alternative column names
            for col in df_sample.columns:
                if 'resource' in col.lower() or 'user' in col.lower():
                    resource_col = col
                    break
        
        if resource_col in df_sample.columns:
            resource_stats = analyzer.analyze_resource_utilization(
                df_sample, 
                resource_col=resource_col
            )
            print(f"\nTotal resources: {resource_stats['total_resources']}")
            print(f"Batch resources: {resource_stats['batch_resources']}")
            print(f"Human resources: {resource_stats['human_resources']}")
            print(f"Batch event percentage: {resource_stats['batch_percentage']:.1%}")
        else:
            print("No resource column found in the data.")
        
        # Outlier detection
        print("\n" + "=" * 70)
        print("OUTLIER DETECTION")
        print("=" * 70)
        outliers = analyzer.identify_outliers(df_sample)
        print(f"\nLong outliers: {outliers['long_outliers']['count']} ({outliers['long_outliers']['percentage']:.1f}%)")
        if outliers['long_outliers']['count'] > 0:
            print(f"  Max duration: {outliers['long_outliers']['max_duration_days']:.0f} days")
        
    except FileNotFoundError:
        print(f"File not found: {filepath}")
        print("\nTo test, provide the path to your XES file:")
        print("  python performance.py /path/to/your/file.xes")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
