"""
Process Discovery Module - Process Mining Toolkit
=================================================

This module implements process discovery algorithms that extract process models
from event logs. The main output is a Directly-Follows Graph (DFG), which shows
how activities relate to each other in the observed process.

LEARNING NOTE: What is Process Discovery?
------------------------------------------
Process Discovery is the first step in process mining. Given an event log, we want
to automatically discover how the process actually works - not how it's documented,
but how it's REALLY executed based on data.

Think of it like reverse-engineering:
    Event Log (raw data) → Discovery Algorithm → Process Model (understanding)

Key discovery artifacts:
1. DIRECTLY-FOLLOWS GRAPH (DFG): Shows which activities follow which
2. PROCESS VARIANTS: Unique sequences of activities observed
3. START/END ACTIVITIES: Where processes begin and end

Why does this matter?
- See the ACTUAL process, not what's written in manuals
- Identify common paths vs. exceptions
- Foundation for conformance checking and optimization

Author: Process Mining Learner
Version: 1.0.0
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Set, Optional, Any
from dataclasses import dataclass, field
from collections import defaultdict, Counter
from datetime import timedelta


# =============================================================================
# DATA STRUCTURES FOR PROCESS DISCOVERY
# =============================================================================

@dataclass
class DirectlyFollowsGraph:
    """
    Represents a Directly-Follows Graph (DFG).
    
    LEARNING NOTE: What is a DFG?
    ------------------------------
    A DFG is the simplest form of process model. It's a directed graph where:
    - NODES are activities (things that happen)
    - EDGES show which activities can follow which
    - EDGE WEIGHTS indicate frequency (how often) or performance (how long)
    
    Example: If your process is "Order → Pack → Ship → Deliver", the DFG shows:
        Order ---> Pack ---> Ship ---> Deliver
          |___________________|
                (if sometimes we skip Pack)
    
    The DFG captures the BEHAVIOR seen in the data, not theoretical models.
    
    Limitations of DFG:
    - Can't represent parallelism (two activities happening at once)
    - Can't represent choices vs. parallelism (A→B vs A||B)
    - May produce "spaghetti" diagrams for complex processes
    
    Despite limitations, DFG is invaluable for:
    - Initial exploration of unfamiliar processes
    - Identifying bottlenecks (slow edges)
    - Finding process variants (different paths)
    
    Attributes:
        activities: Set of all activities (nodes in the graph)
        edges: Dictionary mapping (source, target) to frequency count
        edge_performance: Dictionary mapping (source, target) to time statistics
        start_activities: Dict of activities that START cases (with frequency)
        end_activities: Dict of activities that END cases (with frequency)
    """
    activities: Set[str] = field(default_factory=set)
    edges: Dict[Tuple[str, str], int] = field(default_factory=dict)
    edge_performance: Dict[Tuple[str, str], Dict[str, float]] = field(default_factory=dict)
    start_activities: Dict[str, int] = field(default_factory=dict)
    end_activities: Dict[str, int] = field(default_factory=dict)
    
    def get_frequency(self, source: str, target: str) -> int:
        """Get the frequency of a specific edge."""
        return self.edges.get((source, target), 0)
    
    def get_performance(self, source: str, target: str) -> Optional[Dict[str, float]]:
        """Get performance statistics for a specific edge."""
        return self.edge_performance.get((source, target))
    
    def get_outgoing_activities(self, activity: str) -> List[Tuple[str, int]]:
        """Get all activities that can follow the given activity."""
        return [
            (target, freq) 
            for (source, target), freq in self.edges.items() 
            if source == activity
        ]
    
    def get_incoming_activities(self, activity: str) -> List[Tuple[str, int]]:
        """Get all activities that can precede the given activity."""
        return [
            (source, freq) 
            for (source, target), freq in self.edges.items() 
            if target == activity
        ]
    
    def filter_by_frequency(self, min_frequency: int) -> 'DirectlyFollowsGraph':
        """
        Create a filtered DFG keeping only edges with frequency >= min_frequency.
        
        LEARNING NOTE: Why filter edges?
        ----------------------------------
        Real event logs often have "noise" - rare paths caused by:
        - Data entry errors
        - Exceptional cases
        - System glitches
        
        Filtering removes low-frequency edges to see the "main" process.
        This is like removing statistical noise from a signal.
        
        Typical thresholds:
        - 1%: Remove very rare paths
        - 5%: Focus on common behavior
        - 10%+: Only show the "happy path"
        """
        filtered = DirectlyFollowsGraph(
            activities=self.activities.copy(),
            start_activities=self.start_activities.copy(),
            end_activities=self.end_activities.copy()
        )
        
        for edge, freq in self.edges.items():
            if freq >= min_frequency:
                filtered.edges[edge] = freq
                if edge in self.edge_performance:
                    filtered.edge_performance[edge] = self.edge_performance[edge]
        
        return filtered
    
    def to_adjacency_matrix(self) -> Tuple[pd.DataFrame, List[str]]:
        """
        Convert the DFG to an adjacency matrix.
        
        LEARNING NOTE: Adjacency Matrix Representation
        -----------------------------------------------
        An adjacency matrix is a 2D grid where:
        - Rows = source activities
        - Columns = target activities  
        - Cell values = edge weights (frequency or time)
        
        This format is useful for:
        - Matrix operations (finding paths, cycles)
        - Heatmap visualization
        - Machine learning algorithms
        
        Returns:
            Tuple of (DataFrame with matrix, list of activity names in order)
        """
        activities_list = sorted(self.activities)
        n = len(activities_list)
        
        # Create zeroed matrix
        matrix = np.zeros((n, n), dtype=int)
        
        # Fill in frequencies
        for (source, target), freq in self.edges.items():
            if source in activities_list and target in activities_list:
                i = activities_list.index(source)
                j = activities_list.index(target)
                matrix[i, j] = freq
        
        df = pd.DataFrame(
            matrix,
            index=activities_list,
            columns=activities_list
        )
        
        return df, activities_list
    
    def summary(self) -> str:
        """Return a human-readable summary of the DFG."""
        total_edge_freq = sum(self.edges.values())
        
        return f"""
╔══════════════════════════════════════════════════════════════╗
║               DIRECTLY-FOLLOWS GRAPH SUMMARY                  ║
╠══════════════════════════════════════════════════════════════╣
║  Activities:        {len(self.activities):>10}                              ║
║  Edges:             {len(self.edges):>10}                              ║
║  Total Transitions: {total_edge_freq:>10,}                              ║
╠══════════════════════════════════════════════════════════════╣
║  Start Activities:  {len(self.start_activities):>10}                              ║
║  End Activities:    {len(self.end_activities):>10}                              ║
╚══════════════════════════════════════════════════════════════╝
"""


@dataclass
class ProcessVariant:
    """
    Represents a process variant (unique activity sequence).
    
    LEARNING NOTE: What are Process Variants?
    ------------------------------------------
    A variant is a unique sequence of activities observed in the event log.
    Think of it as a specific "recipe" for completing the process.
    
    Example: For an order process, you might see variants like:
        Variant 1 (60%): Order → Pack → Ship → Deliver
        Variant 2 (25%): Order → Pack → Hold → Pack → Ship → Deliver  
        Variant 3 (10%): Order → Cancel
        Variant 4 (5%):  Order → Pack → Return → Refund
    
    Why variants matter:
    1. HAPPY PATH: Most common variant shows the "normal" process
    2. REWORK: Variants with repeated activities show rework/corrections
    3. EXCEPTIONS: Rare variants show unusual cases needing attention
    4. CONFORMANCE: Compare variants against expected behavior
    
    The "80/20 rule" often applies: ~20% of variants cover ~80% of cases.
    
    Attributes:
        sequence: Tuple of activity names in order
        frequency: Number of cases following this variant
        case_ids: Optional list of case IDs that follow this variant
    """
    sequence: Tuple[str, ...]
    frequency: int
    case_ids: List[str] = field(default_factory=list)
    
    @property
    def length(self) -> int:
        """Number of activities in this variant."""
        return len(self.sequence)
    
    @property
    def has_loops(self) -> bool:
        """Check if this variant contains repeated activities (loops/rework)."""
        return len(self.sequence) != len(set(self.sequence))
    
    def get_repeated_activities(self) -> List[str]:
        """Get activities that appear more than once (indicate rework)."""
        counter = Counter(self.sequence)
        return [act for act, count in counter.items() if count > 1]
    
    def __str__(self) -> str:
        """String representation showing the activity flow."""
        flow = " → ".join(self.sequence)
        return f"[{self.frequency:,}x] {flow}"


# =============================================================================
# MAIN DISCOVERY CLASS
# =============================================================================

class ProcessDiscovery:
    """
    Process Discovery algorithms for extracting models from event logs.
    
    LEARNING NOTE: Algorithm Overview
    ----------------------------------
    This class implements several discovery algorithms:
    
    1. DIRECTLY-FOLLOWS GRAPH (dfg_discovery)
       - Scan events in order within each case
       - For each pair of consecutive events, record an edge
       - Count frequency of each edge
       - Optionally measure time between events
    
    2. VARIANT EXTRACTION (extract_variants)
       - Group events by case
       - Extract the activity sequence for each case
       - Group cases by their sequence
       - Count frequency of each unique sequence
    
    3. START/END ANALYSIS (analyze_start_end_activities)
       - Find first and last activity of each case
       - Useful for identifying process entry/exit points
    
    Example Usage:
        >>> discovery = ProcessDiscovery()
        >>> dfg = discovery.dfg_discovery(event_log)
        >>> variants = discovery.extract_variants(event_log)
        >>> print(dfg.summary())
        >>> print(variants[:5])  # Top 5 variants
    """
    
    def __init__(self):
        """Initialize the ProcessDiscovery instance."""
        pass
    
    def dfg_discovery(
        self,
        df: pd.DataFrame,
        case_id_col: str = 'case_id',
        activity_col: str = 'activity',
        timestamp_col: str = 'timestamp',
        calculate_performance: bool = True
    ) -> DirectlyFollowsGraph:
        """
        Discover a Directly-Follows Graph from an event log.
        
        LEARNING NOTE: DFG Discovery Algorithm
        ----------------------------------------
        The algorithm is straightforward:
        
        1. Group events by case
        2. Sort events within each case by timestamp
        3. For each consecutive pair (A, B) of events:
           - Add edge A → B
           - Increment edge frequency
           - Optionally calculate time A → B
        
        Time Complexity: O(n) where n = number of events
        Space Complexity: O(e) where e = number of unique edges
        
        This is a "local" discovery - we only look at directly consecutive events.
        We don't see indirect relationships (A causes C, but through B).
        
        Args:
            df: Event log DataFrame
            case_id_col: Column name for case identifier
            activity_col: Column name for activity name
            timestamp_col: Column name for timestamp
            calculate_performance: Whether to calculate time statistics per edge
            
        Returns:
            DirectlyFollowsGraph object
        
        Example:
            >>> dfg = discovery.dfg_discovery(event_log)
            >>> print(dfg.edges)  # {('A', 'B'): 150, ('B', 'C'): 145, ...}
        """
        dfg = DirectlyFollowsGraph()
        
        # Temporary storage for performance calculations
        edge_times: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        
        # LEARNING NOTE: We need to process each case separately
        # because the "directly-follows" relationship is WITHIN a case, not across.
        # Event from Case A doesn't "follow" event from Case B.
        
        # Ensure data is sorted
        df = df.sort_values([case_id_col, timestamp_col]).reset_index(drop=True)
        
        # Process case by case using groupby
        for case_id, case_events in df.groupby(case_id_col, sort=False):
            # Get activities in order
            activities = case_events[activity_col].tolist()
            timestamps = case_events[timestamp_col].tolist() if calculate_performance else []
            
            if not activities:
                continue
            
            # Record start activity
            first_activity = activities[0]
            dfg.activities.add(first_activity)
            dfg.start_activities[first_activity] = dfg.start_activities.get(first_activity, 0) + 1
            
            # Record end activity
            last_activity = activities[-1]
            dfg.activities.add(last_activity)
            dfg.end_activities[last_activity] = dfg.end_activities.get(last_activity, 0) + 1
            
            # Process consecutive pairs
            # LEARNING NOTE: zip(list, list[1:]) pairs each element with its successor
            # [A, B, C, D] → [(A,B), (B,C), (C,D)]
            for i, (source, target) in enumerate(zip(activities[:-1], activities[1:])):
                dfg.activities.add(source)
                dfg.activities.add(target)
                
                edge = (source, target)
                dfg.edges[edge] = dfg.edges.get(edge, 0) + 1
                
                # Calculate time between events if timestamps available
                if calculate_performance and timestamps:
                    t1 = timestamps[i]
                    t2 = timestamps[i + 1]
                    
                    if pd.notna(t1) and pd.notna(t2):
                        # Convert to seconds for consistency
                        if hasattr(t2 - t1, 'total_seconds'):
                            duration = (t2 - t1).total_seconds()
                        else:
                            duration = float(t2 - t1)
                        
                        if duration >= 0:  # Ignore negative durations (data errors)
                            edge_times[edge].append(duration)
        
        # Calculate performance statistics per edge
        if calculate_performance:
            for edge, times in edge_times.items():
                if times:
                    times_arr = np.array(times)
                    dfg.edge_performance[edge] = {
                        'mean_seconds': float(np.mean(times_arr)),
                        'median_seconds': float(np.median(times_arr)),
                        'min_seconds': float(np.min(times_arr)),
                        'max_seconds': float(np.max(times_arr)),
                        'std_seconds': float(np.std(times_arr)),
                        'count': len(times)
                    }
        
        return dfg
    
    def extract_variants(
        self,
        df: pd.DataFrame,
        case_id_col: str = 'case_id',
        activity_col: str = 'activity',
        timestamp_col: str = 'timestamp',
        include_case_ids: bool = False,
        max_variants: Optional[int] = None
    ) -> List[ProcessVariant]:
        """
        Extract process variants (unique activity sequences) from an event log.
        
        LEARNING NOTE: Variant Extraction Algorithm
        ---------------------------------------------
        A variant is the complete sequence of activities in a case.
        
        Algorithm:
        1. For each case, extract its activity sequence
        2. Convert sequence to tuple (hashable)
        3. Group cases by their sequence
        4. Count frequency of each unique sequence
        5. Sort by frequency (most common first)
        
        Why variants matter for BPI 2019:
        - Compare 3-way matching vs 2-way matching variants
        - Identify rework patterns (repeated activities)
        - Find the "happy path" (most common variant)
        - Detect outliers (very rare sequences)
        
        Args:
            df: Event log DataFrame
            case_id_col: Column name for case identifier
            activity_col: Column name for activity name  
            timestamp_col: Column name for timestamp
            include_case_ids: Whether to store case IDs for each variant
            max_variants: Maximum number of variants to return (None = all)
            
        Returns:
            List of ProcessVariant objects, sorted by frequency (descending)
        
        Example:
            >>> variants = discovery.extract_variants(event_log)
            >>> print(f"Total unique variants: {len(variants)}")
            >>> for v in variants[:5]:
            ...     print(v)
        """
        # Ensure data is sorted
        df = df.sort_values([case_id_col, timestamp_col]).reset_index(drop=True)
        
        # LEARNING NOTE: We need a dictionary to map sequences to their occurrences
        variant_to_cases: Dict[Tuple[str, ...], List[str]] = defaultdict(list)
        
        # Extract sequence for each case
        for case_id, case_events in df.groupby(case_id_col, sort=False):
            activities = tuple(case_events[activity_col].tolist())
            variant_to_cases[activities].append(case_id)
        
        # Create ProcessVariant objects
        variants = []
        for sequence, case_ids in variant_to_cases.items():
            variant = ProcessVariant(
                sequence=sequence,
                frequency=len(case_ids),
                case_ids=case_ids if include_case_ids else []
            )
            variants.append(variant)
        
        # Sort by frequency (descending)
        variants.sort(key=lambda v: v.frequency, reverse=True)
        
        # Limit if requested
        if max_variants:
            variants = variants[:max_variants]
        
        return variants
    
    def get_variant_statistics(
        self,
        variants: List[ProcessVariant],
        df: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """
        Calculate statistics about process variants.
        
        LEARNING NOTE: Variant Statistics
        -----------------------------------
        These statistics reveal process complexity and conformance:
        
        - Total variants: High count = complex/chaotic process
        - Coverage by top variants: 80/20 rule - do 20% variants cover 80% cases?
        - Rework rate: Variants with repeated activities indicate inefficiency
        - Length distribution: Very long variants might be problematic
        
        Args:
            variants: List of ProcessVariant objects
            df: Optional event log for additional calculations
            
        Returns:
            Dictionary of statistics
        """
        if not variants:
            return {}
        
        total_cases = sum(v.frequency for v in variants)
        total_variants = len(variants)
        
        # Calculate coverage by top N variants
        cumulative = 0
        coverage_80_percent_variants = 0
        for i, v in enumerate(variants):
            cumulative += v.frequency
            if cumulative >= total_cases * 0.8 and coverage_80_percent_variants == 0:
                coverage_80_percent_variants = i + 1
        
        # Variants with rework (repeated activities)
        rework_variants = [v for v in variants if v.has_loops]
        rework_cases = sum(v.frequency for v in rework_variants)
        
        # Length statistics
        lengths = [v.length for v in variants]
        
        # Most common variant coverage
        top_1_coverage = variants[0].frequency / total_cases if total_cases > 0 else 0
        top_5_coverage = sum(v.frequency for v in variants[:5]) / total_cases if total_cases > 0 else 0
        top_10_coverage = sum(v.frequency for v in variants[:10]) / total_cases if total_cases > 0 else 0
        
        return {
            'total_variants': total_variants,
            'total_cases': total_cases,
            'coverage': {
                'top_1_variant': f"{top_1_coverage:.1%}",
                'top_5_variants': f"{top_5_coverage:.1%}",
                'top_10_variants': f"{top_10_coverage:.1%}",
                'variants_for_80_percent_coverage': coverage_80_percent_variants
            },
            'rework': {
                'variants_with_rework': len(rework_variants),
                'cases_with_rework': rework_cases,
                'rework_rate': f"{rework_cases/total_cases:.1%}" if total_cases > 0 else "0%"
            },
            'length': {
                'min_length': min(lengths),
                'max_length': max(lengths),
                'mean_length': np.mean(lengths),
                'median_length': np.median(lengths)
            }
        }
    
    def analyze_start_end_activities(
        self,
        df: pd.DataFrame,
        case_id_col: str = 'case_id',
        activity_col: str = 'activity',
        timestamp_col: str = 'timestamp'
    ) -> Dict[str, Any]:
        """
        Analyze start and end activities of the process.
        
        LEARNING NOTE: Why Start/End Analysis Matters
        -----------------------------------------------
        Start activities = process entry points (how cases begin)
        End activities = process exit points (how cases complete)
        
        In a well-designed process:
        - Few start activities (controlled entry points)
        - Clear end activities (defined completion states)
        
        Warning signs:
        - Many different start activities → multiple process variants or chaos
        - Unexpected end activities → cases not completing properly
        
        For BPI 2019:
        - Start should typically be "Create Purchase Order" or similar
        - End varies based on process type (payment, rejection, etc.)
        
        Args:
            df: Event log DataFrame
            case_id_col, activity_col, timestamp_col: Column names
            
        Returns:
            Dictionary with start/end activity analysis
        """
        # Ensure sorted
        df = df.sort_values([case_id_col, timestamp_col]).reset_index(drop=True)
        
        start_counts: Counter = Counter()
        end_counts: Counter = Counter()
        
        for case_id, case_events in df.groupby(case_id_col, sort=False):
            activities = case_events[activity_col].tolist()
            if activities:
                start_counts[activities[0]] += 1
                end_counts[activities[-1]] += 1
        
        total_cases = sum(start_counts.values())
        
        return {
            'start_activities': {
                'unique_count': len(start_counts),
                'distribution': dict(start_counts.most_common()),
                'top_3': [
                    {
                        'activity': act, 
                        'count': cnt, 
                        'percentage': f"{cnt/total_cases:.1%}"
                    }
                    for act, cnt in start_counts.most_common(3)
                ]
            },
            'end_activities': {
                'unique_count': len(end_counts),
                'distribution': dict(end_counts.most_common()),
                'top_3': [
                    {
                        'activity': act, 
                        'count': cnt, 
                        'percentage': f"{cnt/total_cases:.1%}"
                    }
                    for act, cnt in end_counts.most_common(3)
                ]
            }
        }
    
    def get_activity_statistics(
        self,
        df: pd.DataFrame,
        activity_col: str = 'activity'
    ) -> pd.DataFrame:
        """
        Calculate statistics for each activity.
        
        LEARNING NOTE: Activity-Level Analysis
        ----------------------------------------
        Understanding each activity helps identify:
        
        - Frequency: Common vs rare activities
        - Position: Where in the process does this happen?
        - Fanout: Average number of activities following this one
        
        High-frequency activities are candidates for automation.
        High-variability activities might need standardization.
        
        Args:
            df: Event log DataFrame
            activity_col: Column name for activity
            
        Returns:
            DataFrame with activity statistics
        """
        activity_counts = df[activity_col].value_counts()
        total_events = len(df)
        
        stats_list = []
        for activity, count in activity_counts.items():
            stats_list.append({
                'activity': activity,
                'frequency': count,
                'percentage': count / total_events,
            })
        
        return pd.DataFrame(stats_list)
    
    def get_resource_activity_matrix(
        self,
        df: pd.DataFrame,
        activity_col: str = 'activity',
        resource_col: str = 'resource'
    ) -> pd.DataFrame:
        """
        Create a matrix showing which resources perform which activities.
        
        LEARNING NOTE: Resource-Activity Analysis
        ------------------------------------------
        This matrix reveals organizational patterns:
        
        - Specialization: Are certain activities done by specific people?
        - Flexibility: Can multiple people do an activity?
        - Bottlenecks: Is one person doing too many critical activities?
        
        For BPI 2019:
        - Batch users (starting with "BATCH") are automated systems
        - Other users are humans
        - Some activities may be exclusive to batch users
        
        Args:
            df: Event log DataFrame
            activity_col: Column name for activity
            resource_col: Column name for resource
            
        Returns:
            Matrix DataFrame with resources as rows, activities as columns
        """
        if resource_col not in df.columns:
            return pd.DataFrame()
        
        # Create cross-tabulation
        matrix = pd.crosstab(df[resource_col], df[activity_col])
        
        return matrix


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def discover_dfg(df: pd.DataFrame) -> DirectlyFollowsGraph:
    """
    Convenience function to quickly discover a DFG.
    
    Args:
        df: Event log DataFrame with case_id, activity, timestamp columns
        
    Returns:
        DirectlyFollowsGraph object
    
    Example:
        >>> from discovery import discover_dfg
        >>> dfg = discover_dfg(event_log)
    """
    discovery = ProcessDiscovery()
    return discovery.dfg_discovery(df)


def get_variants(df: pd.DataFrame, top_n: int = 10) -> List[ProcessVariant]:
    """
    Convenience function to get top N variants.
    
    Args:
        df: Event log DataFrame
        top_n: Number of variants to return
        
    Returns:
        List of ProcessVariant objects
    """
    discovery = ProcessDiscovery()
    return discovery.extract_variants(df, max_variants=top_n)


# =============================================================================
# MAIN EXECUTION (for testing)
# =============================================================================

if __name__ == "__main__":
    """
    Test the process discovery module.
    """
    print("=" * 70)
    print("Process Discovery Module - Process Mining Toolkit")
    print("=" * 70)
    
    # Import parser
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
        
        # For testing, sample a subset
        print("\nSampling 1000 cases for quick testing...")
        df_sample = sample_cases(df, n=1000)
        print(f"Sample size: {len(df_sample)} events")
        
        # Create discovery instance
        discovery = ProcessDiscovery()
        
        # Discover DFG
        print("\n" + "=" * 70)
        print("DFG DISCOVERY")
        print("=" * 70)
        dfg = discovery.dfg_discovery(df_sample)
        print(dfg.summary())
        
        # Show top edges
        print("\nTop 10 edges by frequency:")
        sorted_edges = sorted(dfg.edges.items(), key=lambda x: x[1], reverse=True)
        for (source, target), freq in sorted_edges[:10]:
            perf = dfg.get_performance(source, target)
            if perf:
                avg_time = perf['mean_seconds']
                if avg_time > 86400:  # More than a day
                    time_str = f"avg: {avg_time/86400:.1f} days"
                elif avg_time > 3600:  # More than an hour
                    time_str = f"avg: {avg_time/3600:.1f} hours"
                else:
                    time_str = f"avg: {avg_time:.0f} seconds"
            else:
                time_str = ""
            print(f"  {source} → {target}: {freq} times {time_str}")
        
        # Extract variants
        print("\n" + "=" * 70)
        print("PROCESS VARIANTS")
        print("=" * 70)
        variants = discovery.extract_variants(df_sample)
        stats = discovery.get_variant_statistics(variants)
        
        print(f"\nTotal unique variants: {stats['total_variants']}")
        print(f"Coverage: Top 1 variant = {stats['coverage']['top_1_variant']}")
        print(f"          Top 5 variants = {stats['coverage']['top_5_variants']}")
        print(f"          Top 10 variants = {stats['coverage']['top_10_variants']}")
        print(f"\nVariants needed for 80% coverage: {stats['coverage']['variants_for_80_percent_coverage']}")
        print(f"\nRework rate: {stats['rework']['rework_rate']}")
        
        print("\nTop 5 variants:")
        for i, v in enumerate(variants[:5], 1):
            print(f"\n  Variant {i} ({v.frequency} cases, {v.length} activities):")
            print(f"    {' → '.join(v.sequence[:8])}")
            if len(v.sequence) > 8:
                print(f"    ... and {len(v.sequence) - 8} more activities")
        
        # Start/End analysis
        print("\n" + "=" * 70)
        print("START/END ACTIVITY ANALYSIS")
        print("=" * 70)
        start_end = discovery.analyze_start_end_activities(df_sample)
        
        print("\nStart activities (top 3):")
        for item in start_end['start_activities']['top_3']:
            print(f"  {item['activity']}: {item['count']} ({item['percentage']})")
        
        print("\nEnd activities (top 3):")
        for item in start_end['end_activities']['top_3']:
            print(f"  {item['activity']}: {item['count']} ({item['percentage']})")
        
    except FileNotFoundError:
        print(f"File not found: {filepath}")
        print("\nTo test, provide the path to your XES file:")
        print("  python discovery.py /path/to/your/file.xes")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
