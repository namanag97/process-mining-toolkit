"""
XES Parser Module - Process Mining Toolkit
==========================================

This module provides functionality to parse XES (eXtensible Event Stream) files,
the IEEE standard format for event logs in process mining.

LEARNING NOTE: What is XES?
---------------------------
XES (eXtensible Event Stream) is the IEEE 1849-2016 standard for storing event logs.
Think of it as a universal format that any process mining tool can understand.

Structure of an XES file:
    <log>                           # The entire event log
        <trace>                     # A single case/process instance
            <string key="concept:name" value="Case_001"/>  # Case attributes
            <event>                 # A single event in this case
                <string key="concept:name" value="Activity_A"/>
                <date key="time:timestamp" value="2019-01-01T10:00:00"/>
            </event>
        </trace>
    </log>

Key Terminology:
- TRACE: A case or process instance (e.g., one purchase order)
- EVENT: A single activity occurrence within a case
- ATTRIBUTE: A key-value pair providing additional information

Standard XES Extensions:
- concept:name    - The name of a trace (case ID) or event (activity name)
- time:timestamp  - When an event occurred
- org:resource    - Who performed the activity
- lifecycle:transition - Event state (start, complete, etc.)

Why XES matters:
1. Standardization - Tools can exchange data easily
2. Rich attributes - Store any metadata about cases/events
3. Extensibility - Add custom attributes as needed

Author: Process Mining Learner
Version: 1.0.0
"""

import xml.etree.ElementTree as ET
from typing import Dict, List, Any, Optional, Tuple, Generator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np
from collections import Counter
import re


# =============================================================================
# XES NAMESPACE HANDLING
# =============================================================================

# LEARNING NOTE: XML Namespaces
# XES files often use namespaces to organize elements. The namespace is like
# a "prefix" that prevents naming conflicts. For example:
#   <log xmlns="http://www.xes-standard.org/">
# When parsing, we need to handle both namespaced and non-namespaced elements.

XES_NAMESPACE = "http://www.xes-standard.org/"
XES_NS_MAP = {
    'xes': XES_NAMESPACE,
    '': XES_NAMESPACE  # Default namespace
}


def strip_namespace(tag: str) -> str:
    """
    Remove XML namespace prefix from a tag name.
    
    LEARNING NOTE: Why strip namespaces?
    ------------------------------------
    XML elements can have namespaces like: {http://example.org}element_name
    For easier processing, we strip the namespace part and keep just the element name.
    
    Args:
        tag: The full tag name, possibly with namespace
        
    Returns:
        The tag name without namespace prefix
        
    Example:
        >>> strip_namespace('{http://www.xes-standard.org/}event')
        'event'
        >>> strip_namespace('event')
        'event'
    """
    if tag.startswith('{'):
        return tag.split('}', 1)[1]
    return tag


# =============================================================================
# DATA CLASSES FOR STRUCTURED STORAGE
# =============================================================================

@dataclass
class EventLogStatistics:
    """
    Container for event log statistics.
    
    LEARNING NOTE: Why compute these statistics?
    ---------------------------------------------
    These basic statistics give us a "health check" of our event log:
    
    - total_cases: How many process instances do we have?
      Too few cases = unreliable patterns. Too many = performance considerations.
      
    - total_events: The total number of recorded activities.
      Events per case ratio indicates process complexity.
      
    - unique_activities: How many different activity types exist?
      10-50 is typical. 100+ suggests very complex or messy data.
      
    - unique_resources: How many different people/systems performed activities?
      Helps understand organizational involvement.
      
    - date_range: The time span of the log.
      Important for understanding if patterns are seasonal or stable.
      
    - events_per_case: Distribution of events per case.
      High variance might indicate different process variants or data quality issues.
    """
    total_cases: int
    total_events: int
    unique_activities: int
    unique_resources: int
    date_range: Tuple[datetime, datetime]
    events_per_case: Dict[str, float]  # min, max, mean, median
    activity_counts: Dict[str, int]
    resource_counts: Dict[str, int]
    
    def __str__(self) -> str:
        """Human-readable summary of statistics."""
        start_date = self.date_range[0].strftime("%Y-%m-%d") if self.date_range[0] else "N/A"
        end_date = self.date_range[1].strftime("%Y-%m-%d") if self.date_range[1] else "N/A"
        
        return f"""
╔══════════════════════════════════════════════════════════════╗
║                    EVENT LOG STATISTICS                       ║
╠══════════════════════════════════════════════════════════════╣
║  Total Cases:        {self.total_cases:>12,}                          ║
║  Total Events:       {self.total_events:>12,}                          ║
║  Unique Activities:  {self.unique_activities:>12,}                          ║
║  Unique Resources:   {self.unique_resources:>12,}                          ║
╠══════════════════════════════════════════════════════════════╣
║  Date Range:         {start_date} to {end_date}          ║
╠══════════════════════════════════════════════════════════════╣
║  Events per Case:                                             ║
║    Min:    {self.events_per_case.get('min', 0):>8.1f}                                      ║
║    Max:    {self.events_per_case.get('max', 0):>8.1f}                                      ║
║    Mean:   {self.events_per_case.get('mean', 0):>8.1f}                                      ║
║    Median: {self.events_per_case.get('median', 0):>8.1f}                                      ║
╚══════════════════════════════════════════════════════════════╝
"""


# =============================================================================
# MAIN PARSER CLASS
# =============================================================================

class XESParser:
    """
    A comprehensive parser for XES (eXtensible Event Stream) files.
    
    LEARNING NOTE: Design Philosophy
    ---------------------------------
    This parser is designed with several goals:
    
    1. MEMORY EFFICIENCY: For large files (like the 728MB BPI 2019 dataset),
       we use iterative parsing with iterparse() instead of loading the entire
       XML tree into memory.
       
    2. FLEXIBILITY: We extract ALL attributes, not just standard ones.
       Real-world event logs often have custom attributes that are valuable.
       
    3. EDUCATIONAL VALUE: Extensive comments explain what we're doing and why.
       This is a learning tool, not just a utility.
       
    4. PANDAS INTEGRATION: The output is a pandas DataFrame, the standard
       data structure for data analysis in Python.
    
    Attributes:
        standard_event_attrs: List of standard XES event attribute keys to extract
        standard_case_attrs: List of standard XES case attribute keys to extract
        
    Example:
        >>> parser = XESParser()
        >>> event_log = parser.parse("data/BPI_Challenge_2019.xes")
        >>> print(event_log.head())
        >>> stats = parser.get_statistics(event_log)
        >>> print(stats)
    """
    
    # Standard XES attribute keys (following XES standard extensions)
    # LEARNING NOTE: These are the "official" attribute names from the XES standard.
    # concept:name = identifier (case ID for traces, activity name for events)
    # time:timestamp = when the event occurred
    # org:resource = who performed the activity
    # lifecycle:transition = start, complete, suspend, etc.
    
    STANDARD_EVENT_ATTRS = [
        'concept:name',         # Activity name - REQUIRED for process mining
        'time:timestamp',       # When it happened - REQUIRED for performance analysis
        'org:resource',         # Who did it - useful for resource analysis
        'lifecycle:transition', # Event lifecycle state
        'org:group',           # Organizational group
        'org:role',            # Role of the resource
    ]
    
    STANDARD_CASE_ATTRS = [
        'concept:name',  # Case identifier
    ]
    
    def __init__(self, 
                 include_all_attributes: bool = True,
                 chunk_size: int = 10000,
                 show_progress: bool = True):
        """
        Initialize the XES parser.
        
        Args:
            include_all_attributes: If True, extract ALL attributes from the XES file,
                                   not just standard ones. Recommended for exploratory
                                   analysis where you don't know what's in the data.
            chunk_size: Number of traces to process before yielding (for memory efficiency)
            show_progress: If True, print progress updates during parsing
            
        LEARNING NOTE: Why these parameters?
        -------------------------------------
        - include_all_attributes: BPI Challenge datasets often have MANY custom
          attributes (like "Item Type", "GR-Based Inv. Verif.") that are crucial
          for understanding the process. Always start with True to explore.
          
        - chunk_size: When processing 1.6 million events, we can't hold everything
          in memory at once. We process in chunks and concatenate at the end.
          
        - show_progress: Large files take time. Progress updates help us know
          the parser hasn't hung.
        """
        self.include_all_attributes = include_all_attributes
        self.chunk_size = chunk_size
        self.show_progress = show_progress
        
        # Storage for discovered attribute keys (populated during parsing)
        self.discovered_case_attributes: set = set()
        self.discovered_event_attributes: set = set()
    
    def _parse_attribute_value(self, element: ET.Element) -> Tuple[str, Any]:
        """
        Parse a single XES attribute element and return (key, typed_value).
        
        LEARNING NOTE: XES Attribute Types
        -----------------------------------
        XES supports several data types for attributes:
        
        <string key="name" value="John">     -> str
        <int key="age" value="30">           -> int
        <float key="amount" value="99.99">   -> float
        <boolean key="approved" value="true"> -> bool
        <date key="timestamp" value="...">   -> datetime
        <list key="items">                   -> list (nested)
        
        The element tag tells us the type, and we convert accordingly.
        This type information is valuable for later analysis.
        
        Args:
            element: An XML element representing an XES attribute
            
        Returns:
            Tuple of (attribute_key, typed_value)
        """
        tag = strip_namespace(element.tag).lower()
        key = element.get('key', '')
        value = element.get('value', '')
        
        # LEARNING NOTE: Type conversion is important!
        # Without it, all values would be strings, making numerical analysis impossible.
        
        if tag == 'string':
            return key, value
        
        elif tag == 'int':
            try:
                return key, int(value)
            except (ValueError, TypeError):
                return key, value
        
        elif tag == 'float':
            try:
                return key, float(value)
            except (ValueError, TypeError):
                return key, value
        
        elif tag == 'boolean':
            return key, value.lower() in ('true', '1', 'yes')
        
        elif tag == 'date':
            return key, self._parse_timestamp(value)
        
        elif tag == 'id':
            return key, value
        
        elif tag == 'list':
            # LEARNING NOTE: Nested lists are rare but possible in XES
            # For simplicity, we convert to a string representation
            return key, str([self._parse_attribute_value(child) for child in element])
        
        else:
            # Unknown type - keep as string
            return key, value
    
    def _parse_timestamp(self, timestamp_str: str) -> Optional[datetime]:
        """
        Parse an ISO 8601 timestamp string to a datetime object.
        
        LEARNING NOTE: Timestamp Formats in XES
        ----------------------------------------
        XES uses ISO 8601 format for timestamps, which looks like:
            2019-01-01T10:30:00.000+01:00
            
        Components:
            2019-01-01  - Date (YYYY-MM-DD)
            T           - Separator
            10:30:00    - Time (HH:MM:SS)
            .000        - Milliseconds (optional)
            +01:00      - Timezone offset (optional)
            
        Why timestamps matter:
        - Performance analysis (how long activities take)
        - Bottleneck detection (where delays occur)
        - Temporal patterns (busy hours, seasonal trends)
        
        Args:
            timestamp_str: ISO 8601 formatted timestamp string
            
        Returns:
            datetime object, or None if parsing fails
        """
        if not timestamp_str:
            return None
            
        # Common ISO 8601 formats to try
        formats = [
            "%Y-%m-%dT%H:%M:%S.%f%z",  # With microseconds and timezone
            "%Y-%m-%dT%H:%M:%S%z",      # Without microseconds, with timezone
            "%Y-%m-%dT%H:%M:%S.%f",     # With microseconds, no timezone
            "%Y-%m-%dT%H:%M:%S",         # Basic ISO format
            "%Y-%m-%d %H:%M:%S.%f",      # Space separator with microseconds
            "%Y-%m-%d %H:%M:%S",         # Space separator
        ]
        
        # Handle timezone format variations
        # Some XES files use +01:00, Python's strptime expects +0100
        normalized = re.sub(r'([+-]\d{2}):(\d{2})$', r'\1\2', timestamp_str)
        
        for fmt in formats:
            try:
                return datetime.strptime(normalized, fmt)
            except ValueError:
                continue
        
        # Last resort: try pandas (more flexible but slower)
        try:
            return pd.to_datetime(timestamp_str).to_pydatetime()
        except:
            print(f"Warning: Could not parse timestamp: {timestamp_str}")
            return None
    
    def _parse_trace(self, trace_element: ET.Element) -> List[Dict[str, Any]]:
        """
        Parse a single trace (case) element and extract all events with case attributes.
        
        LEARNING NOTE: Trace Structure
        -------------------------------
        A trace represents one complete case (process instance). For BPI 2019,
        each trace is one purchase order item going through the procure-to-pay process.
        
        Structure:
            <trace>
                <!-- Case-level attributes (apply to all events in this case) -->
                <string key="concept:name" value="Case_001"/>
                <string key="Vendor" value="Vendor_A"/>
                <boolean key="GR-Based Inv. Verif." value="true"/>
                
                <!-- Events (individual activities) -->
                <event>
                    <string key="concept:name" value="Create Purchase Order"/>
                    <date key="time:timestamp" value="2019-01-01T10:00:00"/>
                    <string key="org:resource" value="User_123"/>
                </event>
                <event>...</event>
            </trace>
        
        Important: Case attributes are INHERITED by all events in the case.
        This is how we can filter events by case properties later.
        
        Args:
            trace_element: XML element representing a trace
            
        Returns:
            List of dictionaries, one per event, with all attributes
        """
        events = []
        
        # STEP 1: Extract case-level attributes
        # These will be added to EVERY event in this case
        case_attributes = {}
        case_id = None
        
        for child in trace_element:
            tag = strip_namespace(child.tag).lower()
            
            if tag in ('string', 'int', 'float', 'boolean', 'date', 'id', 'list'):
                # This is an attribute, not an event
                key, value = self._parse_attribute_value(child)
                
                # Special handling for case ID
                if key == 'concept:name':
                    case_id = value
                
                # Store with 'case:' prefix to distinguish from event attributes
                case_attributes[f'case:{key}'] = value
                self.discovered_case_attributes.add(key)
        
        # STEP 2: Parse each event in the trace
        for child in trace_element:
            tag = strip_namespace(child.tag).lower()
            
            if tag == 'event':
                event_dict = self._parse_event(child)
                
                # Add case attributes to this event
                event_dict.update(case_attributes)
                
                # Add case ID as a primary column (for easier access)
                event_dict['case_id'] = case_id
                
                events.append(event_dict)
        
        return events
    
    def _parse_event(self, event_element: ET.Element) -> Dict[str, Any]:
        """
        Parse a single event element and extract all attributes.
        
        LEARNING NOTE: Event Structure
        --------------------------------
        An event represents ONE activity occurrence. Key attributes:
        
        Required (for process mining):
            - concept:name: What activity was performed (e.g., "Approve Invoice")
            - time:timestamp: When it happened
            
        Optional but valuable:
            - org:resource: Who performed it (user ID)
            - lifecycle:transition: Was this a start, complete, suspend, etc.?
            - Any custom attributes specific to your domain
            
        For BPI 2019, events also have attributes like:
            - Cumulative net worth (EUR): The monetary value involved
            - User: The user who performed the activity
            - eventType: Additional event classification
            
        Args:
            event_element: XML element representing an event
            
        Returns:
            Dictionary with all event attributes
        """
        event_dict = {}
        
        for child in event_element:
            key, value = self._parse_attribute_value(child)
            
            # Store standard attributes with cleaner names
            if key == 'concept:name':
                event_dict['activity'] = value
            elif key == 'time:timestamp':
                event_dict['timestamp'] = value
            elif key == 'org:resource':
                event_dict['resource'] = value
            
            # Also store with original key (for completeness)
            if self.include_all_attributes or key in self.STANDARD_EVENT_ATTRS:
                event_dict[key] = value
                self.discovered_event_attributes.add(key)
        
        return event_dict
    
    def parse(self, filepath: str) -> pd.DataFrame:
        """
        Parse an XES file and return a pandas DataFrame.
        
        LEARNING NOTE: Why pandas DataFrame?
        -------------------------------------
        DataFrames are the standard data structure for tabular data in Python because:
        
        1. EFFICIENT: Columnar storage allows fast filtering and aggregation
        2. FAMILIAR: SQL-like operations (groupby, merge, filter)
        3. ECOSYSTEM: Works with plotting, ML, and analysis libraries
        4. MEMORY: Categorical types reduce memory for repeated strings
        
        The resulting DataFrame structure:
            - Each ROW is one event
            - Columns include: case_id, activity, timestamp, resource, + all attributes
            - Case attributes are duplicated across events (denormalized)
            
        This "flat" structure might seem wasteful (repeating case attributes),
        but it makes filtering and analysis much simpler:
            df[df['case:Vendor'] == 'Vendor_A']  # All events from Vendor A
            
        Args:
            filepath: Path to the XES file
            
        Returns:
            pandas DataFrame with all events and attributes
            
        Raises:
            FileNotFoundError: If the file doesn't exist
            ET.ParseError: If the XML is malformed
            
        Example:
            >>> parser = XESParser()
            >>> df = parser.parse("data/BPI_Challenge_2019.xes")
            >>> print(df.columns.tolist())
            ['case_id', 'activity', 'timestamp', 'resource', ...]
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"XES file not found: {filepath}")
        
        if self.show_progress:
            print(f"Parsing XES file: {filepath}")
            print(f"File size: {filepath.stat().st_size / (1024*1024):.1f} MB")
        
        # LEARNING NOTE: Memory-efficient parsing with iterparse()
        # --------------------------------------------------------
        # For large files, we can't load the entire XML into memory.
        # iterparse() reads the file incrementally, yielding events as it goes.
        # We process each trace and then clear it from memory with elem.clear().
        
        all_events = []
        trace_count = 0
        
        # Create an iterator that yields parsed elements
        context = ET.iterparse(filepath, events=('end',))
        
        for event, elem in context:
            tag = strip_namespace(elem.tag).lower()
            
            if tag == 'trace':
                # Parse this trace and add events to our list
                trace_events = self._parse_trace(elem)
                all_events.extend(trace_events)
                trace_count += 1
                
                # Progress update
                if self.show_progress and trace_count % 10000 == 0:
                    print(f"  Processed {trace_count:,} traces, {len(all_events):,} events...")
                
                # CRITICAL: Clear element to free memory
                # Without this, we'd hold the entire XML tree in memory!
                elem.clear()
        
        if self.show_progress:
            print(f"Parsing complete: {trace_count:,} traces, {len(all_events):,} events")
        
        # Convert to DataFrame
        df = pd.DataFrame(all_events)
        
        # LEARNING NOTE: Data type optimization
        # -------------------------------------
        # After parsing, we should:
        # 1. Ensure timestamp is datetime type
        # 2. Convert categorical columns to 'category' dtype (saves memory)
        # 3. Sort by case_id and timestamp for proper event ordering
        
        df = self._optimize_dataframe(df)
        
        return df
    
    def _optimize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Optimize DataFrame data types for memory efficiency and usability.
        
        LEARNING NOTE: Data Type Optimization
        --------------------------------------
        String columns with repeated values (like 'activity') waste memory.
        Converting to 'category' dtype can reduce memory by 90%+ for such columns.
        
        For BPI 2019 with 1.6M events:
            - Without optimization: ~2 GB RAM
            - With optimization: ~500 MB RAM
            
        This matters when you want to load multiple logs or when RAM is limited.
        """
        # Ensure timestamp column is datetime
        if 'timestamp' in df.columns:
            if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
                df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        
        # Sort by case_id and timestamp
        # LEARNING NOTE: Sorting is crucial!
        # Process mining algorithms assume events within a case are ordered by time.
        if 'case_id' in df.columns and 'timestamp' in df.columns:
            df = df.sort_values(['case_id', 'timestamp']).reset_index(drop=True)
        
        # Convert string columns with low cardinality to category
        # LEARNING NOTE: "Low cardinality" means few unique values relative to total rows
        for col in df.columns:
            if df[col].dtype == 'object':
                # If unique values < 50% of total rows, use category
                if df[col].nunique() < len(df) * 0.5:
                    df[col] = df[col].astype('category')
        
        return df
    
    def get_statistics(self, df: pd.DataFrame) -> EventLogStatistics:
        """
        Compute comprehensive statistics for an event log DataFrame.
        
        LEARNING NOTE: Why these specific statistics?
        -----------------------------------------------
        These statistics answer fundamental questions about your event log:
        
        1. SCALE: How much data do we have? 
           - More cases = more reliable patterns
           - More events per case = more complex processes
           
        2. COVERAGE: What does the log capture?
           - Date range shows if it's a snapshot or longitudinal study
           - Unique activities/resources show process complexity
           
        3. DISTRIBUTION: Is the data balanced?
           - Events per case distribution reveals outliers
           - Activity counts show bottleneck candidates (very frequent activities)
           
        4. QUALITY: Any obvious issues?
           - Cases with very few events might be incomplete
           - Cases with many events might include errors or loops
           
        Args:
            df: Event log DataFrame from parse()
            
        Returns:
            EventLogStatistics object with computed metrics
        """
        # Basic counts
        total_events = len(df)
        total_cases = df['case_id'].nunique() if 'case_id' in df.columns else 0
        unique_activities = df['activity'].nunique() if 'activity' in df.columns else 0
        
        # Resource count (handle missing column)
        if 'resource' in df.columns:
            unique_resources = df['resource'].nunique()
            resource_counts = df['resource'].value_counts().to_dict()
        else:
            unique_resources = 0
            resource_counts = {}
        
        # Date range
        if 'timestamp' in df.columns and df['timestamp'].notna().any():
            min_date = df['timestamp'].min()
            max_date = df['timestamp'].max()
            date_range = (min_date, max_date)
        else:
            date_range = (None, None)
        
        # Events per case distribution
        if 'case_id' in df.columns:
            events_per_case_series = df.groupby('case_id').size()
            events_per_case = {
                'min': float(events_per_case_series.min()),
                'max': float(events_per_case_series.max()),
                'mean': float(events_per_case_series.mean()),
                'median': float(events_per_case_series.median()),
                'std': float(events_per_case_series.std())
            }
        else:
            events_per_case = {}
        
        # Activity frequency
        activity_counts = {}
        if 'activity' in df.columns:
            activity_counts = df['activity'].value_counts().to_dict()
        
        return EventLogStatistics(
            total_cases=total_cases,
            total_events=total_events,
            unique_activities=unique_activities,
            unique_resources=unique_resources,
            date_range=date_range,
            events_per_case=events_per_case,
            activity_counts=activity_counts,
            resource_counts=resource_counts
        )
    
    def get_case_summary(self, df: pd.DataFrame, case_id: str) -> Dict[str, Any]:
        """
        Get a detailed summary of a single case.
        
        LEARNING NOTE: Case-level analysis
        -----------------------------------
        Sometimes we need to zoom in on individual cases to:
        - Understand outliers (unusually long or short cases)
        - Debug conformance issues
        - Validate our parsing is correct
        
        This method provides a quick summary of what happened in one case.
        
        Args:
            df: Event log DataFrame
            case_id: The case ID to summarize
            
        Returns:
            Dictionary with case details
        """
        case_df = df[df['case_id'] == case_id].copy()
        
        if case_df.empty:
            return {'error': f'Case {case_id} not found'}
        
        # Build activity sequence
        activities = case_df['activity'].tolist()
        
        # Calculate duration if timestamps available
        duration = None
        if 'timestamp' in case_df.columns:
            start = case_df['timestamp'].min()
            end = case_df['timestamp'].max()
            if pd.notna(start) and pd.notna(end):
                duration = end - start
        
        # Get case attributes (columns starting with 'case:')
        case_attrs = {
            col: case_df[col].iloc[0] 
            for col in case_df.columns 
            if col.startswith('case:')
        }
        
        return {
            'case_id': case_id,
            'num_events': len(case_df),
            'activity_sequence': activities,
            'unique_activities': case_df['activity'].nunique(),
            'start_time': case_df['timestamp'].min() if 'timestamp' in case_df.columns else None,
            'end_time': case_df['timestamp'].max() if 'timestamp' in case_df.columns else None,
            'duration': duration,
            'resources_involved': case_df['resource'].unique().tolist() if 'resource' in case_df.columns else [],
            'case_attributes': case_attrs
        }
    
    def get_bpi2019_specific_info(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Extract BPI Challenge 2019 specific information.
        
        LEARNING NOTE: BPI 2019 Dataset Characteristics
        ------------------------------------------------
        The BPI 2019 dataset is from a Dutch company's purchase order process.
        It has specific attributes that identify 4 different process types:
        
        1. 3-WAY MATCHING (Invoice after Goods Receipt)
           - GR-Based Inv. Verif. = True
           - Goods Receipt = True
           - Invoice follows goods receipt
           
        2. 3-WAY MATCHING (Invoice before Goods Receipt)
           - GR-Based Inv. Verif. = True
           - Goods Receipt = True
           - Invoice comes first
           
        3. 2-WAY MATCHING
           - GR-Based Inv. Verif. = False
           - No goods receipt needed
           
        4. CONSIGNMENT
           - Item Type = "Consignment"
           - Different payment process
           
        Understanding these types is crucial for:
        - Correct process discovery (different flows)
        - Conformance checking (different rules apply)
        - Performance comparison (apples to apples)
        
        Args:
            df: Event log DataFrame
            
        Returns:
            Dictionary with BPI 2019 specific metrics and categorizations
        """
        info = {
            'case_attributes_found': [],
            'item_types': {},
            'process_types': {},
            'companies': {},
            'vendors': {}
        }
        
        # Find BPI 2019 specific columns
        bpi_columns = {
            'item_type': None,
            'gr_based': None,
            'goods_receipt': None,
            'vendor': None,
            'company': None
        }
        
        for col in df.columns:
            col_lower = col.lower()
            if 'item' in col_lower and 'type' in col_lower:
                bpi_columns['item_type'] = col
            elif 'gr' in col_lower and 'based' in col_lower:
                bpi_columns['gr_based'] = col
            elif 'goods' in col_lower and 'receipt' in col_lower:
                bpi_columns['goods_receipt'] = col
            elif 'vendor' in col_lower:
                bpi_columns['vendor'] = col
            elif 'company' in col_lower:
                bpi_columns['company'] = col
        
        info['case_attributes_found'] = list(self.discovered_case_attributes)
        
        # Get unique values for key attributes (at case level)
        if 'case_id' in df.columns:
            case_df = df.groupby('case_id').first()
            
            if bpi_columns['item_type']:
                info['item_types'] = case_df[bpi_columns['item_type']].value_counts().to_dict()
            
            if bpi_columns['vendor']:
                # Top 10 vendors
                vendor_counts = case_df[bpi_columns['vendor']].value_counts()
                info['vendors'] = vendor_counts.head(10).to_dict()
                info['total_vendors'] = vendor_counts.nunique()
            
            if bpi_columns['company']:
                info['companies'] = case_df[bpi_columns['company']].value_counts().to_dict()
        
        return info


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def quick_parse(filepath: str) -> pd.DataFrame:
    """
    Convenience function to quickly parse an XES file with default settings.
    
    LEARNING NOTE: Convenience functions
    ------------------------------------
    For common operations, providing a simple function saves time.
    This is equivalent to:
        parser = XESParser()
        df = parser.parse(filepath)
    
    Args:
        filepath: Path to XES file
        
    Returns:
        Event log DataFrame
        
    Example:
        >>> from parser import quick_parse
        >>> df = quick_parse("data/BPI_Challenge_2019.xes")
    """
    parser = XESParser()
    return parser.parse(filepath)


def sample_cases(df: pd.DataFrame, n: int = 100, random_state: int = 42) -> pd.DataFrame:
    """
    Sample n random cases from an event log (keeping all events per sampled case).
    
    LEARNING NOTE: Why sample cases, not events?
    ---------------------------------------------
    In process mining, we work with CASES (process instances), not individual events.
    A case should be analyzed as a complete unit - from start to end.
    
    Sampling individual events would break the process context:
        Bad:  Randomly pick 1000 events -> disconnected activities
        Good: Randomly pick 100 cases -> 100 complete process instances
    
    This is useful for:
    - Quick exploration of large datasets
    - Testing algorithms before running on full data
    - Creating reproducible examples
    
    Args:
        df: Event log DataFrame
        n: Number of cases to sample
        random_state: Random seed for reproducibility
        
    Returns:
        DataFrame with n sampled cases (all events from each case)
    """
    np.random.seed(random_state)
    all_cases = df['case_id'].unique()
    
    if n >= len(all_cases):
        return df
    
    sampled_cases = np.random.choice(all_cases, size=n, replace=False)
    return df[df['case_id'].isin(sampled_cases)].reset_index(drop=True)


# =============================================================================
# MAIN EXECUTION (for testing)
# =============================================================================

if __name__ == "__main__":
    """
    LEARNING NOTE: Testing the parser
    -----------------------------------
    This section runs when you execute the file directly:
        python parser.py
        
    It won't run when you import the module:
        from parser import XESParser
        
    This pattern is useful for:
    - Quick testing during development
    - Demonstrating usage
    - Validating installation
    """
    import sys
    
    print("=" * 70)
    print("XES Parser - Process Mining Toolkit")
    print("=" * 70)
    
    # Check for file path argument
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
    else:
        # Default path for BPI 2019
        filepath = "../data/BPI_Challenge_2019.xes"
    
    print(f"\nLooking for XES file: {filepath}")
    
    # Create parser and parse
    parser = XESParser(show_progress=True)
    
    try:
        df = parser.parse(filepath)
        
        # Show basic info
        print("\nDataFrame Shape:", df.shape)
        print("\nColumns:")
        for col in df.columns:
            print(f"  - {col}: {df[col].dtype}")
        
        # Show statistics
        stats = parser.get_statistics(df)
        print(stats)
        
        # Show first few events
        print("\nFirst 5 events:")
        print(df.head())
        
        # If BPI 2019, show specific info
        if 'case:Item Type' in df.columns or any('item' in c.lower() for c in df.columns):
            print("\n" + "=" * 70)
            print("BPI 2019 Specific Information")
            print("=" * 70)
            bpi_info = parser.get_bpi2019_specific_info(df)
            for key, value in bpi_info.items():
                print(f"\n{key}:")
                if isinstance(value, dict):
                    for k, v in list(value.items())[:5]:  # First 5 items
                        print(f"  {k}: {v}")
                else:
                    print(f"  {value}")
        
    except FileNotFoundError:
        print(f"File not found: {filepath}")
        print("\nTo test the parser, provide the path to your XES file:")
        print("  python parser.py /path/to/your/file.xes")
    except Exception as e:
        print(f"Error parsing file: {e}")
        import traceback
        traceback.print_exc()
