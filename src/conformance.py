"""
Conformance Analysis Module - Process Mining Toolkit
=====================================================

This module provides conformance checking capabilities, comparing actual process
behavior against expected/normative models or rules.

LEARNING NOTE: What is Conformance Checking?
---------------------------------------------
Conformance checking answers: "Does reality match expectation?"

While Process Discovery shows WHAT happens, Conformance Checking shows
whether what happens is CORRECT according to some definition of "correct."

Types of conformance:
1. DESCRIPTIVE: Compare against discovered model (is this case typical?)
2. NORMATIVE: Compare against designed model (does this follow the rules?)
3. RULE-BASED: Check specific business rules (was approval obtained before payment?)

For BPI 2019, we can check conformance against:
- The dominant process variant (happy path)
- Business rules (3-way matching, approval thresholds)
- Expected process types (2-way vs 3-way matching)

Why conformance matters:
- Audit and compliance requirements
- Quality control
- Process standardization
- Exception handling optimization

Author: Process Mining Learner
Version: 1.0.0
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Set
from dataclasses import dataclass, field
from collections import Counter, defaultdict
from datetime import timedelta
import re


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class ConformanceResult:
    """
    Result of conformance checking for a single case.
    
    LEARNING NOTE: Conformance Metrics
    ------------------------------------
    Multiple metrics capture different aspects of conformance:
    
    - FITNESS: Does the case fit the expected model?
      Range: 0.0 (no fit) to 1.0 (perfect fit)
      
    - DEVIATIONS: What specific differences exist?
      Missing activities, extra activities, wrong order
      
    - CONFORMANCE SCORE: Overall "how correct" is this case?
      
    Higher fitness = case follows the expected process
    Lower fitness = case deviates significantly
    
    For practical use, focus on:
    - Cases with low fitness → investigate why
    - Common deviation patterns → systematic issues
    """
    case_id: str
    fitness_score: float  # 0.0 to 1.0
    is_conformant: bool
    missing_activities: List[str]  # Activities in model but not in case
    extra_activities: List[str]    # Activities in case but not in model
    wrong_order: List[Tuple[str, str]]  # Pairs that violate order constraints
    deviation_count: int
    variant_match: bool  # Does it exactly match the reference variant?
    process_type: Optional[str] = None  # For BPI 2019: 2-way, 3-way, consignment


@dataclass
class HappyPath:
    """
    Represents the "happy path" - the most common/expected process flow.
    
    LEARNING NOTE: What is the Happy Path?
    ----------------------------------------
    The "happy path" is the ideal, most common way a process should execute.
    It's the path with:
    - Highest frequency
    - No rework or loops
    - Reasonable cycle time
    - No deviations
    
    In practice, we often derive the happy path from data:
    - Most frequent variant
    - Or: Most frequent variant WITHOUT rework
    - Or: Variant with best outcomes (fastest, cheapest, highest quality)
    
    The happy path serves as:
    - Benchmark for conformance checking
    - Target for process improvement
    - Training example for new employees
    """
    sequence: Tuple[str, ...]
    frequency: int
    percentage: float
    avg_duration: Optional[timedelta] = None
    
    def __str__(self) -> str:
        flow = " → ".join(self.sequence)
        return f"Happy Path ({self.frequency} cases, {self.percentage:.1%}):\n  {flow}"


@dataclass
class ProcessTypeClassification:
    """
    Classification of a case into process types (specific to BPI 2019).
    
    LEARNING NOTE: BPI 2019 Process Types
    ---------------------------------------
    The BPI 2019 dataset contains purchase order processing with 4 types:
    
    1. 3-WAY MATCHING (Invoice after Goods Receipt)
       - "GR-Based Inv. Verif." = True
       - Must have: Create PO → Receive Goods → Receive Invoice → Pay
       - Goods receipt BEFORE invoice
       
    2. 3-WAY MATCHING (Invoice before Goods Receipt)
       - Same as above but invoice arrives first
       - Common in service industries
       
    3. 2-WAY MATCHING
       - "GR-Based Inv. Verif." = False
       - No goods receipt needed
       - Create PO → Receive Invoice → Pay
       - Faster, simpler process
       
    4. CONSIGNMENT
       - "Item Type" = "Consignment"
       - Vendor-managed inventory
       - Different payment logic
       
    Understanding these types is crucial because:
    - Each has different valid sequences
    - Performance benchmarks differ by type
    - Compliance rules vary
    """
    case_id: str
    process_type: str
    confidence: float
    evidence: Dict[str, Any]  # What attributes/patterns led to this classification


# =============================================================================
# CONFORMANCE CHECKING CLASS
# =============================================================================

class ConformanceChecker:
    """
    Conformance checking algorithms for process mining.
    
    LEARNING NOTE: Conformance Checking Approaches
    ------------------------------------------------
    This class implements several conformance checking approaches:
    
    1. VARIANT-BASED: Compare each case to reference variant(s)
       - Simple and intuitive
       - Works well for structured processes
       - May be too strict for flexible processes
    
    2. RULE-BASED: Check specific business rules
       - "A must occur before B"
       - "C must be present"
       - "D should not occur more than once"
       
    3. PROCESS TYPE: Classify and check type-specific rules
       - Different rules for different process types
       - Appropriate for multi-process logs like BPI 2019
    
    Example Usage:
        >>> checker = ConformanceChecker()
        >>> happy_path = checker.identify_happy_path(event_log)
        >>> results = checker.check_conformance(event_log, happy_path)
        >>> summary = checker.get_conformance_summary(results)
    """
    
    def __init__(self):
        """Initialize the ConformanceChecker."""
        pass
    
    def identify_happy_path(
        self,
        df: pd.DataFrame,
        case_id_col: str = 'case_id',
        activity_col: str = 'activity',
        timestamp_col: str = 'timestamp',
        exclude_rework: bool = True,
        min_frequency: int = 1
    ) -> HappyPath:
        """
        Identify the "happy path" from the event log.
        
        LEARNING NOTE: Happy Path Identification Algorithm
        ----------------------------------------------------
        We define the happy path as the most frequent variant that:
        1. Has no repeated activities (if exclude_rework=True)
        2. Appears at least min_frequency times
        
        The rationale: if we exclude rework, we find the "clean" process
        that probably represents the intended design.
        
        If all variants have rework, we fall back to the most frequent
        variant overall.
        
        Args:
            df: Event log DataFrame
            case_id_col, activity_col, timestamp_col: Column names
            exclude_rework: If True, prefer variants without repeated activities
            min_frequency: Minimum frequency to consider
            
        Returns:
            HappyPath object representing the identified happy path
        """
        # Ensure sorted
        df = df.sort_values([case_id_col, timestamp_col]).reset_index(drop=True)
        
        # Extract variants
        variant_counts: Dict[Tuple[str, ...], List[str]] = defaultdict(list)
        variant_durations: Dict[Tuple[str, ...], List[float]] = defaultdict(list)
        
        for case_id, case_events in df.groupby(case_id_col, sort=False):
            activities = tuple(case_events[activity_col].tolist())
            variant_counts[activities].append(case_id)
            
            # Calculate duration
            if timestamp_col in case_events.columns:
                start = case_events[timestamp_col].min()
                end = case_events[timestamp_col].max()
                if pd.notna(start) and pd.notna(end):
                    duration = (end - start).total_seconds()
                    variant_durations[activities].append(duration)
        
        # Find candidates
        total_cases = sum(len(cases) for cases in variant_counts.values())
        candidates = []
        
        for sequence, case_ids in variant_counts.items():
            freq = len(case_ids)
            if freq < min_frequency:
                continue
            
            has_rework = len(sequence) != len(set(sequence))
            
            candidates.append({
                'sequence': sequence,
                'frequency': freq,
                'percentage': freq / total_cases,
                'has_rework': has_rework,
                'avg_duration': np.mean(variant_durations[sequence]) if variant_durations[sequence] else None
            })
        
        # Sort by frequency
        candidates.sort(key=lambda x: x['frequency'], reverse=True)
        
        # If excluding rework, find first without rework
        selected = None
        if exclude_rework:
            for c in candidates:
                if not c['has_rework']:
                    selected = c
                    break
        
        # Fallback to most frequent
        if selected is None and candidates:
            selected = candidates[0]
        
        if selected is None:
            # Empty log case
            return HappyPath(
                sequence=tuple(),
                frequency=0,
                percentage=0.0
            )
        
        return HappyPath(
            sequence=selected['sequence'],
            frequency=selected['frequency'],
            percentage=selected['percentage'],
            avg_duration=timedelta(seconds=selected['avg_duration']) if selected['avg_duration'] else None
        )
    
    def check_conformance(
        self,
        df: pd.DataFrame,
        reference: HappyPath,
        case_id_col: str = 'case_id',
        activity_col: str = 'activity',
        timestamp_col: str = 'timestamp',
        strict_order: bool = True
    ) -> List[ConformanceResult]:
        """
        Check conformance of all cases against a reference variant.
        
        LEARNING NOTE: Conformance Checking Algorithm
        -----------------------------------------------
        For each case, we compare its activity sequence to the reference:
        
        1. EXACT MATCH: Does the sequence match exactly?
           - Yes → fitness = 1.0
           - No → calculate deviation metrics
        
        2. MISSING ACTIVITIES: Activities in reference but not in case
           - Could mean: incomplete case, skipped steps
           
        3. EXTRA ACTIVITIES: Activities in case but not in reference
           - Could mean: rework, additional steps, exceptions
           
        4. ORDER VIOLATIONS: Activities that occur in wrong order
           - A should come before B, but B came first
        
        Fitness Score calculation:
            fitness = 1 - (deviations / max_possible_deviations)
            
        Where max_possible_deviations = len(reference) + len(case)
        
        Args:
            df: Event log DataFrame
            reference: HappyPath or reference variant to compare against
            case_id_col, activity_col, timestamp_col: Column names
            strict_order: If True, check order constraints; else only check presence
            
        Returns:
            List of ConformanceResult for each case
        """
        df = df.sort_values([case_id_col, timestamp_col]).reset_index(drop=True)
        
        reference_set = set(reference.sequence)
        reference_order = {act: i for i, act in enumerate(reference.sequence)}
        
        results = []
        
        for case_id, case_events in df.groupby(case_id_col, sort=False):
            case_sequence = tuple(case_events[activity_col].tolist())
            case_set = set(case_sequence)
            
            # Check exact match
            variant_match = case_sequence == reference.sequence
            
            # Calculate deviations
            missing = list(reference_set - case_set)
            extra = list(case_set - reference_set)
            
            # Check order violations
            wrong_order = []
            if strict_order:
                # For activities present in both, check if order is preserved
                common_activities = sorted(
                    [act for act in case_sequence if act in reference_order],
                    key=lambda x: reference_order[x]
                )
                
                # Build expected order pairs
                for i, act in enumerate(case_sequence):
                    if act in reference_order:
                        # Check activities that should come before this
                        for prev_act in case_sequence[:i]:
                            if prev_act in reference_order:
                                if reference_order[prev_act] > reference_order[act]:
                                    wrong_order.append((prev_act, act))
            
            # Calculate fitness score
            total_deviations = len(missing) + len(extra) + len(wrong_order)
            max_deviations = len(reference.sequence) + len(case_sequence)
            
            if max_deviations > 0:
                fitness = 1 - (total_deviations / max_deviations)
            else:
                fitness = 1.0
            
            fitness = max(0.0, min(1.0, fitness))  # Clamp to [0, 1]
            
            results.append(ConformanceResult(
                case_id=case_id,
                fitness_score=fitness,
                is_conformant=variant_match,
                missing_activities=missing,
                extra_activities=extra,
                wrong_order=wrong_order,
                deviation_count=total_deviations,
                variant_match=variant_match
            ))
        
        return results
    
    def check_business_rules(
        self,
        df: pd.DataFrame,
        rules: List[Dict[str, Any]],
        case_id_col: str = 'case_id',
        activity_col: str = 'activity',
        timestamp_col: str = 'timestamp'
    ) -> Dict[str, Any]:
        """
        Check compliance with specific business rules.
        
        LEARNING NOTE: Business Rule Checking
        ---------------------------------------
        Unlike variant-based conformance, rule checking looks at specific
        constraints that must (or must not) be satisfied.
        
        Rule types:
        1. PRECEDENCE: A must occur before B
        2. RESPONSE: If A occurs, B must also occur (eventually)
        3. EXISTENCE: A must occur at least once
        4. ABSENCE: A must not occur
        5. CARDINALITY: A must occur exactly N times
        
        Example rules for BPI 2019:
        - "Clear Invoice" must follow "Post Invoice"
        - "Create Purchase Order" must be first activity
        - If "GR-Based Inv. Verif." is True, "Record Goods Receipt" must occur
        
        Args:
            df: Event log DataFrame
            rules: List of rule dictionaries with format:
                   {'type': 'precedence|response|existence|absence|cardinality',
                    'activities': [...],
                    'params': {...}}
            case_id_col, activity_col, timestamp_col: Column names
            
        Returns:
            Dictionary with rule compliance statistics
        """
        df = df.sort_values([case_id_col, timestamp_col]).reset_index(drop=True)
        
        rule_results = {}
        
        for rule in rules:
            rule_type = rule.get('type', '')
            rule_name = rule.get('name', f"{rule_type}_{rule.get('activities', [])}")
            activities = rule.get('activities', [])
            params = rule.get('params', {})
            
            violations = []
            compliance_count = 0
            total_applicable = 0
            
            for case_id, case_events in df.groupby(case_id_col, sort=False):
                case_sequence = case_events[activity_col].tolist()
                
                violation = None
                applicable = True
                
                if rule_type == 'precedence':
                    # A must occur before B
                    a, b = activities[0], activities[1]
                    if b in case_sequence:
                        total_applicable += 1
                        if a not in case_sequence:
                            violation = f"'{a}' missing before '{b}'"
                        else:
                            # Check order
                            a_idx = case_sequence.index(a)
                            b_idx = case_sequence.index(b)
                            if a_idx > b_idx:
                                violation = f"'{a}' occurred after '{b}'"
                    else:
                        applicable = False
                
                elif rule_type == 'response':
                    # If A occurs, B must eventually occur
                    a, b = activities[0], activities[1]
                    if a in case_sequence:
                        total_applicable += 1
                        if b not in case_sequence:
                            violation = f"'{a}' occurred but '{b}' never did"
                    else:
                        applicable = False
                
                elif rule_type == 'existence':
                    # A must occur at least min_count times
                    a = activities[0]
                    min_count = params.get('min_count', 1)
                    total_applicable += 1
                    count = case_sequence.count(a)
                    if count < min_count:
                        violation = f"'{a}' occurred {count} times, expected at least {min_count}"
                
                elif rule_type == 'absence':
                    # A must not occur
                    a = activities[0]
                    total_applicable += 1
                    if a in case_sequence:
                        violation = f"'{a}' should not occur but did"
                
                elif rule_type == 'cardinality':
                    # A must occur exactly N times
                    a = activities[0]
                    expected = params.get('count', 1)
                    total_applicable += 1
                    count = case_sequence.count(a)
                    if count != expected:
                        violation = f"'{a}' occurred {count} times, expected exactly {expected}"
                
                if applicable:
                    if violation:
                        violations.append({'case_id': case_id, 'details': violation})
                    else:
                        compliance_count += 1
            
            compliance_rate = compliance_count / total_applicable if total_applicable > 0 else 1.0
            
            rule_results[rule_name] = {
                'rule_type': rule_type,
                'total_applicable': total_applicable,
                'compliant_cases': compliance_count,
                'violations': len(violations),
                'compliance_rate': compliance_rate,
                'violation_examples': violations[:10]  # First 10 examples
            }
        
        return rule_results
    
    def classify_bpi2019_process_type(
        self,
        df: pd.DataFrame,
        case_id_col: str = 'case_id',
        activity_col: str = 'activity'
    ) -> List[ProcessTypeClassification]:
        """
        Classify each case into BPI 2019 process types.
        
        LEARNING NOTE: BPI 2019 Process Type Classification
        -----------------------------------------------------
        The BPI 2019 dataset has 4 process types with different characteristics:
        
        1. 3-WAY MATCHING (Invoice after Goods Receipt)
           - Indicators: Has goods receipt AND invoice events
           - Goods receipt timestamp < Invoice timestamp
           
        2. 3-WAY MATCHING (Invoice before Goods Receipt)
           - Same indicators but invoice comes first
           
        3. 2-WAY MATCHING
           - Has invoice but NO goods receipt
           - Faster, service-oriented purchases
           
        4. CONSIGNMENT
           - Look for consignment-related activities
           - "Consign" in activity names or Item Type attribute
        
        We use activity names and sequence patterns to classify,
        as we may not have the case-level attributes directly.
        
        Args:
            df: Event log DataFrame
            case_id_col, activity_col: Column names
            
        Returns:
            List of ProcessTypeClassification for each case
        """
        classifications = []
        
        # Define activity patterns for classification
        goods_receipt_patterns = ['goods receipt', 'receive goods', 'gr ', 'record goods']
        invoice_patterns = ['invoice', 'create invoice', 'post invoice']
        consignment_patterns = ['consign', 'pipeline']
        
        for case_id, case_events in df.groupby(case_id_col, sort=False):
            # Skip empty cases
            if len(case_events) == 0:
                classifications.append(ProcessTypeClassification(
                    case_id=case_id,
                    process_type='Unknown',
                    confidence=0.0,
                    evidence={'error': 'empty case'}
                ))
                continue
            
            activities = case_events[activity_col].tolist()
            activity_set_lower = set(a.lower() for a in activities)
            
            # Check for goods receipt activities
            has_goods_receipt = any(
                any(pattern in act for pattern in goods_receipt_patterns)
                for act in activity_set_lower
            )
            
            # Check for invoice activities
            has_invoice = any(
                any(pattern in act for pattern in invoice_patterns)
                for act in activity_set_lower
            )
            
            # Check for consignment
            is_consignment = any(
                any(pattern in act for pattern in consignment_patterns)
                for act in activity_set_lower
            )
            
            # Also check case attributes if available
            case_attrs = {col: case_events[col].iloc[0] 
                         for col in case_events.columns 
                         if col.startswith('case:')}
            
            item_type = None
            for key, val in case_attrs.items():
                if 'item' in key.lower() and 'type' in key.lower():
                    item_type = str(val).lower() if pd.notna(val) else None
            
            if item_type and 'consign' in item_type:
                is_consignment = True
            
            gr_based = None
            for key, val in case_attrs.items():
                if 'gr' in key.lower() and 'based' in key.lower():
                    gr_based = val
            
            # Classify
            evidence = {
                'has_goods_receipt': has_goods_receipt,
                'has_invoice': has_invoice,
                'is_consignment': is_consignment,
                'item_type': item_type,
                'gr_based': gr_based
            }
            
            if is_consignment:
                process_type = 'Consignment'
                confidence = 0.9
            elif has_goods_receipt and has_invoice:
                process_type = '3-Way Matching'
                confidence = 0.85
            elif has_invoice and not has_goods_receipt:
                process_type = '2-Way Matching'
                confidence = 0.8
            else:
                process_type = 'Unknown'
                confidence = 0.3
            
            classifications.append(ProcessTypeClassification(
                case_id=case_id,
                process_type=process_type,
                confidence=confidence,
                evidence=evidence
            ))
        
        return classifications
    
    def get_conformance_summary(
        self,
        results: List[ConformanceResult]
    ) -> Dict[str, Any]:
        """
        Summarize conformance results across all cases.
        
        LEARNING NOTE: Conformance Summary Metrics
        --------------------------------------------
        Key metrics for summarizing conformance:
        
        - CONFORMANCE RATE: Percentage of cases that exactly match reference
        - AVERAGE FITNESS: Mean fitness score across all cases
        - COMMON DEVIATIONS: Most frequent missing/extra activities
        - DEVIATION DISTRIBUTION: How many cases have 0, 1, 2, ... deviations
        
        These help answer:
        - "What percentage of our process is 'correct'?"
        - "What are the most common ways cases deviate?"
        - "How severe are the deviations?"
        
        Args:
            results: List of ConformanceResult objects
            
        Returns:
            Dictionary with summary statistics
        """
        if not results:
            return {}
        
        # Basic statistics
        conformant_count = sum(1 for r in results if r.is_conformant)
        total_cases = len(results)
        fitness_scores = [r.fitness_score for r in results]
        deviation_counts = [r.deviation_count for r in results]
        
        # Common deviations
        all_missing = []
        all_extra = []
        for r in results:
            all_missing.extend(r.missing_activities)
            all_extra.extend(r.extra_activities)
        
        missing_counter = Counter(all_missing)
        extra_counter = Counter(all_extra)
        
        # Deviation distribution
        deviation_dist = Counter(deviation_counts)
        
        return {
            'total_cases': total_cases,
            'conformant_cases': conformant_count,
            'conformance_rate': conformant_count / total_cases,
            'fitness': {
                'mean': np.mean(fitness_scores),
                'median': np.median(fitness_scores),
                'std': np.std(fitness_scores),
                'min': np.min(fitness_scores),
                'max': np.max(fitness_scores)
            },
            'deviations': {
                'mean_per_case': np.mean(deviation_counts),
                'max_per_case': np.max(deviation_counts),
                'cases_with_deviations': sum(1 for d in deviation_counts if d > 0)
            },
            'common_missing_activities': dict(missing_counter.most_common(10)),
            'common_extra_activities': dict(extra_counter.most_common(10)),
            'deviation_distribution': dict(sorted(deviation_dist.items())[:10])
        }
    
    def get_process_type_summary(
        self,
        classifications: List[ProcessTypeClassification]
    ) -> Dict[str, Any]:
        """
        Summarize process type classifications.
        
        Args:
            classifications: List of ProcessTypeClassification objects
            
        Returns:
            Dictionary with process type distribution
        """
        if not classifications:
            return {}
        
        type_counts = Counter(c.process_type for c in classifications)
        total = len(classifications)
        
        avg_confidence_by_type = defaultdict(list)
        for c in classifications:
            avg_confidence_by_type[c.process_type].append(c.confidence)
        
        summary = {
            'total_cases': total,
            'type_distribution': {
                ptype: {
                    'count': count,
                    'percentage': count / total,
                    'avg_confidence': np.mean(avg_confidence_by_type[ptype])
                }
                for ptype, count in type_counts.items()
            }
        }
        
        return summary


# =============================================================================
# SPECIFIC BPI 2019 COMPLIANCE RULES
# =============================================================================

def get_bpi2019_compliance_rules() -> List[Dict[str, Any]]:
    """
    Get predefined compliance rules for BPI 2019 dataset.
    
    LEARNING NOTE: BPI 2019 Business Rules
    ----------------------------------------
    These rules are derived from the BPI 2019 dataset description
    and general purchase-to-pay process knowledge:
    
    1. 3-Way Matching Rule:
       - If goods receipt required, invoice can only be paid after goods receipt
       
    2. Approval Rules:
       - Large purchases may require additional approval
       
    3. Sequence Rules:
       - PO must be created before any other activities
       - Invoice must exist before payment
       
    4. Quality Rules:
       - Minimal rework desired
       - No repeated clearings
    
    Returns:
        List of rule dictionaries
    """
    return [
        {
            'name': 'PO_before_invoice',
            'type': 'precedence',
            'activities': ['Create Purchase Order Item', 'Vendor creates invoice'],
            'description': 'Purchase Order must be created before invoice'
        },
        {
            'name': 'Invoice_before_payment',
            'type': 'precedence',
            'activities': ['Vendor creates invoice', 'Clear Invoice'],
            'description': 'Invoice must exist before payment/clearing'
        },
        {
            'name': 'PO_exists',
            'type': 'existence',
            'activities': ['Create Purchase Order Item'],
            'params': {'min_count': 1},
            'description': 'Every case must have a Purchase Order creation'
        },
        {
            'name': 'No_excessive_changes',
            'type': 'cardinality',
            'activities': ['Change Price'],
            'params': {'count': 0},  # Ideally no price changes
            'description': 'Avoid price changes after PO creation'
        }
    ]


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def quick_conformance_check(
    df: pd.DataFrame,
    reference_variant: Optional[Tuple[str, ...]] = None
) -> Dict[str, Any]:
    """
    Quick conformance check with automatic happy path identification.
    
    Args:
        df: Event log DataFrame
        reference_variant: Optional reference to check against; if None, uses happy path
        
    Returns:
        Dictionary with conformance summary
    """
    checker = ConformanceChecker()
    
    if reference_variant is None:
        happy_path = checker.identify_happy_path(df)
    else:
        happy_path = HappyPath(
            sequence=reference_variant,
            frequency=0,
            percentage=0.0
        )
    
    results = checker.check_conformance(df, happy_path)
    summary = checker.get_conformance_summary(results)
    
    summary['happy_path'] = str(happy_path)
    
    return summary


# =============================================================================
# MAIN EXECUTION (for testing)
# =============================================================================

if __name__ == "__main__":
    """
    Test the conformance analysis module.
    """
    print("=" * 70)
    print("Conformance Analysis Module - Process Mining Toolkit")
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
        
        # Create checker
        checker = ConformanceChecker()
        
        # Identify happy path
        print("\n" + "=" * 70)
        print("HAPPY PATH IDENTIFICATION")
        print("=" * 70)
        happy_path = checker.identify_happy_path(df_sample)
        print(f"\n{happy_path}")
        if happy_path.avg_duration:
            print(f"Average duration: {happy_path.avg_duration.total_seconds()/86400:.1f} days")
        
        # Check conformance
        print("\n" + "=" * 70)
        print("CONFORMANCE CHECKING")
        print("=" * 70)
        results = checker.check_conformance(df_sample, happy_path)
        summary = checker.get_conformance_summary(results)
        
        print(f"\nConformance Rate: {summary['conformance_rate']:.1%}")
        print(f"Average Fitness: {summary['fitness']['mean']:.3f}")
        print(f"Cases with deviations: {summary['deviations']['cases_with_deviations']}")
        
        print("\nMost common missing activities:")
        for act, count in list(summary['common_missing_activities'].items())[:5]:
            print(f"  {act}: {count} cases")
        
        print("\nMost common extra activities:")
        for act, count in list(summary['common_extra_activities'].items())[:5]:
            print(f"  {act}: {count} cases")
        
        # Process type classification
        print("\n" + "=" * 70)
        print("PROCESS TYPE CLASSIFICATION")
        print("=" * 70)
        classifications = checker.classify_bpi2019_process_type(df_sample)
        type_summary = checker.get_process_type_summary(classifications)
        
        print("\nProcess Type Distribution:")
        for ptype, info in type_summary['type_distribution'].items():
            print(f"  {ptype}: {info['count']} cases ({info['percentage']:.1%}), "
                  f"confidence: {info['avg_confidence']:.2f}")
        
        # Business rules check
        print("\n" + "=" * 70)
        print("BUSINESS RULE COMPLIANCE")
        print("=" * 70)
        
        rules = get_bpi2019_compliance_rules()
        rule_results = checker.check_business_rules(df_sample, rules)
        
        for rule_name, result in rule_results.items():
            print(f"\n{rule_name}:")
            print(f"  Compliance rate: {result['compliance_rate']:.1%}")
            print(f"  Applicable cases: {result['total_applicable']}")
            print(f"  Violations: {result['violations']}")
        
    except FileNotFoundError:
        print(f"File not found: {filepath}")
        print("\nTo test, provide the path to your XES file:")
        print("  python conformance.py /path/to/your/file.xes")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
