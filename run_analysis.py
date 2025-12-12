#!/usr/bin/env python3
"""
Run complete process mining analysis on BPI 2019 dataset
"""
import sys
sys.path.insert(0, 'src')

from parser import XESParser, sample_cases
from discovery import ProcessDiscovery
from performance import PerformanceAnalyzer
from conformance import ConformanceChecker, get_bpi2019_compliance_rules
from visualization import ProcessMapVisualizer, ChartVisualizer

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

print("=" * 80)
print("PROCESS MINING ANALYSIS - BPI CHALLENGE 2019")
print("=" * 80)

# Set display options
pd.set_option('display.max_columns', 20)
pd.set_option('display.max_rows', 50)

print("\n✅ Modules loaded successfully!")

# ============================================================================
# 1. LOADING AND PARSING EVENT LOG
# ============================================================================
print("\n" + "=" * 80)
print("STEP 1: LOADING AND PARSING EVENT LOG")
print("=" * 80)

DATA_PATH = 'data/BPI_Challenge_2019.xes'

parser = XESParser(show_progress=True)

print("\nParsing XES file (this may take several minutes for 728MB file)...")
df_full = parser.parse(DATA_PATH)

print(f"\n✅ Parsed {len(df_full):,} events from {df_full['case_id'].nunique():,} cases")

# Sample for faster exploration (use 10000 cases for better coverage)
print("\nSampling 10,000 cases for analysis...")
df = sample_cases(df_full, n=10000, random_state=42)
print(f"✅ Sampled {len(df):,} events from {df['case_id'].nunique():,} cases")

# Get basic statistics
print("\n" + "-" * 80)
stats = parser.get_statistics(df)
print(stats)

# Explore data structure
print("\n" + "-" * 80)
print("Columns in the event log:")
for col in df.columns:
    print(f"  - {col}: {df[col].dtype}")

# View sample case
print("\n" + "-" * 80)
sample_case = df['case_id'].iloc[0]
case_summary = parser.get_case_summary(df, sample_case)

print(f"\nSample Case: {case_summary['case_id']}")
print(f"  Events: {case_summary['num_events']}")
print(f"  Duration: {case_summary['duration']}")
print(f"  Activity Sequence: {' → '.join(case_summary['activity_sequence'][:10])}...")

# ============================================================================
# 2. PROCESS DISCOVERY
# ============================================================================
print("\n" + "=" * 80)
print("STEP 2: PROCESS DISCOVERY")
print("=" * 80)

discovery = ProcessDiscovery()

# Discover DFG (Directly-Follows Graph)
print("\nDiscovering Directly-Follows Graph (DFG)...")
dfg = discovery.dfg_discovery(df, calculate_performance=True)

print("\n" + "-" * 80)
print(dfg.summary())

# View top transitions
print("\n" + "-" * 80)
print("Top 10 Most Frequent Transitions:")
print("-" * 80)

sorted_edges = sorted(dfg.edges.items(), key=lambda x: x[1], reverse=True)

for i, ((source, target), freq) in enumerate(sorted_edges[:10], 1):
    perf = dfg.get_performance(source, target)
    if perf:
        avg_days = perf['mean_seconds'] / 86400
        print(f"{i:2}. {source[:30]:30} → {target[:30]:30}  | {freq:5} times | {avg_days:.1f} days avg")
    else:
        print(f"{i:2}. {source[:30]:30} → {target[:30]:30}  | {freq:5} times")

# Extract process variants
print("\n" + "-" * 80)
print("Extracting Process Variants...")
variants = discovery.extract_variants(df)
variant_stats = discovery.get_variant_statistics(variants)

print(f"\nTotal unique variants: {variant_stats['total_variants']:,}")
print(f"\nCoverage:")
print(f"  Top 1 variant: {variant_stats['coverage']['top_1_variant']}")
print(f"  Top 5 variants: {variant_stats['coverage']['top_5_variants']}")
print(f"  Top 10 variants: {variant_stats['coverage']['top_10_variants']}")
print(f"  Variants needed for 80% coverage: {variant_stats['coverage']['variants_for_80_percent_coverage']}")

# View top variants
print("\n" + "-" * 80)
print("Top 5 Process Variants:")
print("-" * 80)

for i, v in enumerate(variants[:5], 1):
    print(f"\nVariant {i}: {v.frequency} cases ({v.frequency/df['case_id'].nunique():.1%})")
    print(f"  Length: {v.length} activities")
    print(f"  Has rework: {v.has_loops}")
    if len(v.sequence) <= 8:
        print(f"  Sequence: {' → '.join(v.sequence)}")
    else:
        print(f"  Sequence: {' → '.join(v.sequence[:8])}...")

# Start/End analysis
print("\n" + "-" * 80)
start_end = discovery.analyze_start_end_activities(df)

print("Start Activities:")
for item in start_end['start_activities']['top_3']:
    print(f"  {item['activity']}: {item['count']} cases ({item['percentage']})")

print("\nEnd Activities:")
for item in start_end['end_activities']['top_3']:
    print(f"  {item['activity']}: {item['count']} cases ({item['percentage']})")

# ============================================================================
# 3. PERFORMANCE ANALYSIS
# ============================================================================
print("\n" + "=" * 80)
print("STEP 3: PERFORMANCE ANALYSIS")
print("=" * 80)

analyzer = PerformanceAnalyzer()

# Calculate cycle time statistics
print("\nCalculating cycle time statistics...")
cycle_stats = analyzer.calculate_cycle_time(df)
print("\n" + "-" * 80)
print(cycle_stats)

# Detect bottlenecks
print("\n" + "-" * 80)
print("Detecting bottlenecks...")
bottlenecks = analyzer.detect_bottlenecks(df, top_n=10)

print("\nTop 10 Bottlenecks (by impact):")
print("-" * 80)

for i, bn in enumerate(bottlenecks, 1):
    avg_days = bn.avg_waiting_time.total_seconds() / 86400
    print(f"\n{i}. {bn.activity}")
    print(f"   Occurrences: {bn.occurrence_count:,}")
    print(f"   Avg waiting time: {avg_days:.1f} days")
    print(f"   Impact score: {bn.impact_score/86400:,.0f} case-days")

# Rework analysis
print("\n" + "-" * 80)
print("Analyzing rework...")
rework_list, rework_stats = analyzer.analyze_rework(df)

print("\nRework Summary:")
print(f"  Overall rework rate: {rework_stats['rework_rate']:.1%}")
print(f"  Cases with any rework: {rework_stats['cases_with_any_rework']:,}")
print(f"  Total extra events from rework: {rework_stats['total_extra_events']:,}")

print("\nTop 5 Activities with Rework:")
for r in rework_list[:5]:
    print(f"  {r.activity}: {r.cases_with_rework} cases, {r.total_repetitions} extra events")

# Throughput analysis
print("\n" + "-" * 80)
print("Analyzing throughput...")
throughput = analyzer.analyze_throughput(df, period='M')  # Monthly

print("\nMonthly Throughput Summary:")
avg_started = throughput['cases_started'].mean()
std_started = throughput['cases_started'].std()
peak_row = throughput.loc[throughput['cases_started'].idxmax()]
print(f"  Avg cases per month: {avg_started:.1f}")
print(f"  Std deviation: {std_started:.1f}")
print(f"  Peak month: {peak_row['period']}, {peak_row['cases_started']} cases")

# ============================================================================
# 4. CONFORMANCE CHECKING
# ============================================================================
print("\n" + "=" * 80)
print("STEP 4: CONFORMANCE CHECKING")
print("=" * 80)

checker = ConformanceChecker()

# Identify the happy path
print("\nIdentifying happy path...")
happy_path = checker.identify_happy_path(df, exclude_rework=True)

print("\n" + "-" * 80)
print("Happy Path Identified:")
print(f"  Frequency: {happy_path.frequency} cases ({happy_path.percentage:.1%})")
if happy_path.avg_duration:
    print(f"  Avg duration: {happy_path.avg_duration.total_seconds()/86400:.1f} days")

print(f"\nSequence ({len(happy_path.sequence)} activities):")
if len(happy_path.sequence) <= 10:
    print("  " + " → ".join(happy_path.sequence))
else:
    print("  " + " → ".join(happy_path.sequence[:10]) + "...")

# Check conformance against happy path
print("\n" + "-" * 80)
print("Checking conformance against happy path...")
results = checker.check_conformance(df, happy_path)
summary = checker.get_conformance_summary(results)

print("\nConformance Summary:")
print(f"  Conformance rate: {summary['conformance_rate']:.1%}")
print(f"  Average fitness: {summary['fitness']['mean']:.3f}")
print(f"  Cases with deviations: {summary['deviations']['cases_with_deviations']:,}")

if summary['common_missing_activities']:
    print("\nMost Common Missing Activities:")
    for act, count in list(summary['common_missing_activities'].items())[:5]:
        print(f"  {act}: {count} cases")

if summary['common_extra_activities']:
    print("\nMost Common Extra Activities:")
    for act, count in list(summary['common_extra_activities'].items())[:5]:
        print(f"  {act}: {count} cases")

# Classify into BPI 2019 process types
print("\n" + "-" * 80)
print("Classifying BPI 2019 process types...")
classifications = checker.classify_bpi2019_process_type(df)
type_summary = checker.get_process_type_summary(classifications)

print("\nProcess Type Distribution:")
for ptype, info in type_summary['type_distribution'].items():
    print(f"  {ptype}: {info['count']} cases ({info['percentage']:.1%}), confidence: {info['avg_confidence']:.2f}")

# Check business rules
print("\n" + "-" * 80)
print("Checking business rules...")
rules = get_bpi2019_compliance_rules()
rule_results = checker.check_business_rules(df, rules)

print("\nBusiness Rule Compliance:")
print("-" * 80)

for rule_name, result in rule_results.items():
    print(f"\n{rule_name}:")
    print(f"  Compliance rate: {result['compliance_rate']:.1%}")
    print(f"  Applicable cases: {result['total_applicable']}")
    print(f"  Violations: {result['violations']}")

# ============================================================================
# 5. VISUALIZATION
# ============================================================================
print("\n" + "=" * 80)
print("STEP 5: GENERATING VISUALIZATIONS")
print("=" * 80)

print("\nGenerating visualizations and saving to 'output/' directory...")

import os
os.makedirs('output', exist_ok=True)

# Create visualizers
viz = ProcessMapVisualizer()
charts = ChartVisualizer()

# 1. Process map - frequency view
print("\n  1. Process map (frequency view)...")
fig = viz.draw_dfg(
    dfg,
    min_frequency=20,
    color_by='frequency',
    layout='hierarchical',
    figsize=(18, 12),
    title='Process Map - Frequency View'
)
plt.savefig('output/process_map_frequency.png', dpi=150, bbox_inches='tight')
plt.close()

# 2. Process map - performance view
print("  2. Process map (performance view)...")
fig = viz.draw_dfg(
    dfg,
    min_frequency=20,
    color_by='performance',
    layout='hierarchical',
    figsize=(18, 12),
    title='Process Map - Performance View (Red = Slow)'
)
plt.savefig('output/process_map_performance.png', dpi=150, bbox_inches='tight')
plt.close()

# 3. Cycle time distribution
print("  3. Cycle time distribution...")
case_durations = analyzer.get_case_durations(df)
fig = charts.plot_cycle_time_distribution(case_durations, bins=50)
plt.savefig('output/cycle_time_distribution.png', dpi=150, bbox_inches='tight')
plt.close()

# 4. Activity frequency
print("  4. Activity frequency chart...")
fig = charts.plot_activity_frequency(df, top_n=15)
plt.savefig('output/activity_frequency.png', dpi=150, bbox_inches='tight')
plt.close()

# 5. Variant frequency
print("  5. Variant frequency chart...")
fig = charts.plot_variant_frequency(variants, top_n=10)
plt.savefig('output/variant_frequency.png', dpi=150, bbox_inches='tight')
plt.close()

# 6. Throughput timeline
print("  6. Throughput timeline...")
fig = charts.plot_throughput_timeline(throughput)
plt.savefig('output/throughput_timeline.png', dpi=150, bbox_inches='tight')
plt.close()

print("\n✅ All visualizations saved to 'output/' directory!")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("KEY INSIGHTS FROM PROCESS MINING ANALYSIS")
print("=" * 80)

print(f"\n📊 DATA OVERVIEW")
print(f"   Total cases: {df['case_id'].nunique():,}")
print(f"   Total events: {len(df):,}")
print(f"   Unique activities: {df['activity'].nunique()}")
print(f"   Date range: {df['timestamp'].min().date()} to {df['timestamp'].max().date()}")

print(f"\n🔀 PROCESS COMPLEXITY")
print(f"   Unique variants: {len(variants):,}")
print(f"   Top variant coverage: {variants[0].frequency / df['case_id'].nunique():.1%}")
print(f"   Rework rate: {rework_stats['rework_rate']:.1%}")

print(f"\n⏱️ PERFORMANCE")
print(f"   Median cycle time: {cycle_stats.median.total_seconds()/86400:.1f} days")
print(f"   Mean cycle time: {cycle_stats.mean.total_seconds()/86400:.1f} days")
print(f"   90th percentile: {cycle_stats.percentile_90.total_seconds()/86400:.1f} days")
if bottlenecks:
    print(f"   Top bottleneck: {bottlenecks[0].activity}")
    print(f"   Bottleneck avg wait: {bottlenecks[0].avg_waiting_time.total_seconds()/86400:.1f} days")

print(f"\n✅ CONFORMANCE")
print(f"   Happy path conformance: {summary['conformance_rate']:.1%}")
print(f"   Average fitness: {summary['fitness']['mean']:.2f}")
print(f"   Cases with deviations: {summary['deviations']['cases_with_deviations']:,}")

print(f"\n📦 PROCESS TYPES")
for ptype, info in type_summary['type_distribution'].items():
    print(f"   {ptype}: {info['percentage']:.1%}")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE!")
print("=" * 80)
print("\nNext steps:")
print("  - Review visualizations in 'output/' directory")
print("  - Run dashboard: streamlit run src/dashboard.py")
print("  - Explore detailed analysis in notebooks/analysis.ipynb")
print("\n")
