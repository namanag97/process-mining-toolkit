# 🔍 Process Mining Toolkit

A comprehensive, educational process mining toolkit built from scratch in Python to deeply understand process mining concepts and algorithms.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🎯 Project Overview

This toolkit implements core process mining algorithms from scratch, providing a hands-on learning experience for understanding how process mining works under the hood. Built as an educational project to analyze the **BPI Challenge 2019 dataset** (728MB, 1.6M events).

### What is Process Mining?

Process mining is a data science technique that analyzes event logs to:
- **Discover** actual business processes from data
- **Analyze** performance bottlenecks and inefficiencies  
- **Check conformance** between actual and expected behavior
- **Predict** process outcomes and optimize workflows

## ✨ Features

- ✅ **XES Parser** - Parse industry-standard XES event log files
- ✅ **Process Discovery** - Extract Directly-Follows Graphs (DFG) and process variants
- ✅ **Performance Analysis** - Identify bottlenecks, calculate cycle times, detect rework
- ✅ **Conformance Checking** - Compare cases against happy path and business rules
- ✅ **Visualization** - Generate process maps with frequency and performance overlays
- ✅ **BPI 2019 Specific** - Classify 3-way/2-way matching and consignment processes

## 📁 Project Structure

```
process-mining-toolkit/
├── src/
│   ├── parser.py          # XES file parser with detailed comments
│   ├── discovery.py       # DFG generation & variant extraction
│   ├── performance.py     # Bottleneck detection & cycle time analysis
│   ├── conformance.py     # Happy path identification & rule checking
│   ├── visualization.py   # Process map & chart generation
│   └── dashboard.py       # Streamlit interactive dashboard
├── notebooks/
│   └── analysis.ipynb     # Jupyter notebook for exploration
├── data/
│   └── BPI_Challenge_2019.xes  # Event log (download separately)
├── output/                # Generated visualizations
├── tests/
├── run_analysis.py        # Complete analysis script
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- pip package manager
- Git

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/process-mining-toolkit.git
cd process-mining-toolkit

# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Download Dataset

Download the BPI Challenge 2019 dataset from [4TU.ResearchData](https://data.4tu.nl/articles/dataset/BPI_Challenge_2019/12715853) and place it in the `data/` directory as `BPI_Challenge_2019.xes`.

### Run Complete Analysis

```bash
# Run the full analysis pipeline
python run_analysis.py
```

This will:
1. Parse the XES file (~2-3 minutes for 728MB)
2. Sample 10,000 cases for analysis
3. Discover process model (DFG + variants)
4. Analyze performance (bottlenecks, cycle time, rework)
5. Check conformance (happy path, business rules)
6. Generate 6 visualizations in `output/` directory

## 📊 Sample Results (BPI 2019 Dataset)

### Dataset Statistics
- **Total Cases**: 251,734
- **Total Events**: 1,595,923
- **Unique Activities**: 36
- **Date Range**: 1993-05-18 to 2019-01-18

### Performance Metrics
- **Median Cycle Time**: 63.9 days
- **Mean Cycle Time**: 71.6 days
- **90th Percentile**: 126.9 days
- **Rework Rate**: 8.7%

### Top Bottleneck
**Clear Invoice** - 40.8 days average waiting time (314,078 case-days impact)

### Process Variants
- **1,092 unique variants** discovered
- Top variant covers **96%** of cases
- Top 5 variants cover **97.7%** of cases

### Business Rule Compliance
- ✅ **PO before Invoice**: 98.3% compliant
- ✅ **Invoice before Payment**: 99.8% compliant

## 💻 Usage Examples

### 1. Parse XES File

```python
from src.parser import XESParser, sample_cases

# Parse XES file
parser = XESParser(show_progress=True)
df = parser.parse("data/BPI_Challenge_2019.xes")

# Get statistics
stats = parser.get_statistics(df)
print(stats)

# Sample cases for faster analysis
df_sample = sample_cases(df, n=1000, random_state=42)
```

### 2. Discover Process Model

```python
from src.discovery import ProcessDiscovery

discovery = ProcessDiscovery()

# Generate Directly-Follows Graph
dfg = discovery.dfg_discovery(df, calculate_performance=True)
print(dfg.summary())

# Extract process variants
variants = discovery.extract_variants(df)
print(f"Found {len(variants)} unique variants")

# Analyze start/end activities
start_end = discovery.analyze_start_end_activities(df)
```

### 3. Analyze Performance

```python
from src.performance import PerformanceAnalyzer

analyzer = PerformanceAnalyzer()

# Calculate cycle time
cycle_stats = analyzer.calculate_cycle_time(df)
print(cycle_stats)

# Detect bottlenecks
bottlenecks = analyzer.detect_bottlenecks(df, top_n=10)
for bn in bottlenecks[:5]:
    print(f"{bn.activity}: {bn.avg_waiting_time.total_seconds()/86400:.1f} days")

# Analyze rework
rework_list, rework_stats = analyzer.analyze_rework(df)
print(f"Rework rate: {rework_stats['rework_rate']:.1%}")
```

### 4. Check Conformance

```python
from src.conformance import ConformanceChecker, get_bpi2019_compliance_rules

checker = ConformanceChecker()

# Identify happy path
happy_path = checker.identify_happy_path(df, exclude_rework=True)
print(f"Happy path: {happy_path.sequence}")

# Check conformance
results = checker.check_conformance(df, happy_path)
summary = checker.get_conformance_summary(results)
print(f"Conformance rate: {summary['conformance_rate']:.1%}")

# Check business rules
rules = get_bpi2019_compliance_rules()
rule_results = checker.check_business_rules(df, rules)
```

### 5. Generate Visualizations

```python
from src.visualization import ProcessMapVisualizer, ChartVisualizer
import matplotlib.pyplot as plt

viz = ProcessMapVisualizer()
charts = ChartVisualizer()

# Process map with frequency coloring
fig = viz.draw_dfg(dfg, min_frequency=20, color_by='frequency')
plt.savefig('output/process_map.png', dpi=150, bbox_inches='tight')

# Cycle time distribution
case_durations = analyzer.get_case_durations(df)
fig = charts.plot_cycle_time_distribution(case_durations)
plt.savefig('output/cycle_time.png', dpi=150, bbox_inches='tight')
```

## 📈 Generated Visualizations

After running `run_analysis.py`, you'll find these visualizations in `output/`:

1. **process_map_frequency.png** - Process map colored by transition frequency
2. **process_map_performance.png** - Process map colored by performance (red = slow)
3. **cycle_time_distribution.png** - Histogram of case durations
4. **activity_frequency.png** - Bar chart of top 15 activities
5. **variant_frequency.png** - Bar chart of top 10 process variants
6. **throughput_timeline.png** - Monthly case throughput over time

## 🧠 Key Concepts Explained

### Event Log
A structured collection of events where each event has:
- **Case ID**: Unique identifier for a process instance (e.g., purchase order)
- **Activity**: What happened (e.g., "Create Purchase Order")
- **Timestamp**: When it happened
- **Resource**: Who/what performed it
- **Attributes**: Additional context (vendor, amount, etc.)

### Directly-Follows Graph (DFG)
A directed graph showing which activities directly follow each other:
- **Nodes** = Activities
- **Edges** = Transitions between activities
- **Edge weights** = Frequency or average duration

### Process Variant
A unique sequence of activities observed in the log. Example:
```
Variant 1: Create PO → Receive Goods → Receive Invoice → Pay Invoice
Variant 2: Create PO → Receive Invoice → Receive Goods → Pay Invoice
```

### Happy Path
The most common process variant without rework, representing the "ideal" process flow.

### Bottleneck
An activity with long waiting times that slows down the overall process. Measured by:
- Average waiting time before the activity
- Impact score = occurrences × average wait time

## 📚 BPI Challenge 2019 Dataset

### Process Types

The dataset contains 4 procurement process types:

1. **3-Way Matching (Invoice after GR)**: Purchase Order → Goods Receipt → Invoice → Payment
2. **3-Way Matching (Invoice before GR)**: Purchase Order → Invoice → Goods Receipt → Payment
3. **2-Way Matching**: Purchase Order → Invoice → Payment (no goods receipt)
4. **Consignment**: Special inventory management process

### Key Activities

- `Create Purchase Order Item` - Start of procurement
- `Vendor creates invoice` - Vendor submits invoice
- `Record Goods Receipt` - Physical goods received
- `Record Invoice Receipt` - Invoice recorded in system
- `Clear Invoice` - Payment processed
- `Remove Payment Block` - Manual approval for payment

## 🛠️ Development

### Code Quality Features

- ✅ **Extensive comments** explaining algorithms and concepts
- ✅ **Type hints** throughout codebase
- ✅ **Docstrings** for all functions with examples
- ✅ **Learning notes** embedded in code
- ✅ **Educational focus** - code optimized for understanding

### Running Tests

```bash
# Run unit tests (when implemented)
pytest tests/

# Run specific module tests
python -m src.parser
python -m src.discovery
python -m src.performance
python -m src.conformance
```

## 🎓 Learning Resources

### Process Mining
- [Process Mining Manifesto](http://www.win.tue.nl/ieeetfpm/downloads/Process%20Mining%20Manifesto.pdf)
- van der Aalst, W. M. P. (2016). *Process Mining: Data Science in Action*
- [Coursera: Process Mining Course](https://www.coursera.org/learn/process-mining)

### BPI Challenge 2019
- [Official Challenge Page](https://icpmconference.org/2019/icpm-2019/contests-challenges/bpi-challenge-2019/)
- [Dataset Download](https://data.4tu.nl/articles/dataset/BPI_Challenge_2019/12715853)
- [Dataset Description Paper](https://doi.org/10.1007/978-3-030-26643-1_1)

## 🤝 Contributing

This is an educational project. Contributions that improve code clarity, add explanatory comments, or enhance learning value are welcome!

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes with clear messages
4. Push to the branch (`git push origin feature/improvement`)
5. Open a Pull Request

## 📝 License

MIT License - Free for educational and commercial use.

## 🙏 Acknowledgments

- **BPI Challenge 2019** organizers for the dataset
- **Wil van der Aalst** for pioneering process mining research
- **PM4Py** library as reference for understanding algorithms

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

**Built with ❤️ for learning process mining deeply**
