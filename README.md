# School Result System (IP)

A menu-driven **School Result System** built with **Python + NumPy + Pandas + Matplotlib**.

## Features
- Read marks from a CSV file (50–60 students supported).
- Auto-calculate **Total**, **Percentage**, **Rank**, and **Pass/Fail** (based on percentage).
- Show **Top 5** and **Bottom 5** students.
- Show all **PASS** students and all **FAIL** students.
- Search and view a **single student result**.
- Visualize:
  - Pass vs Fail (pie chart)
  - Percentage distribution (histogram)
  - Subject-wise class average (bar chart)
  - Single student marks (bar chart)

## CSV Format
Your CSV should include:
- A student identifier column: `Roll No` (or similar) and/or `Name`
- Subject columns (recommended names):
  - `Maths`, `English`, `Physics`, `Chemistry`, `Physical Education`, `Information Practices`

Example file: `data/sample_marks.csv`

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```bash
python school_result_system.py data/sample_marks.csv
```

Optional arguments:
```bash
python school_result_system.py data/sample_marks.csv --pass-percentage 33 --max-marks 100 --top-n 5
```
