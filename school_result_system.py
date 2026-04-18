from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


def _require_deps() -> None:
    try:
        import numpy as np  # noqa: F401
        import pandas as pd  # noqa: F401
        import matplotlib.pyplot as plt  # noqa: F401
    except ModuleNotFoundError as exc:  # pragma: no cover
        missing = getattr(exc, "name", "a required package")
        print(
            f"Missing dependency: {missing}\n"
            "Install dependencies with:\n"
            "  pip install -r requirements.txt"
        )
        raise


np = None  # type: ignore[assignment]
pd = None  # type: ignore[assignment]
plt = None  # type: ignore[assignment]


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).strip().lower())


SUBJECT_SYNONYMS: dict[str, list[str]] = {
    "Maths": ["maths", "math", "mathematics"],
    "English": ["english"],
    "Physics": ["physics"],
    "Chemistry": ["chemistry", "chemistiry", "chmestistry", "chem"],
    "Physical Education": ["physicaleducation", "physicaled", "phyed", "pe"],
    "Information Practices": ["informationpractices", "informaticspractices", "ip"],
}

ID_COLUMN_CANDIDATES: dict[str, list[str]] = {
    "roll": ["rollno", "roll", "rollnumber", "admissionno", "studentid", "id"],
    "name": ["name", "studentname", "fullname"],
}

NON_SUBJECT_HINTS = {
    "class",
    "section",
    "stream",
    "house",
    "gender",
    "dob",
    "dateofbirth",
    "phone",
    "mobile",
    "address",
}


@dataclass
class Settings:
    pass_percentage: float = 33.0
    max_marks_per_subject: float = 100.0
    top_n: int = 5


@dataclass
class DatasetInfo:
    subject_cols: list[str]
    roll_col: str | None
    name_col: str | None


def _find_column(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    col_by_key: dict[str, str] = {}
    for col in df.columns:
        col_by_key.setdefault(_key(col), str(col))

    for cand in candidates:
        key = _key(cand)
        if key in col_by_key:
            return col_by_key[key]
    return None


def _guess_subject_columns(df: pd.DataFrame, exclude_cols: set[str]) -> list[str]:
    candidates = [c for c in df.columns if str(c) not in exclude_cols]
    guessed: list[str] = []

    for col in candidates:
        series = pd.to_numeric(df[col], errors="coerce")
        numeric_ratio = float(series.notna().mean()) if len(series) else 0.0
        if numeric_ratio >= 0.7:
            guessed.append(str(col))

    return guessed


def detect_columns(df: pd.DataFrame) -> DatasetInfo:
    roll_col = _find_column(df, ID_COLUMN_CANDIDATES["roll"])
    name_col = _find_column(df, ID_COLUMN_CANDIDATES["name"])

    exclude_cols: set[str] = set()
    if roll_col:
        exclude_cols.add(roll_col)
    if name_col:
        exclude_cols.add(name_col)

    for col in df.columns:
        if _key(col) in NON_SUBJECT_HINTS:
            exclude_cols.add(str(col))

    subject_cols: list[str] = []
    for _, synonyms in SUBJECT_SYNONYMS.items():
        found = _find_column(df, synonyms)
        if found and found not in subject_cols:
            subject_cols.append(found)

    if len(subject_cols) < 2:
        subject_cols = _guess_subject_columns(df, exclude_cols)

    if not subject_cols:
        raise ValueError(
            "Could not detect subject columns. "
            "Please make sure your CSV has subject mark columns."
        )

    return DatasetInfo(subject_cols=subject_cols, roll_col=roll_col, name_col=name_col)


def compute_results(df: pd.DataFrame, info: DatasetInfo, settings: Settings) -> pd.DataFrame:
    result_df = df.copy()

    marks = result_df[info.subject_cols].apply(pd.to_numeric, errors="coerce")
    missing = int(marks.isna().sum().sum())
    if missing:
        print(f"Note: {missing} mark(s) were missing/non-numeric; treated as 0.")
    marks = marks.fillna(0)

    total_max = float(len(info.subject_cols)) * float(settings.max_marks_per_subject)
    if total_max <= 0:
        raise ValueError("max_marks_per_subject must be > 0.")

    result_df["Total"] = marks.sum(axis=1)
    result_df["Percentage"] = np.round((result_df["Total"] / total_max) * 100.0, 2)
    result_df["Result"] = np.where(
        result_df["Percentage"] >= float(settings.pass_percentage), "PASS", "FAIL"
    )
    result_df["Rank"] = result_df["Percentage"].rank(method="min", ascending=False).astype(
        int
    )

    return result_df


def _display_cols(df: pd.DataFrame, info: DatasetInfo) -> list[str]:
    cols: list[str] = []
    if info.roll_col and info.roll_col in df.columns:
        cols.append(info.roll_col)
    if info.name_col and info.name_col in df.columns:
        cols.append(info.name_col)
    cols.extend(info.subject_cols)
    cols.extend(["Total", "Percentage", "Result", "Rank"])
    return [c for c in cols if c in df.columns]


def print_table(df: pd.DataFrame, info: DatasetInfo, title: str | None = None) -> None:
    if title:
        print("\n" + title)
        print("-" * len(title))

    cols = _display_cols(df, info)
    with pd.option_context(
        "display.max_rows",
        None,
        "display.max_columns",
        None,
        "display.width",
        120,
    ):
        print(df[cols].to_string(index=False))


def top_n(df: pd.DataFrame, n: int) -> pd.DataFrame:
    n = max(1, int(n))
    return df.sort_values(["Percentage", "Total"], ascending=[False, False]).head(n)


def bottom_n(df: pd.DataFrame, n: int) -> pd.DataFrame:
    n = max(1, int(n))
    return df.sort_values(["Percentage", "Total"], ascending=[True, True]).head(n)


def by_result(df: pd.DataFrame, result_value: str) -> pd.DataFrame:
    result_value = str(result_value).upper().strip()
    filtered = df[df["Result"] == result_value]
    if filtered.empty:
        return filtered
    if result_value == "PASS":
        return filtered.sort_values(["Percentage", "Total"], ascending=[False, False])
    return filtered.sort_values(["Percentage", "Total"], ascending=[True, True])


def _student_label(row: pd.Series, info: DatasetInfo) -> str:
    parts: list[str] = []
    if info.roll_col and info.roll_col in row:
        parts.append(f"Roll: {row[info.roll_col]}")
    if info.name_col and info.name_col in row:
        parts.append(f"Name: {row[info.name_col]}")
    return " | ".join(parts) if parts else "Student"


def search_students(df: pd.DataFrame, info: DatasetInfo, query: str) -> pd.DataFrame:
    query = str(query).strip()
    if not query:
        return df.iloc[0:0]

    q = query.lower()
    matches = df.iloc[0:0]

    if info.roll_col and info.roll_col in df.columns:
        roll_series = df[info.roll_col].astype(str).str.strip()
        exact = df[roll_series == query]
        if not exact.empty:
            return exact
        matches = df[roll_series.str.contains(re.escape(query), case=False, na=False)]
        if not matches.empty:
            return matches

    if info.name_col and info.name_col in df.columns:
        name_series = df[info.name_col].astype(str)
        matches = df[name_series.str.lower().str.contains(re.escape(q), na=False)]

    return matches


def choose_student(df: pd.DataFrame, info: DatasetInfo, query: str) -> pd.Series | None:
    matches = search_students(df, info, query)
    if matches.empty:
        print("No student found.")
        return None

    if len(matches) == 1:
        return matches.iloc[0]

    print(f"Found {len(matches)} students. Showing first 20:")
    preview = matches.head(20).reset_index(drop=True)
    for i, row in preview.iterrows():
        label = _student_label(row, info)
        print(f"{i + 1:>2}. {label} | {row['Percentage']}% | {row['Result']}")

    choice = input("Select number (or press Enter to cancel): ").strip()
    if not choice:
        return None
    if not choice.isdigit():
        print("Invalid selection.")
        return None
    idx = int(choice) - 1
    if idx < 0 or idx >= len(preview):
        print("Invalid selection.")
        return None
    return preview.iloc[idx]


def plot_class_pass_fail(df: pd.DataFrame) -> None:
    counts = df["Result"].value_counts().reindex(["PASS", "FAIL"]).fillna(0).astype(int)
    plt.figure(figsize=(6, 6))
    plt.pie(
        counts.values,
        labels=[f"{k} ({v})" for k, v in counts.items()],
        autopct="%1.1f%%",
        startangle=90,
    )
    plt.title("Pass vs Fail")
    plt.tight_layout()
    plt.show()


def plot_percentage_histogram(df: pd.DataFrame, settings: Settings) -> None:
    plt.figure(figsize=(8, 5))
    plt.hist(df["Percentage"], bins=10, edgecolor="black")
    plt.axvline(
        float(settings.pass_percentage),
        color="red",
        linestyle="--",
        label=f"Pass threshold ({settings.pass_percentage}%)",
    )
    plt.title("Percentage Distribution")
    plt.xlabel("Percentage")
    plt.ylabel("Number of Students")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_subject_averages(df: pd.DataFrame, info: DatasetInfo) -> None:
    marks = df[info.subject_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    averages = marks.mean(axis=0)

    plt.figure(figsize=(10, 5))
    plt.bar(averages.index.astype(str), averages.values)
    plt.title("Subject-wise Class Average")
    plt.xlabel("Subject")
    plt.ylabel("Average Marks")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.show()


def plot_student_marks(student: pd.Series, info: DatasetInfo) -> None:
    marks = pd.to_numeric(student[info.subject_cols], errors="coerce").fillna(0)
    label = _student_label(student, info)

    plt.figure(figsize=(10, 5))
    plt.bar(marks.index.astype(str), marks.values)
    plt.title(f"Marks: {label} | {student['Percentage']}% | {student['Result']}")
    plt.xlabel("Subject")
    plt.ylabel("Marks")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.show()


def export_results(df: pd.DataFrame, info: DatasetInfo, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = _display_cols(df, info)
    df[cols].to_csv(out_path, index=False)
    print(f"Saved: {out_path}")


def menu_loop(df: pd.DataFrame, info: DatasetInfo, settings: Settings) -> None:
    computed = compute_results(df, info, settings)

    while True:
        print(
            "\n=== School Result System ===\n"
            "1) Show all results\n"
            f"2) Show Top {settings.top_n}\n"
            f"3) Show Bottom {settings.top_n}\n"
            "4) Search student (view result)\n"
            "5) Visualize class result\n"
            "6) Visualize single student\n"
            "7) Export results to CSV\n"
            "8) Settings (pass %, top N)\n"
            "9) Show PASS students\n"
            "10) Show FAIL students\n"
            "0) Exit\n"
        )

        choice = input("Enter choice: ").strip()

        if choice == "1":
            print_table(computed, info, title="All Students")
        elif choice == "2":
            print_table(top_n(computed, settings.top_n), info, title=f"Top {settings.top_n}")
        elif choice == "3":
            print_table(
                bottom_n(computed, settings.top_n), info, title=f"Bottom {settings.top_n}"
            )
        elif choice == "4":
            query = input("Enter Roll No or Name: ").strip()
            student = choose_student(computed, info, query)
            if student is not None:
                print_table(pd.DataFrame([student]), info, title="Student Result")
        elif choice == "5":
            print(
                "\nClass Visualizations\n"
                "1) Pass vs Fail (pie)\n"
                "2) Percentage distribution (hist)\n"
                "3) Subject-wise averages (bar)\n"
                "0) Back\n"
            )
            sub = input("Choose: ").strip()
            if sub == "1":
                plot_class_pass_fail(computed)
            elif sub == "2":
                plot_percentage_histogram(computed, settings)
            elif sub == "3":
                plot_subject_averages(computed, info)
        elif choice == "6":
            query = input("Enter Roll No or Name: ").strip()
            student = choose_student(computed, info, query)
            if student is not None:
                plot_student_marks(student, info)
        elif choice == "7":
            out = input("Output file (default: output/results.csv): ").strip()
            out_path = Path(out) if out else Path("output/results.csv")
            export_results(computed, info, out_path)
        elif choice == "8":
            new_pass = input(
                f"Pass percentage (current {settings.pass_percentage}): "
            ).strip()
            new_top = input(f"Top/Bottom N (current {settings.top_n}): ").strip()

            if new_pass:
                try:
                    settings.pass_percentage = float(new_pass)
                except ValueError:
                    print("Invalid pass percentage. Keeping previous value.")
            if new_top:
                try:
                    settings.top_n = max(1, int(new_top))
                except ValueError:
                    print("Invalid N. Keeping previous value.")

            computed = compute_results(df, info, settings)
            print("Settings updated.")
        elif choice == "9":
            passed = by_result(computed, "PASS")
            title = f"PASS Students ({len(passed)})"
            if passed.empty:
                print(f"\n{title}\n" + "-" * len(title) + "\nNo students.")
            else:
                print_table(passed, info, title=title)
        elif choice == "10":
            failed = by_result(computed, "FAIL")
            title = f"FAIL Students ({len(failed)})"
            if failed.empty:
                print(f"\n{title}\n" + "-" * len(title) + "\nNo students.")
            else:
                print_table(failed, info, title=title)
        elif choice == "0":
            print("Goodbye.")
            return
        else:
            print("Invalid choice. Try again.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="School Result System (CSV based)")
    parser.add_argument(
        "csv",
        nargs="?",
        default=None,
        help="Path to CSV file (default: data/sample_marks.csv next to this script)",
    )
    parser.add_argument(
        "--pass-percentage", type=float, default=33.0, help="Pass cutoff %%"
    )
    parser.add_argument("--max-marks", type=float, default=100.0, help="Max marks per subject")
    parser.add_argument("--top-n", type=int, default=5, help="Top/Bottom N students")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _require_deps()
    global np, pd, plt  # noqa: PLW0603
    import numpy as np  # type: ignore[no-redef]
    import pandas as pd  # type: ignore[no-redef]
    import matplotlib.pyplot as plt  # type: ignore[no-redef]

    script_dir = Path(__file__).resolve().parent
    if args.csv:
        csv_path = Path(args.csv)
    else:
        csv_path = script_dir / "data" / "sample_marks.csv"

    if not csv_path.exists():
        alt_path = script_dir / csv_path
        if alt_path.exists():
            csv_path = alt_path
        else:
            raise FileNotFoundError(
                "CSV not found.\n"
                f"  Tried: {csv_path}\n"
                f"  Also tried: {alt_path}\n"
                f"  Current folder: {Path.cwd()}"
            )

    df = pd.read_csv(csv_path)
    info = detect_columns(df)
    settings = Settings(
        pass_percentage=float(args.pass_percentage),
        max_marks_per_subject=float(args.max_marks),
        top_n=int(args.top_n),
    )

    print(f"Loaded: {csv_path} ({len(df)} students)")
    print(f"Detected subjects: {', '.join(info.subject_cols)}")
    menu_loop(df, info, settings)


if __name__ == "__main__":
    main()
