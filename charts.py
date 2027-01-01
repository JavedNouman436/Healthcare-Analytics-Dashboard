"""Memory-conscious healthcare dashboard charts."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLOR = "#1f77b4"
MAX_SAMPLE = 1500
TOP_GROUPS = 6


def new(title, x="", y=""):
    fig, ax = plt.subplots(figsize=(6, 3.5), dpi=80)
    ax.set_title(title)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    return fig, ax


def sample_data(df, size=MAX_SAMPLE):
    if len(df) > size:
        return df.sample(n=size, random_state=42)
    return df


def top_groups(df):
    if "StratificationCategory1" not in df.columns:
        return []

    return (
        df["StratificationCategory1"]
        .value_counts()
        .head(TOP_GROUPS)
        .index
        .tolist()
    )


def pie(df):
    fig, ax = new("Share of records by category")

    if "StratificationCategory1" in df.columns:
        counts = df["StratificationCategory1"].value_counts().head(8)

        if not counts.empty:
            wedges, _, _ = ax.pie(
                counts.values,
                autopct="%1.0f%%",
                startangle=90,
            )

            ax.legend(
                wedges,
                counts.index,
                loc="center left",
                bbox_to_anchor=(1, 0.5),
            )

    return fig


def histogram(df):
    fig, ax = new("Distribution of values", "Value", "Records")

    if "DataValue" in df.columns:
        values = sample_data(df[["DataValue"]], 15000)["DataValue"].dropna()

        if not values.empty:
            ax.hist(values, bins=30, color=COLOR)

    return fig


def line(df):
    fig, ax = new("Median value by year", "Year", "Median value")

    if {"YearStart", "DataValue"}.issubset(df.columns):
        grouped = (
            df.groupby("YearStart", observed=True)["DataValue"]
            .median()
            .sort_index()
        )

        if not grouped.empty:
            ax.plot(
                grouped.index,
                grouped.values,
                marker="o",
                color=COLOR,
            )

    return fig


def bar(df):
    fig, ax = new("Top 10 states by median value", "Median value", "State")

    if {"LocationDesc", "DataValue"}.issubset(df.columns):
        grouped = (
            df.groupby("LocationDesc", observed=True)["DataValue"]
            .median()
            .nlargest(10)
            .sort_values()
        )

        if not grouped.empty:
            ax.barh(grouped.index.astype(str), grouped.values, color=COLOR)

    return fig


def scatter(df):
    fig, ax = new(
        "Value vs confidence interval width",
        "Value",
        "Interval width",
    )

    required = ["DataValue", "IntervalWidth"]

    if set(required).issubset(df.columns):
        data = sample_data(df[required].dropna())

        if not data.empty:
            ax.scatter(
                data["DataValue"],
                data["IntervalWidth"],
                s=8,
                alpha=0.5,
                color=COLOR,
            )

    return fig


def box(df):
    fig, ax = new("Spread by category", "Value", "Category")

    if {"DataValue", "StratificationCategory1"}.issubset(df.columns):
        groups = top_groups(df)

        data = df.loc[
            df["StratificationCategory1"].isin(groups),
            ["DataValue", "StratificationCategory1"],
        ].dropna()

        data = sample_data(data)

        if not data.empty:
            labels = []
            values = []

            for group in groups:
                group_values = data.loc[
                    data["StratificationCategory1"] == group,
                    "DataValue",
                ].to_numpy()

                if len(group_values):
                    labels.append(str(group))
                    values.append(group_values)

            if values:
                ax.boxplot(
                    values,
                    tick_labels=labels,
                    vert=False,
                    showfliers=False,
                )

    return fig


def heatmap(df):
    fig, ax = new("Correlation of numerical columns")

    numeric = [
        column for column in [
            "DataValue",
            "DataValueAlt",
            "LowConfidenceLimit",
            "HighConfidenceLimit",
            "YearStart",
            "YearEnd",
        ]
        if column in df.columns
    ]

    if len(numeric) >= 2:
        data = sample_data(df[numeric].dropna(), 5000)
        corr = data.corr()

        image = ax.imshow(
            corr,
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
        )

        ax.set_xticks(range(len(numeric)))
        ax.set_yticks(range(len(numeric)))
        ax.set_xticklabels(numeric, rotation=45, ha="right")
        ax.set_yticklabels(numeric)

        for i in range(len(numeric)):
            for j in range(len(numeric)):
                value = corr.iloc[i, j]

                if pd.notna(value):
                    ax.text(
                        j,
                        i,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                    )

        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    return fig


def area(df):
    fig, ax = new("Cumulative records over time", "Year", "Total records")

    if "YearStart" in df.columns:
        counts = df.groupby("YearStart", observed=True).size().sort_index()
        cumulative = counts.cumsum()

        if not cumulative.empty:
            ax.fill_between(
                cumulative.index,
                cumulative.values,
                color=COLOR,
                alpha=0.5,
            )

    return fig


def count(df):
    fig, ax = new("Records per group (top 12)", "Records", "Group")

    if "Stratification1" in df.columns:
        counts = (
            df["Stratification1"]
            .value_counts()
            .head(12)
            .sort_values()
        )

        if not counts.empty:
            ax.barh(counts.index.astype(str), counts.values, color=COLOR)

    return fig


def violin(df):
    fig, ax = new("Value density by category", "Value", "Category")

    if {"DataValue", "StratificationCategory1"}.issubset(df.columns):
        groups = top_groups(df)

        data = df.loc[
            df["StratificationCategory1"].isin(groups),
            ["DataValue", "StratificationCategory1"],
        ].dropna()

        data = sample_data(data, 1000)

        if not data.empty:
            values = []
            labels = []

            for group in groups:
                group_values = data.loc[
                    data["StratificationCategory1"] == group,
                    "DataValue",
                ].to_numpy()

                if len(group_values) >= 2:
                    values.append(group_values)
                    labels.append(str(group))

            if values:
                ax.violinplot(
                    values,
                    vert=False,
                    showmeans=False,
                    showmedians=True,
                )

                ax.set_yticks(range(1, len(labels) + 1))
                ax.set_yticklabels(labels)

    return fig


SECTIONS = {
    "Composition": [pie, count],
    "Distribution": [histogram, box, violin],
    "Trends": [line, area],
    "Comparison and relationships": [bar, scatter, heatmap],
}