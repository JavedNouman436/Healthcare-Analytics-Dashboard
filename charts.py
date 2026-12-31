"""One function for each chart."""
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
COLOR = "#1f77b4"


def new(title, x="", y=""):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.set(title=title, xlabel=x, ylabel=y)
    return fig, ax


def top_groups(df):
    return df["StratificationCategory1"].value_counts().head(6).index


def pie(df):
    fig, ax = new("Share of records by category")
    s = df["StratificationCategory1"].value_counts()
    wedges, _, _ = ax.pie(s, autopct="%1.0f%%", colors=sns.color_palette("Blues_r", len(s)))
    ax.legend(wedges, s.index, loc="center left", bbox_to_anchor=(1, 0.5))
    return fig


def histogram(df):
    fig, ax = new("Distribution of values", "Value", "Records")
    ax.hist(df["DataValue"], bins=30, color=COLOR)
    return fig


def line(df):
    fig, ax = new("Median value by year", "Year", "Median value")
    s = df.groupby("YearStart")["DataValue"].median()
    ax.plot(s.index, s.values, marker="o", color=COLOR)
    ax.set_xticks(s.index)
    return fig


def bar(df):
    fig, ax = new("Top 10 states by median value", "Median value", "State")
    s = df.groupby("LocationDesc")["DataValue"].median().nlargest(10)
    sns.barplot(x=s.values, y=s.index, color=COLOR, ax=ax)
    return fig


def scatter(df):
    fig, ax = new("Value vs confidence interval width", "Value", "Interval width")
    d = df.sample(min(len(df), 3000), random_state=1)
    ax.scatter(d["DataValue"], d["IntervalWidth"], s=12, alpha=0.5, color=COLOR)
    return fig


def box(df):
    fig, ax = new("Spread and outliers by category", "Value", "Category")
    d = df[df["StratificationCategory1"].isin(top_groups(df))]
    sns.boxplot(data=d, x="DataValue", y="StratificationCategory1", color=COLOR, ax=ax)
    return fig


def heatmap(df):
    fig, ax = new("Correlation of numerical columns")
    cols = df.select_dtypes("number").columns
    corr = df[cols].loc[:, df[cols].nunique() > 1].corr()
    if len(corr) > 1:
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    return fig


def area(df):
    fig, ax = new("Cumulative records over time", "Year", "Total records")
    s = df.groupby("YearStart").size().cumsum()
    ax.fill_between(s.index, s.values, color=COLOR, alpha=0.6)
    ax.set_xticks(s.index)
    return fig


def count(df):
    fig, ax = new("Records per group (top 12)", "Records", "Group")
    order = df["Stratification1"].value_counts().head(12).index
    sns.countplot(data=df, y="Stratification1", order=order, color=COLOR, ax=ax)
    return fig


def violin(df):
    fig, ax = new("Value density by category", "Value", "Category")
    d = df[df["StratificationCategory1"].isin(top_groups(df))]
    sns.violinplot(data=d, x="DataValue", y="StratificationCategory1", color=COLOR, cut=0, ax=ax)
    return fig


SECTIONS = {
    "Composition": [pie, count],
    "Distribution": [histogram, box, violin],
    "Trends": [line, area],
    "Comparison and relationships": [bar, scatter, heatmap],
}
