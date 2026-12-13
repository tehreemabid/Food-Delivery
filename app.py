import io
import os

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns

st.set_page_config(page_title="Food Delivery Analysis", page_icon="🍔", layout="wide")


def show_plot():
    """Streamlit replacement for plt.show()."""
    _, middle, _ = st.columns([1, 4, 1])
    middle.pyplot(plt.gcf())
    plt.close("all")


st.title("🍔 Food Delivery Orders Analysis")
st.caption("Data cleaning and visualization dashboard")

# ---------------- Load data ----------------
DATA_PATH = "/content/BEyMNP.csv"

if os.path.exists(DATA_PATH):
    source = DATA_PATH
else:
    source = st.file_uploader("Upload BEyMNP.csv", type="csv")
    if source is None:
        st.info("Please upload the CSV file to continue.")
        st.stop()

df = pd.read_csv(source)
df = pd.DataFrame(df)

summary = st.container()  # key numbers, filled after cleaning

tab_overview, tab_cleaning, tab_charts, tab_export = st.tabs(
    ["📋 Overview", "🧹 Data Cleaning", "📊 Visualizations", "💾 Export"]
)

# ---------------- Overview ----------------
with tab_overview:
    st.subheader("First 5 Rows")
    st.dataframe(df.head(), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Dataset Info")
        buffer = io.StringIO()
        df.info(buf=buffer)
        st.code(buffer.getvalue(), language="text")
    with right:
        st.subheader("Statistical Summary")
        st.dataframe(df.describe(), width="stretch")

    df_indexed = df.set_index("Order_ID")
    with st.expander("Data indexed by Order ID"):
        st.dataframe(df_indexed, width="stretch")

raw_rows = len(df)
missing_values = int(df.isnull().sum().sum())

# ---------------- Data cleaning ----------------
with tab_cleaning:
    st.subheader("Missing Values")
    st.dataframe(df.isnull().sum().rename("Missing Count"))

    st.subheader("Fill Missing Delivery Time")
    mean_value = df["Delivery_Min"].mean()
    st.write("Mean delivery time:", mean_value)
    df["Delivery_Min"] = df["Delivery_Min"].fillna(48)
    st.dataframe(df, width="stretch")

    st.subheader("Duplicate Rows")
    duplicate_rows = df.duplicated().sum()
    st.write("Duplicate rows:", int(duplicate_rows))
    df.drop_duplicates(inplace=True)
    st.write("Shape after dropping duplicates:", str(df.shape))

    st.subheader("Drop Rows with Missing Order Amount")
    df = df.dropna(subset=["Order_Amount"])
    st.write("Shape:", str(df.shape))

    st.subheader("Remove Outliers")
    clean_df = df[(df["Delivery_Min"] <= 120) & (df["Order_Amount"] <= 10000)].copy()
    st.write("Rows in clean data:", len(clean_df))

    df["Order_Amount"] = df["Order_Amount"].fillna(clean_df["Order_Amount"])
    st.dataframe(df, width="stretch")

with summary:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw Rows", raw_rows)
    c2.metric("Missing Values", missing_values)
    c3.metric("Duplicate Rows", int(duplicate_rows))
    c4.metric("Rows Without Outliers", len(clean_df))

# ---------------- Visualizations ----------------
with tab_charts:
    # Chart 1
    st.subheader("Orders by Time Slot")
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="Time_Slot", order=["Lunch", "Dinner", "Late Night"], color="teal")
    plt.title("Total Orders by Time Slot")
    plt.xlabel("Time Slot")
    plt.ylabel("Number of Orders")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    show_plot()

    # Chart 2
    st.subheader("City and Order Status")
    plt.figure()
    sns.countplot(data=clean_df, x='City', hue='Status', palette="Set2")
    plt.title("Average Delivery Time by City")
    plt.xlabel("City")
    plt.ylabel("Average Delivery Time (minutes)")
    show_plot()

    # Chart 3
    st.subheader("Orders by City")
    df["City"] = df["City"].str.strip().str.title()
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="City", hue="City", palette="Set2", legend=False)
    plt.title("Which City Has the Highest Food Orders?")
    plt.xlabel("City")
    plt.ylabel("Total Orders")
    show_plot()

    # Chart 4
    st.subheader("Order Amount vs Delivery Time")
    plt.figure(figsize=(8, 4))
    sns.scatterplot(
        data=clean_df,
        x="Order_Amount",
        y="Delivery_Min",
        hue="City",
        palette="Set1_r",
        s=70,
        alpha=0.8,
    )
    plt.title("Order Amount vs Delivery Time (Categorized by City)")
    plt.grid(True, alpha=0.3)
    plt.legend(title="City")
    plt.xlabel("Order Amount (PKR)", fontsize=11, color="darkgreen")
    plt.ylabel("Delivery Time (Minutes)", fontsize=11, color="darkred")
    show_plot()

    # Chart 5
    st.subheader("Average Delivery Time by City and Time Slot")
    plt.figure(figsize=(8, 4))
    sns.barplot(
        data=clean_df,
        x="City",
        y="Delivery_Min",
        hue="Time_Slot",
        palette="Set1",
        errorbar=None
    )
    plt.axhline(y=45, linestyle="--", color="red")  # Reference line at 45 mins
    plt.title("Average Delivery Time by City (Categorized by Time Slot)", fontfamily="serif")
    plt.xlabel("City")
    plt.ylabel("Average Delivery Time (Minutes)", fontfamily="monospace")
    plt.legend(title="Time Slot")
    show_plot()

# ---------------- Export ----------------
with tab_export:
    st.subheader("Save Cleaned Data")
    df.to_csv("class test", index=False)
    st.success("File saved successfully!")
    st.download_button(
        "⬇️ Download cleaned CSV",
        data=df.to_csv(index=False),
        file_name="class test.csv",
        mime="text/csv",
    )

    with st.expander("Available Matplotlib fonts"):
        st.write(fm.get_font_names())
