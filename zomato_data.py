# ----------------------------
# STEP 1: Import Libraries
# ----------------------------
import sys, subprocess, os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["figure.figsize"] = (10,6)

# ----------------------------
# STEP 2: Load Dataset
# ----------------------------
FILE = "Zomato data.csv"
try:
    df = pd.read_csv(FILE)
except Exception:
    df = pd.read_csv(FILE, encoding="latin-1")

print("Dataset loaded. Shape:", df.shape)
print("Columns:", list(df.columns))
print(df.head())

# ----------------------------
# STEP 3: Clean Data
# ----------------------------
# 3.1 Clean rate column
if "rate" in df.columns:
    df["rate"] = df["rate"].astype(str).str.extract(r"(\d+\.\d+|\d+)")
    df["rate"] = pd.to_numeric(df["rate"], errors="coerce")

# 3.2 Clean votes
if "votes" in df.columns:
    df["votes"] = df["votes"].astype(str).str.replace(",","",regex=False)
    df["votes"] = pd.to_numeric(df["votes"], errors="coerce").fillna(0).astype(int)

# 3.3 Clean cost
if "approx_cost(for two people)" in df.columns:
    cost_col = "approx_cost(for two people)"
else:
    cost_col = "approx cost"

df[cost_col] = df[cost_col].astype(str).str.replace(r"[^0-9.]","",regex=True)
df[cost_col] = pd.to_numeric(df[cost_col], errors="coerce")

# 3.4 Normalize online_order
if "online_order" in df.columns:
    df["online_order"] = df["online_order"].astype(str).str.strip().str.lower()
    df["online_order"] = df["online_order"].map({"yes":"Yes","no":"No"})

# Drop duplicates
df.drop_duplicates(inplace=True)

print("\nData types:\n", df.dtypes)
print("\nNull counts:\n", df.isnull().sum())

# ----------------------------
# STEP 4: Analyses & Plots
# ----------------------------
OUT_DIR = "zomato_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

def save_plot(fname):
    path = os.path.join(OUT_DIR,fname)
    plt.tight_layout()
    plt.savefig(path,dpi=150)
    plt.show()
    plt.close()
    print("Saved:", path)

# Analysis 1: Types of Restaurants
type_col = "listed_in(type)"
if type_col in df.columns:
    type_counts = df[type_col].value_counts()
    type_counts.plot(kind="bar")
    plt.title("Types of Restaurants")
    plt.xlabel("Restaurant Type")
    plt.ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    save_plot("01_types.png")
    print("Most common type:", type_counts.idxmax())

# Analysis 2: Votes by Restaurant Type
votes_by_type = df.groupby(type_col)["votes"].sum().sort_values(ascending=False)
votes_by_type.plot(kind="bar")
plt.title("Votes by Restaurant Type")
plt.xlabel("Restaurant Type")
plt.ylabel("Total Votes")
plt.xticks(rotation=45, ha="right")
save_plot("02_votes.png")

# Analysis 3: Ratings Distribution
df["rate"].dropna().plot(kind="hist", bins=20, edgecolor="black")
plt.title("Ratings Distribution")
plt.xlabel("Rating")
plt.ylabel("Frequency")
save_plot("03_ratings.png")
print("Median rating:", df["rate"].median())

# Analysis 4: Cost Preference (Couples)
bins = [0,300,600,1000,2000,np.inf]
labels = ["<300","300-600","600-1000","1000-2000",">2000"]
df["cost_bin"] = pd.cut(df[cost_col], bins=bins, labels=labels)
df["cost_bin"].value_counts().plot(kind="bar")
plt.title("Cost Preference for Couples")
plt.xlabel("Cost Bin")
plt.ylabel("Number of Restaurants")
save_plot("04_cost.png")

# Analysis 5: Online vs Offline Ratings
if "online_order" in df.columns:
    df.boxplot(column="rate", by="online_order")
    plt.title("Online vs Offline Ratings")
    plt.suptitle("")
    plt.xlabel("Order Mode")
    plt.ylabel("Rating")
    save_plot("05_online_offline.png")

# Analysis 6: Online Orders by Type (Pivot + Heatmap using matplotlib imshow)
if "online_order" in df.columns:
    pivot = df.pivot_table(index=type_col, columns="online_order", values="name", aggfunc="count", fill_value=0)
    fig, ax = plt.subplots(figsize=(8,8))
    cax = ax.matshow(pivot.values, cmap="YlGnBu")
    plt.xticks(range(len(pivot.columns)), pivot.columns)
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.colorbar(cax)
    plt.title("Online vs Offline by Type")
    save_plot("06_heatmap.png")
    

# ---
# STEP 5: Insights
# ---
print("\n--- INSIGHTS ---")
print("1) Majority type:", df[type_col].value_counts().idxmax())
print("\n2) Votes per type (top 5):\n", votes_by_type.head())
rating_dist = pd.cut(df["rate"], bins=[0,2.5,3,3.5,4,4.5,5], labels=["<2.5", "2.5-3", "3-3.5", "3.5-4", "4-4.5", "4.5-5"])
print("\n3) Rating distribution (%):\n", rating_dist.value_counts(normalize=True)*100)

# ---
# STEP 5.5: VISUALIZATIONS
# ---
print("\n--- CREATING PLOTS ---")
import matplotlib.pyplot as plt
import seaborn as sns

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Zomato Restaurant Analysis', fontsize=16)

# Plot 1: Restaurant types distribution (Top 10)
type_counts = df[type_col].value_counts().head(10)
axes[0,0].bar(type_counts.index, type_counts.values)
axes[0,0].set_title('Top 10 Restaurant Types')
axes[0,0].tick_params(axis='x', rotation=45)
axes[0,0].set_ylabel('Number of Restaurants')

# Plot 2: Rating distribution
rating_counts = rating_dist.value_counts()
axes[0,1].pie(rating_counts.values, labels=rating_counts.index, autopct='%1.1f%%')
axes[0,1].set_title('Rating Distribution')

# Plot 3: Cost distribution
axes[1,0].hist(df[cost_col].dropna(), bins=20, edgecolor='black')
axes[1,0].set_title('Cost Distribution')
axes[1,0].set_xlabel('Cost for Two')
axes[1,0].set_ylabel('Frequency')

# Plot 4: Votes by restaurant type (Top 10)
votes_top = votes_by_type.head(10)
axes[1,1].bar(votes_top.index, votes_top.values)
axes[1,1].set_title('Top 10 Restaurant Types by Votes')
axes[1,1].tick_params(axis='x', rotation=45)
axes[1,1].set_ylabel('Total Votes')

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/summary_analysis.png", dpi=300, bbox_inches='tight')
plt.show()

# Additional plots based on online_order availability
if "online_order" in df.columns:
    # Online vs Offline comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot online order distribution
    online_counts = df["online_order"].value_counts()
    axes[0].pie(online_counts.values, labels=online_counts.index, autopct='%1.1f%%')
    axes[0].set_title('Online Order Availability')
    
    # Plot average rating by online order
    rating_by_online = df.groupby("online_order")["rate"].mean()
    axes[1].bar(rating_by_online.index, rating_by_online.values)
    axes[1].set_title('Average Rating by Order Mode')
    axes[1].set_ylabel('Average Rating')
    
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/online_analysis.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print the insights you already had
    avg_cost_online = df.loc[df["online_order"]=="Yes", cost_col].mean()
    print(f"\n4) Avg spending couples online: {avg_cost_online:.2f} (per person {avg_cost_online/2:.2f})")
    print(f"\n5) Mean rating by mode:\n", df.groupby("online_order")["rate"].mean())
    print("\n6) Top offline types:\n", df.loc[df["online_order"]=="No", type_col].value_counts().head())

# ---
# STEP 6: Save Cleaned Data
# ---
df.to_csv("zomato_cleaned.csv", index=False)
print("\nAnalysis complete! Cleaned file: zomato_cleaned.csv | Plots in folder:", OUT_DIR)