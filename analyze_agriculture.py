import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import kagglehub
from pathlib import Path

# ======================= CONFIGURATION =======================
DATA_DIR = Path.cwd()
PLOT_DIR = DATA_DIR / "plots"
REPORT_DIR = DATA_DIR / "reports"
PROCESSED_DIR = DATA_DIR / "processed"

for d in [PLOT_DIR, REPORT_DIR, PROCESSED_DIR]:
    d.mkdir(exist_ok=True)

# ======================= LOAD DATASET =======================
def load_data():
    csv_path = DATA_DIR / "Indian_crop_production_yield_dataset.csv"
    if csv_path.exists():
        print("Loading existing CSV file...")
        return pd.read_csv(csv_path)
    else:
        print("Downloading dataset from Kaggle...")
        path = kagglehub.dataset_download("arjunyadav99/indian-agriculture-crop-production-and-yield")
        for file in Path(path).glob("*.csv"):
            df = pd.read_csv(file)
            df.to_csv(csv_path, index=False)
            return df
        raise FileNotFoundError("CSV file not found in downloaded dataset")

df = load_data()
print(f"Dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# ======================= DATA CLEANING =======================
df.columns = df.columns.str.strip()
df['Crop_Year'] = df['Crop_Year'].astype(int)
df = df[(df['Area'] > 0) & (df['Production'] > 0) & (df['yield'] > 0)]
print(f"After cleaning: {df.shape}")

df.describe().to_csv(REPORT_DIR / "data_summary_stats.csv")

# ======================= HELPER FUNCTIONS =======================
def save_and_show(fig, name):
    fig.savefig(PLOT_DIR / name, bbox_inches='tight', dpi=150)
    plt.show(block=False)  # non-blocking display
    plt.pause(0.5)         # allow window to appear

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# ======================= 1. TOP CROPS BY TOTAL PRODUCTION =======================
crop_prod = df.groupby('Crop')['Production'].sum().sort_values(ascending=False).head(10)
fig1, ax = plt.subplots()
crop_prod.plot(kind='bar', ax=ax, color='green')
ax.set_title('Top 10 Crops by Total Production (Quintals)')
ax.set_xlabel('Crop')
ax.set_ylabel('Total Production (Quintals)')
ax.tick_params(axis='x', rotation=45)
save_and_show(fig1, "top_crops_production.png")

# ======================= 2. TOP STATES BY TOTAL PRODUCTION =======================
state_prod = df.groupby('State_Name')['Production'].sum().sort_values(ascending=False).head(10)
fig2, ax = plt.subplots()
state_prod.plot(kind='bar', ax=ax, color='orange')
ax.set_title('Top 10 States by Total Crop Production')
ax.set_xlabel('State')
ax.set_ylabel('Total Production (Quintals)')
ax.tick_params(axis='x', rotation=45)
save_and_show(fig2, "top_states_production.png")

# ======================= 3. YEARLY PRODUCTION TREND =======================
yearly_prod = df.groupby('Crop_Year')['Production'].sum().reset_index()
fig3, ax = plt.subplots()
ax.plot(yearly_prod['Crop_Year'], yearly_prod['Production'] / 1e9, marker='o', linestyle='-', color='blue')
ax.set_title('Total Crop Production Trend Over Years')
ax.set_xlabel('Year')
ax.set_ylabel('Total Production (Billions of Quintals)')
ax.grid(True)
save_and_show(fig3, "yearly_production_trend.png")

# ======================= 4. YIELD DISTRIBUTION FOR MAJOR CROPS =======================
top_crops = df.groupby('Crop')['Area'].sum().sort_values(ascending=False).head(8).index
df_top_crops = df[df['Crop'].isin(top_crops)]
fig4, ax = plt.subplots(figsize=(14, 6))
sns.boxplot(data=df_top_crops, x='Crop', y='yield', hue='Crop', palette='Set2', legend=False, ax=ax)
ax.set_title('Yield Distribution for Major Crops (Quintals/Hectare)')
ax.set_xlabel('Crop')
ax.set_ylabel('Yield (Q/Ha)')
ax.tick_params(axis='x', rotation=45)
save_and_show(fig4, "yield_distribution_major_crops.png")

# ======================= 5. SEASON-WISE PRODUCTION =======================
season_prod = df.groupby('Season')['Production'].sum().sort_values(ascending=False)
fig5, ax = plt.subplots()
season_prod.plot(kind='bar', ax=ax, color='teal')
ax.set_title('Total Production by Season')
ax.set_xlabel('Season')
ax.set_ylabel('Production (Quintals)')
ax.tick_params(axis='x', rotation=45)
save_and_show(fig5, "production_by_season.png")

# ======================= 6. CROP AREA DISTRIBUTION (TOP 10 CROPS) =======================
crop_area = df.groupby('Crop')['Area'].sum().sort_values(ascending=False).head(10)
fig6, ax = plt.subplots()
crop_area.plot(kind='pie', autopct='%1.1f%%', ax=ax, legend=False)
ax.set_title('Area Distribution Among Top 10 Crops (Hectares)')
ax.set_ylabel('')
save_and_show(fig6, "area_distribution_pie.png")

# ======================= 7. CORRELATION HEATMAP =======================
numeric_cols = ['Area', 'Production', 'yield']
corr = df[numeric_cols].corr()
fig7, ax = plt.subplots()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', ax=ax)
ax.set_title('Correlation between Area, Production & Yield')
save_and_show(fig7, "correlation_heatmap.png")

# ======================= 8. TOP DISTRICTS FOR RICE PRODUCTION =======================
rice_df = df[df['Crop'].str.lower() == 'rice']
if not rice_df.empty:
    top_districts = rice_df.groupby(['State_Name', 'District_Name'])['Production'].sum().sort_values(ascending=False).head(10).reset_index()
    top_districts['District_Full'] = top_districts['District_Name'] + ", " + top_districts['State_Name']
    fig8, ax = plt.subplots(figsize=(12,6))
    sns.barplot(data=top_districts, y='District_Full', x='Production', hue='District_Full', palette='viridis', legend=False, ax=ax)
    ax.set_title('Top 10 Districts for Rice Production')
    ax.set_xlabel('Total Production (Quintals)')
    ax.set_ylabel('District')
    save_and_show(fig8, "top_districts_rice.png")

# ======================= 9. YIELD TREND OVER YEARS FOR TOP 3 CROPS =======================
top3_crops = df.groupby('Crop')['Area'].sum().sort_values(ascending=False).head(3).index
df_top3 = df[df['Crop'].isin(top3_crops)]
yield_trend = df_top3.groupby(['Crop_Year', 'Crop'])['yield'].median().reset_index()
fig9, ax = plt.subplots()
for crop in top3_crops:
    subset = yield_trend[yield_trend['Crop'] == crop]
    ax.plot(subset['Crop_Year'], subset['yield'], marker='.', label=crop)
ax.set_title('Yield Trend for Top 3 Crops (Median Q/Ha)')
ax.set_xlabel('Year')
ax.set_ylabel('Yield (Q/Ha)')
ax.legend()
ax.grid(True)
save_and_show(fig9, "yield_trend_top3_crops.png")

# ======================= 10. STATE-WISE PRODUCTION SHARE FOR KHARIF VS RABI =======================
kharif_rabi = df[df['Season'].isin(['Kharif', 'Rabi'])]
state_season = kharif_rabi.groupby(['State_Name', 'Season'])['Production'].sum().unstack().fillna(0)
state_season_top10 = state_season.loc[state_season.sum(axis=1).sort_values(ascending=False).head(10).index]
fig10, ax = plt.subplots()
state_season_top10.plot(kind='bar', stacked=True, ax=ax, colormap='Set1')
ax.set_title('Kharif vs Rabi Production in Top 10 States')
ax.set_xlabel('State')
ax.set_ylabel('Total Production (Quintals)')
ax.tick_params(axis='x', rotation=45)
save_and_show(fig10, "kharif_rabi_stacked.png")

# ======================= 11. HISTOGRAM OF YIELD VALUES =======================
fig11, ax = plt.subplots()
df['yield'].hist(bins=100, ax=ax, color='purple', alpha=0.7)
ax.set_title('Distribution of Yield (Quintals/Hectare)')
ax.set_xlabel('Yield')
ax.set_ylabel('Frequency')
ax.set_xlim(0, df['yield'].quantile(0.99))
save_and_show(fig11, "yield_histogram.png")

# ======================= GENERATE TEXT REPORT =======================
with open(REPORT_DIR / "analysis_report.txt", "w") as f:
    f.write("INDIAN AGRICULTURE CROP PRODUCTION ANALYSIS\n")
    f.write("="*60 + "\n")
    f.write(f"Total records after cleaning: {len(df)}\n")
    f.write(f"Number of unique crops: {df['Crop'].nunique()}\n")
    f.write(f"Number of unique districts: {df['District_Name'].nunique()}\n")
    f.write(f"Year range: {df['Crop_Year'].min()} to {df['Crop_Year'].max()}\n")
    f.write("\nTop 5 Crops by Production:\n")
    f.write(crop_prod.head().to_string())
    f.write("\n\nTop 5 States by Production:\n")
    f.write(state_prod.head().to_string())
    f.write("\n\nTotal Production by Season:\n")
    f.write(season_prod.to_string())

# Keep all figure windows open until user presses a key
print("\nAll charts displayed. Press Enter to close them...")
plt.show(block=True)  # wait for user to close all windows
print("Done.")