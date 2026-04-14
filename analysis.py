# %% [markdown]
# # Trader Performance vs Market Sentiment
# Analysis of how Bitcoin market sentiment (Fear/Greed) relates to trader behavior and performance on Hyperliquid.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style="darkgrid", palette="pastel")
plt.rcParams['figure.figsize'] = (10, 6)

# %% [markdown]
# ## Part A — Data Preparation

# %%
# 1. Load datasets
sentiment_df = pd.read_csv('sentiment.csv')
trader_df = pd.read_csv('historical_data.csv')

print("Sentiment Data Shape:", sentiment_df.shape)
print("Trader Data Shape:", trader_df.shape)

# Document missing values and duplicates
print("\n--- Missing Values ---")
print("Sentiment Missing:\n", sentiment_df.isna().sum())
print("Trader Missing:\n", trader_df.isna().sum())

print("\n--- Duplicates ---")
print("Sentiment Duplicates:", sentiment_df.duplicated().sum())
print("Trader Duplicates:", trader_df.duplicated().sum())

# Clean duplicates
sentiment_df = sentiment_df.drop_duplicates()
trader_df = trader_df.drop_duplicates()

# %%
# Convert timestamps and align datasets
# Sentiment date is already YYYY-MM-DD
sentiment_df['date'] = pd.to_datetime(sentiment_df['date'])

# Trader Data: Timestamp IST is in format DD-MM-YYYY HH:MM
# Convert to daily date
trader_df['Timestamp IST'] = pd.to_datetime(trader_df['Timestamp IST'], format='%d-%m-%Y %H:%M')
trader_df['date'] = trader_df['Timestamp IST'].dt.normalize()

# Merge datasets
# We will merge sentiment into the trader data
merged_df = pd.merge(trader_df, sentiment_df[['date', 'value', 'classification']], on='date', how='inner')
print("\nMerged Data Shape:", merged_df.shape)

# %%
# Create key metrics
# Convert Size USD and Closed PnL to numeric if they are not
merged_df['Size USD'] = pd.to_numeric(merged_df['Size USD'], errors='coerce')
merged_df['Closed PnL'] = pd.to_numeric(merged_df['Closed PnL'], errors='coerce')
merged_df['Fee'] = pd.to_numeric(merged_df['Fee'], errors='coerce')

# Map classifications into general Fear vs Greed (grouping extreme conditions)
def map_sentiment(c):
    if 'Fear' in str(c): return 'Fear'
    elif 'Greed' in str(c): return 'Greed'
    else: return 'Neutral'

merged_df['Sentiment_Group'] = merged_df['classification'].apply(map_sentiment)

# Compute daily aggregations per trader
daily_trader_stats = merged_df.groupby(['Account', 'date']).agg(
    daily_pnl=('Closed PnL', 'sum'),
    total_fee=('Fee', 'sum'),
    total_volume=('Size USD', 'sum'),
    num_trades=('Order ID', 'count'),
    avg_trade_size=('Size USD', 'mean'),
    long_trades=('Side', lambda x: sum(x.str.upper() == 'BUY')),
    short_trades=('Side', lambda x: sum(x.str.upper() == 'SELL')),
    sentiment=('Sentiment_Group', 'first') # Sentiments don't change within a given day
).reset_index()

# Win rate proxy: trades with positive PnL / trades with non-zero PnL
# To do this accurately, we can calculate daily win rate per trader
def get_win_rate(group):
    # Only consider trades that actually closed a position and generated PnL
    pnl_trades = group[group['Closed PnL'] != 0]['Closed PnL']
    if len(pnl_trades) == 0:
        return np.nan
    return sum(pnl_trades > 0) / len(pnl_trades)

win_rates = merged_df.groupby(['Account', 'date']).apply(get_win_rate).reset_index(name='win_rate')
daily_trader_stats = pd.merge(daily_trader_stats, win_rates, on=['Account', 'date'], how='left')

daily_trader_stats['long_short_ratio'] = daily_trader_stats['long_trades'] / (daily_trader_stats['short_trades'] + 1e-9)

# Leverage proxy: Volume / (PnL magnitude or standard balance proxy). 
# The dataset doesn't explicitly provide margin. We'll use avg_trade_size as a behavioral proxy for trade size.
# Net PnL (after fees)
daily_trader_stats['net_pnl'] = daily_trader_stats['daily_pnl'] - daily_trader_stats['total_fee']

print("\nDaily Trader Stats Sample:")
print(daily_trader_stats.head())

# %% [markdown]
# ## Part B — Analysis

# %%
# Question 1: Does performance differ between Fear vs Greed days?
perf_by_sentiment = daily_trader_stats.groupby('sentiment').agg(
    avg_daily_pnl=('net_pnl', 'mean'),
    median_daily_pnl=('net_pnl', 'median'),
    avg_win_rate=('win_rate', 'mean'),
    active_traders=('Account', 'nunique')
).reset_index()
print("\nPerformance by Sentiment:")
print(perf_by_sentiment)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.barplot(data=perf_by_sentiment[perf_by_sentiment['sentiment'].isin(['Fear', 'Greed'])], x='sentiment', y='avg_daily_pnl', ax=axes[0], palette=['#ef476f', '#2bd999'])
axes[0].set_title('Average Daily PnL: Fear vs Greed')
axes[0].set_ylabel('Average Net PnL (USD)')

sns.barplot(data=perf_by_sentiment[perf_by_sentiment['sentiment'].isin(['Fear', 'Greed'])], x='sentiment', y='avg_win_rate', ax=axes[1], palette=['#ef476f', '#2bd999'])
axes[1].set_title('Average Win Rate: Fear vs Greed')
axes[1].set_ylabel('Win Rate')
plt.savefig('performance_comparison.png')
plt.close()

# Question 2: Do traders change behavior based on sentiment?
behav_by_sentiment = daily_trader_stats.groupby('sentiment').agg(
    avg_trades_per_day=('num_trades', 'mean'),
    avg_trade_size=('avg_trade_size', 'mean'),
    avg_ls_ratio=('long_short_ratio', 'mean')
).reset_index()

print("\nBehavior by Sentiment:")
print(behav_by_sentiment)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
sns.barplot(data=behav_by_sentiment[behav_by_sentiment['sentiment'].isin(['Fear', 'Greed'])], x='sentiment', y='avg_trades_per_day', ax=axes[0])
axes[0].set_title('Avg Trade Frequency')

sns.barplot(data=behav_by_sentiment[behav_by_sentiment['sentiment'].isin(['Fear', 'Greed'])], x='sentiment', y='avg_trade_size', ax=axes[1])
axes[1].set_title('Avg Trade Size (USD)')

sns.barplot(data=behav_by_sentiment[behav_by_sentiment['sentiment'].isin(['Fear', 'Greed'])], x='sentiment', y='avg_ls_ratio', ax=axes[2])
axes[2].set_title('Long/Short Ratio')
plt.tight_layout()
plt.savefig('behavior_comparison.png')
plt.close()

# Identify Segments
# Aggregate per account
account_stats = daily_trader_stats.groupby('Account').agg(
    total_pnl=('net_pnl', 'sum'),
    avg_daily_trades=('num_trades', 'mean'),
    avg_trade_size=('avg_trade_size', 'mean'),
    days_active=('date', 'nunique')
).reset_index()

# Segments: Frequent vs Infrequent
median_freq = account_stats['avg_daily_trades'].median()
account_stats['freq_segment'] = np.where(account_stats['avg_daily_trades'] >= median_freq, 'Frequent', 'Infrequent')

# Segments: Large vs Small Size (Proxy for Leverage/Whale)
median_size = account_stats['avg_trade_size'].median()
account_stats['size_segment'] = np.where(account_stats['avg_trade_size'] >= median_size, 'Large Size', 'Small Size')

print("\nAccount Segments (Size vs Frequency) - PnL")
seg_pnl = account_stats.groupby(['freq_segment', 'size_segment'])['total_pnl'].mean().unstack()
print(seg_pnl)

# Merge segment back to daily
daily_trader_stats = pd.merge(daily_trader_stats, account_stats[['Account', 'freq_segment', 'size_segment']], on='Account', how='left')

plt.figure(figsize=(8,5))
sns.boxplot(data=account_stats, x='freq_segment', y='total_pnl', hue='size_segment', showfliers=False)
plt.title('Total PnL by Trader Segments')
plt.savefig('trader_segments.png')
plt.close()

# %% [markdown]
# ## Part C — Actionable Output & Bonus

# %%
# Simple Predictive Model
# Predict if a trader will be profitable on a given day based on sentiment and behavior
daily_trader_stats['is_profitable'] = (daily_trader_stats['net_pnl'] > 0).astype(int)

# Fill na win rates
daily_trader_stats['win_rate'] = daily_trader_stats['win_rate'].fillna(0.5)

features = ['num_trades', 'avg_trade_size', 'long_short_ratio']
# Add sentiment dummy
model_data = daily_trader_stats.dropna(subset=features)
model_data['sentiment_encoded'] = model_data['sentiment'].map({'Fear': 0, 'Greed': 1, 'Neutral': 2})

X = model_data[['num_trades', 'avg_trade_size', 'long_short_ratio', 'sentiment_encoded']]
y = model_data['is_profitable']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=50, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("\n--- Predictive Model (Profitability) ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
print(classification_report(y_test, y_pred))

# Feature importance map
# pd.Series(clf.feature_importances_, index=X.columns).plot(kind='barh', title='Feature Importance')

print("\nDone executing script and saving outputs.")
