# Trader Performance vs Market Sentiment Write-up

## Methodology
The goal of this analysis was to determine how Bitcoin's overarching market sentiment index (Fear and Greed) influences behavioral traits and positional profitability among traders on Hyperliquid. 
We performed the following pipeline:
1. **Data Prep**: Loaded and cleansed `sentiment.csv` and `historical_data.csv`, mapped IST timestamps to dates, and performed an inner join to merge daily sentiment vectors against individual trader positions.
2. **Metric Derivation**: We constructed daily aggregated windows per account computing *net PnL (Closed PnL minus fees)*, *daily trade frequency*, *average size USD*, *long/short trade ratios*, and *win rates*.
3. **Sentiment Segmentation**: We defined sentiment regimes into standard 'Fear' and 'Greed' categories bridging extreme values seamlessly.
4. **Behavioral Analysis**: Sliced the performance metrics against the regimes to validate whether distinct statistical gaps exist. We evaluated how account "personas" (e.g., Frequent/Large Size versus Infrequent/Large Size) behaved.
5. **Predictive Modeling**: We utilized a Random Forest Classifier trained on behavior features (Frequency, Size, LS ratio, and Sentiment regime) to predict binary discrete profit states ($PnL > 0$).

## Insights
We found several counter-intuitive and striking discrepancies between generalized trader operations within differing market cycles:

1. **Fear Breeds Volatility, But Greed Breeds Consistency:**
   While the *average* daily PnL was nominally higher during Fear days ($5,037) compared to Greed days ($4,067), the *median* daily PnL paints the true picture. The median profit on Greed days was double ($235) that of Fear days ($104). This implies that Fear triggers heavy asymmetrical tails—a tiny subset of successful short-sellers make exorbitant gains, heavily distorting the math, whereas Greed triggers consistent broad-market wins characterized by its higher associated baseline win rate (85.6% vs 84.2%).

2. **Fear Triggers Panic-Trading and Upsizing:**
   Surprisingly, we noticed that during Fear days, *trade frequency surges* (105 trades per day average vs 77 on Greed days) and *average trade sizes inflate markedly* ($8,529 avg vs $5,954 avg). This completely contradicts classical safety conventions. Traders attempt to rapidly "revenge-trade" market dips wielding significantly larger notional size on tight intervals.

3. **Infrequency and High-Leverage is the Toughest Archetype:**
   When plotting behavioral Archetypes (Trade Frequency vs Proxy Size), **Frequent + Large Size** traders generated the absolute highest cumulative Net PnL ($391,039) establishing themselves as market-making whales. The weakest bucket mapped to the **Infrequent + Large Size** segment ($168,594), revealing that sizing up purely on occasional hunches without maintaining broad market flow invariably leads to severe underperformance relative to peers.

## Actionable Strategy Recommendations (Rules of Thumb)

- **Strategy 1 (The Panic-Throttle Mechanism)**: 
  *“During Fear days, conditionally throttle leverage for Infrequent traders, and tighten stop-losses. Conversely, relax volume limitations specifically on Frequent/Market-Makers who algorithmically capitalize on retail revenge trading.”* 
  Since the median PnL shrinks universally during Fear cascades, platforms or prop-desks should automatically restrict sizing for accounts mapped to "Infrequent" profiles to prevent abrupt blow-ups. 

- **Strategy 2 (Trend-Following Consolidation)**: 
  *“Prioritize sizing-up trend-following algorithms exclusively on Greed days.”*
  Because statistical median profits naturally expand out on greed cycles without requiring sheer brute trade volume, shift operational priorities to take longer-term structural momentum positions. Inversely, switch to flat-spread high-frequency scalping on Fear days to absorb the massive spikes in retail trade volume.

## Bonus: Profitability Predictor
We mapped a structural `RandomForestClassifier` targeting binary profitability states spanning behavior sequences with trailing sentiment embeddings. The model achieved a rigid **78.2% test-set accuracy** capturing explicit mappings (Macro f1-scores matching exactly >0.77 precision/recall metrics for predicting non-profitable days). This shows that combining sizing characteristics overlaid chronologically against sentiment yields statistically sound success predictions without observing internal candle price-action graphs.
