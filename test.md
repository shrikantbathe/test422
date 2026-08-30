
I have historical candlestick data for a Nifty index consisting of 5-minute, 15-minute, 1-hour, and 1-day OHLC data, along with 20 EMA, 50 EMA, 100 EMA, and 200 EMA values.

How can I identify patterns that are followed by at least a 0.3% move in the open-to-close price of a 15-minute candle using machine learning and the Weka Java library?

I need to understand the pattern based on the 5-minute, 15-minute, 1-hour, and 1-day candles before a 15-minute candle begins, for which the probability of its open-to-close price moving by at least 0.3% is high.

The pattern may consider the previous candle series of the 5-minute, 15-minute, 1-hour, and 1-day timeframes.


