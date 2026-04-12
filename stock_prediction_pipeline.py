"""
Stock Price Prediction Pipeline
==============================
Pipeline completo para predecir precios de acciones usando:
- Datos históricos de precios (OHLCV)
- Análisis de sentimiento de noticias

Autor: Claude Code
Fecha: 2026-04-09
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')
import joblib

# Configuración
print("=" * 60)
print("STOCK PRICE PREDICTION PIPELINE")
print("=" * 60)

# ============================================================
# 1. CARGA DE DATOS
# ============================================================
print("\n" + "=" * 60)
print("1. CARGA DE DATOS")
print("=" * 60)

prices = pd.read_csv('price.csv', parse_dates=['date'])
news = pd.read_csv('news.csv', parse_dates=['datetime'])

print(f"\n--- DATOS DE PRECIOS ---")
print(f"Registros: {len(prices)}")
print(f"Tickers: {list(prices['ticker'].unique())}")
print(f"Rango: {prices['date'].min().strftime('%Y-%m-%d')} a {prices['date'].max().strftime('%Y-%m-%d')}")

print(f"\n--- DATOS DE NOTICIAS ---")
print(f"Registros: {len(news)}")
print(f"Tickers: {list(news['ticker'].unique())}")
print(f"Rango: {news['datetime'].min().strftime('%Y-%m-%d')} a {news['datetime'].max().strftime('%Y-%m-%d')}")

# ============================================================
# 2. FEATURE ENGINEERING - PRECIOS
# ============================================================
print("\n" + "=" * 60)
print("2. FEATURE ENGINEERING - PRECIOS")
print("=" * 60)

def create_price_features(df):
    df = df.copy()
    df = df.sort_values(['ticker', 'date'])
    features_list = []

    for ticker in df['ticker'].unique():
        ticker_df = df[df['ticker'] == ticker].copy()

        # Retornos
        ticker_df['return_1d'] = ticker_df['close'].pct_change()
        ticker_df['return_5d'] = ticker_df['close'].pct_change(5)
        ticker_df['return_10d'] = ticker_df['close'].pct_change(10)
        ticker_df['return_20d'] = ticker_df['close'].pct_change(20)

        # Medias móviles
        for window in [5, 10, 20]:
            ticker_df[f'ma_{window}d'] = ticker_df['close'].rolling(window=window).mean()
            ticker_df[f'price_to_ma_{window}d'] = ticker_df['close'] / ticker_df[f'ma_{window}d']

        # Volatilidad
        ticker_df['volatility_5d'] = ticker_df['return_1d'].rolling(window=5).std()
        ticker_df['volatility_20d'] = ticker_df['return_1d'].rolling(window=20).std()
        ticker_df['daily_range_pct'] = (ticker_df['high'] - ticker_df['low']) / ticker_df['close']

        # Volumen
        ticker_df['volume_ma_5d'] = ticker_df['volume'].rolling(window=5).mean()
        ticker_df['volume_ma_20d'] = ticker_df['volume'].rolling(window=20).mean()
        ticker_df['volume_ratio'] = ticker_df['volume'] / ticker_df['volume_ma_20d']

        # RSI
        delta = ticker_df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        ticker_df['rsi_14d'] = 100 - (100 / (1 + rs))

        # MACD
        ema_12 = ticker_df['close'].ewm(span=12).mean()
        ema_26 = ticker_df['close'].ewm(span=26).mean()
        ticker_df['macd'] = ema_12 - ema_26
        ticker_df['macd_signal'] = ticker_df['macd'].ewm(span=9).mean()
        ticker_df['macd_histogram'] = ticker_df['macd'] - ticker_df['macd_signal']

        # Lags
        for lag in [1, 2, 3, 5]:
            ticker_df[f'close_lag_{lag}d'] = ticker_df['close'].shift(lag)
            ticker_df[f'return_lag_{lag}d'] = ticker_df['return_1d'].shift(lag)

        features_list.append(ticker_df)

    return pd.concat(features_list, ignore_index=True)

prices_features = create_price_features(prices)
feature_cols = [c for c in prices_features.columns if c not in ['date', 'ticker', 'open', 'high', 'low', 'close', 'volume']]
print(f"✅ Features creadas: {len(feature_cols)} columnas de precios")

# ============================================================
# 3. FEATURE ENGINEERING - NOTICIAS
# ============================================================
print("\n" + "=" * 60)
print("3. FEATURE ENGINEERING - NOTICIAS")
print("=" * 60)

def process_news_features(news_df):
    news_df = news_df.copy()
    news_df['date'] = pd.to_datetime(news_df['datetime']).dt.date

    # Contar noticias por día
    daily_news = news_df.groupby(['date', 'ticker']).size().reset_index(name='news_count')

    # Longitud de textos
    news_df['headline_length'] = news_df['headline'].str.len()
    text_stats = news_df.groupby(['date', 'ticker']).agg({
        'headline_length': ['mean', 'std']
    }).reset_index()
    text_stats.columns = ['date', 'ticker', 'headline_len_mean', 'headline_len_std']

    # Análisis de sentimiento simple
    positive_words = ['rise', 'rises', 'rising', 'gain', 'gains', 'up', 'surge', 'surges', 'jump', 'jumps',
                      'growth', 'profit', 'profits', 'strong', 'boost', 'high', 'record', 'beat', 'beats',
                      'upgrade', 'bullish', 'outperform', 'success', 'increase', 'soar', 'rally',
                      'positive', 'advance', 'advances', 'higher', 'best', 'top', 'outstanding']

    negative_words = ['fall', 'falls', 'falling', 'drop', 'drops', 'down', 'decline', 'declines', 'plunge', 'plunges',
                      'loss', 'losses', 'weak', 'cut', 'cuts', 'low', 'miss', 'misses', 'fail', 'fails',
                      'downgrade', 'bearish', 'underperform', 'decrease', 'crash', 'tumble', 'slump',
                      'negative', 'retreat', 'retreats', 'lower', 'worst', 'concern', 'worry', 'worries',
                      'block', 'blocks', 'ban', 'banned', 'fine', 'fines', 'crackdown', 'scrutiny', 'investigation']

    news_df['headline_lower'] = news_df['headline'].str.lower()
    news_df['positive_words'] = news_df['headline_lower'].apply(
        lambda x: sum(1 for word in positive_words if word in str(x))
    )
    news_df['negative_words'] = news_df['headline_lower'].apply(
        lambda x: sum(1 for word in negative_words if word in str(x))
    )

    sentiment = news_df.groupby(['date', 'ticker']).agg({
        'positive_words': 'sum',
        'negative_words': 'sum',
        'headline': 'count'
    }).reset_index()
    sentiment.columns = ['date', 'ticker', 'pos_words_sum', 'neg_words_sum', 'total_news']

    sentiment['sentiment_score'] = (sentiment['pos_words_sum'] - sentiment['neg_words_sum']) / (sentiment['total_news'] + 1)
    sentiment['sentiment_ratio'] = (sentiment['pos_words_sum'] + 1) / (sentiment['neg_words_sum'] + 1)
    sentiment['net_sentiment'] = sentiment['pos_words_sum'] - sentiment['neg_words_sum']

    # Combinar
    news_features = daily_news.merge(text_stats, on=['date', 'ticker'], how='left')
    news_features = news_features.merge(sentiment, on=['date', 'ticker'], how='left')
    news_features['date'] = pd.to_datetime(news_features['date'])
    news_features = news_features.fillna(0)

    return news_features

news_features = process_news_features(news)
print(f"Features de noticias creadas: {len(news_features.columns)} columnas")

# ============================================================
# 4. PREPARAR DATOS PARA MODELO
# ============================================================
print("\n" + "=" * 60)
print("4. PREPARACIÓN DE DATOS PARA EL MODELO")
print("=" * 60)

prices_features['date'] = pd.to_datetime(prices_features['date'])
combined = prices_features.merge(news_features, on=['date', 'ticker'], how='left')

# Rellenar días sin noticias
news_cols = ['news_count', 'headline_len_mean', 'headline_len_std', 'pos_words_sum',
             'neg_words_sum', 'total_news', 'sentiment_score', 'sentiment_ratio', 'net_sentiment']
combined[news_cols] = combined[news_cols].fillna(0)

# Crear target: retorno del siguiente día
combined = combined.sort_values(['ticker', 'date'])
combined['target_return_next_day'] = combined.groupby('ticker')['return_1d'].shift(-1)

# Seleccionar features
exclude_cols = ['date', 'ticker', 'open', 'high', 'low', 'close', 'volume',
                'target_return_next_day', 'datetime']
feature_columns = [c for c in combined.columns if c not in exclude_cols]

# Limpiar datos
model_data = combined[feature_columns + ['target_return_next_day', 'date', 'ticker']].copy()
model_data = model_data.replace([np.inf, -np.inf], np.nan)
model_data = model_data.dropna()

print(f"✅ Datos finales: {model_data.shape[0]} filas, {len(feature_columns)} features")

# ============================================================
# 5. ENTRENAMIENTO
# ============================================================
print("\n" + "=" * 60)
print("5. ENTRENAMIENTO Y EVALUACIÓN")
print("=" * 60)

X = model_data[feature_columns]
y = model_data['target_return_next_day']

# Escalar
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# División temporal 80/20
model_data_sorted = model_data.sort_values('date').reset_index(drop=True)
X_sorted = model_data_sorted[feature_columns]
y_sorted = model_data_sorted['target_return_next_day']

X_sorted_scaled = scaler.fit_transform(X_sorted)

split_idx = int(len(X_sorted) * 0.8)
X_train = X_sorted_scaled[:split_idx]
X_test = X_sorted_scaled[split_idx:]
y_train = y_sorted[:split_idx]
y_test = y_sorted[split_idx:]

print(f"Train: {len(X_train)} muestras | Test: {len(X_test)} muestras")

# Modelos
models = {
    'Ridge': Ridge(alpha=1.0),
    'Random Forest': RandomForestRegressor(
        n_estimators=100, max_depth=10, min_samples_split=5, random_state=42, n_jobs=-1
    ),
    'Gradient Boosting': GradientBoostingRegressor(
        n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42
    )
}

results = {}
print("\n" + "-" * 60)
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    results[name] = {
        'model': model,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'predictions': y_pred
    }

    print(f"{name:20s} | RMSE: {rmse:.6f} | MAE: {mae:.6f} | R²: {r2:+.4f}")

print("-" * 60)

# Mejor modelo
best_model_name = min(results, key=lambda x: results[x]['rmse'])
best_model = results[best_model_name]['model']
print(f"\n🏆 Mejor modelo: {best_model_name}")

# ============================================================
# 6. FEATURE IMPORTANCE
# ============================================================
print("\n" + "=" * 60)
print("6. FEATURES MÁS IMPORTANTES")
print("=" * 60)

if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
    feature_importance = list(zip(feature_columns, importances))
    feature_importance.sort(key=lambda x: x[1], reverse=True)

    print("\nTop 15 features más importantes:")
    for i, (feature, importance) in enumerate(feature_importance[:15], 1):
        print(f"  {i:2d}. {feature:25s} {importance:.4f}")
else:
    print("Ridge no tiene feature_importances_, pero penaliza features menos relevantes")

# ============================================================
# 7. ESTRATEGIA DE TRADING
# ============================================================
print("\n" + "=" * 60)
print("7. EVALUACIÓN DE ESTRATEGIA DE TRADING")
print("=" * 60)

best_predictions = results[best_model_name]['predictions']

# Señal: comprar si predicción > 0
strategy_returns = np.where(best_predictions > 0, y_test.values, -y_test.values)
cumulative_strategy = np.cumprod(1 + strategy_returns) - 1
cumulative_market = np.cumprod(1 + y_test.values) - 1

print(f"\nRetorno acumulado (Buy & Hold): {cumulative_market[-1]:.4f}")
print(f"Retorno acumulado (Estrategia): {cumulative_strategy[-1]:.4f}")

# Accuracy
correct_direction = ((best_predictions > 0) == (y_test.values > 0)).mean()
print(f"Accuracy de dirección: {correct_direction:.4f} ({correct_direction*100:.1f}%)")

# ============================================================
# 8. GUARDAR RESULTADOS
# ============================================================
print("\n" + "=" * 60)
print("8. GUARDANDO RESULTADOS")
print("=" * 60)

joblib.dump(best_model, 'best_stock_prediction_model.pkl')
joblib.dump(scaler, 'feature_scaler.pkl')

results_df = pd.DataFrame([
    {'Modelo': name, 'RMSE': r['rmse'], 'MAE': r['mae'], 'R2': r['r2']}
    for name, r in results.items()
])
results_df.to_csv('model_comparison.csv', index=False)

test_results = pd.DataFrame({
    'real_return': y_test.values,
    'predicted_return': best_predictions,
    'signal': np.where(best_predictions > 0, 1, -1),
    'strategy_return': strategy_returns
})
test_results.to_csv('test_predictions.csv', index=False)

print("✅ Archivos guardados:")
print("   - best_stock_prediction_model.pkl")
print("   - feature_scaler.pkl")
print("   - model_comparison.csv")
print("   - test_predictions.csv")

# ============================================================
# RESUMEN FINAL
# ============================================================
print("\n" + "=" * 60)
print("RESUMEN FINAL")
print("=" * 60)
print(f"""
Datos procesados:
  - Registros de precios: {len(prices)}
  - Noticias analizadas: {len(news)}
  - Features creadas: {len(feature_columns)}

Mejor modelo: {best_model_name}
  - RMSE: {results[best_model_name]['rmse']:.6f}
  - MAE:  {results[best_model_name]['mae']:.6f}
  - R²:   {results[best_model_name]['r2']:+.4f}

Estrategia de trading:
  - Accuracy de dirección: {correct_direction:.1%}
  - Retorno estrategia vs mercado: {cumulative_strategy[-1]:.2%} vs {cumulative_market[-1]:.2%}

Archivos generados:
  📓 stock_price_prediction.ipynb (notebook completo)
  🐍 stock_prediction_pipeline.py (script ejecutable)
  💾 best_stock_prediction_model.pkl (modelo entrenado)
  📊 test_predictions.csv (predicciones)
""")
print("=" * 60)
print("✅ PIPELINE COMPLETADO")
print("=" * 60)
