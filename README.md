# Trend-AI: Marketing Intelligence Dashboard

A Streamlit analytics dashboard for exploring search trend data, running time-series forecasts, and chatting with an AI marketing co-pilot.

## Features

- **Offline Sample Scenarios & Live Search Trends:** Explore bundled sample datasets (`athletic_brands`, `smartphones`, `indian_suvs`) out of the box, or fetch live Google Trends data via SerpApi.
- **Trend Analysis:** Interactive interest-over-time line charts, overall share breakdown, choropleth regional interest maps, monthly seasonality heatmaps, Year-over-Year growth tables, and additive seasonal decomposition (`statsmodels`).
- **Future Forecast:** 12-month (365-day) time-series forecasting with **Prophet** and confidence intervals.
- **AI Marketing Co-pilot:** Streaming chat assistant powered by **Gemini** grounded on the active trend summary and top regions.

## Tech Stack

- **UI & Visualization:** Streamlit, Plotly, Matplotlib
- **Data & Forecasting:** Pandas, Prophet, Statsmodels
- **APIs:** SerpApi (Google Trends), Google Generative AI (`google-generativeai`)

## Running Locally

```bash
pip install -r requirements.txt
streamlit run src/streamlit_app.py
```

For live Google Trends queries and the AI Co-pilot tab, configure `.streamlit/secrets.toml`:

```toml
SERPAPI_API_KEY = "your-serpapi-key"
GOOGLE_API_KEY = "your-google-ai-key"
```