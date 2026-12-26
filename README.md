# AI Financial Analysis and Automated Reporting System

A command-line tool that turns daily stock or crypto prices into a short written report. It downloads daily closing prices from Alpha Vantage, calculates the key figures in Python, passes them through five CrewAI agents powered by Google Gemini, and saves the result as Markdown and PDF with a price chart.

## How it works

```
Alpha Vantage daily prices
  -> Python calculates the figures and draws the chart
  -> 5 CrewAI agents run in sequence
  -> Python checks the figures in the final report
  -> report.md, report.pdf, trend.png
```

Python does all the calculations, so the language model only interprets figures and does not compute them.

### The 5 agents

| # | Agent | What it does | What it receives |
|---|---|---|---|
| 1 | Trend Analyst | Describes the direction and strength of the price trend | Source data |
| 2 | Risk Analyst | Describes volatility, drawdown and large daily moves | Source data |
| 3 | Insight Specialist | Combines the trend and risk findings into key insights | Output of agents 1 and 2 |
| 4 | Report Writer | Writes the structured report | Output of agents 1, 2 and 3 |
| 5 | Quality Reviewer | Checks every figure against the source data and corrects the draft | Draft report and source data |

After the Quality Reviewer finishes, a plain Python check looks for prices, percentages and decimal numbers in the report that do not match the source data. Any it finds are printed as a warning and added to the end of the report.

## Setup

You need Python 3.10 to 3.13 (CrewAI does not support 3.14 yet), an [Alpha Vantage API key](https://www.alphavantage.co/support/#api-key) and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/AbhiisHitman/AI-Financial-Analysis-and-Automated-Reporting-System.git
cd AI-Financial-Analysis-and-Automated-Reporting-System
python3.11 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Set three environment variables, or put them in a file named `.env` in the project folder:

```
ALPHA_VANTAGE_KEY=your_alpha_vantage_key
GEMINI_API_KEY=your_gemini_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

`.env` is listed in `.gitignore`. Never commit your keys. Model names change over time, so check [Google's model list](https://ai.google.dev/gemini-api/docs/models) if the one above stops working.

## How to run

```bash
python app.py stock AAPL
python app.py crypto BTC
```

Run `python app.py` with no arguments to be asked for the market type and symbol.

Each run overwrites these files in the current folder:

- `report.md`: the report in Markdown
- `report.pdf`: the report with the chart embedded
- `trend.png`: the daily closing price chart

## Tech stack

- Python
- CrewAI for the agents and the sequential workflow
- Google Gemini as the language model
- Alpha Vantage API for daily prices
- pandas for calculations
- Matplotlib for the chart
- Python-Markdown and fpdf2 for the PDF
- Rich for terminal output, python-dotenv for loading `.env`

## Limitations

- It uses daily data, not live prices. The latest crypto row can be the current, unfinished day.
- It looks at no more than the latest 100 daily closes.
- Stock prices are not adjusted for splits or dividends, so a split appears as a sudden price move.
- It uses closing prices only. News, company financials and trading volume are not analysed.
- Prices are labelled as USD. Symbols listed in other currencies are not converted.
- The market type matters: `stock BTC` returns a listed fund with the ticker BTC, not Bitcoin.
- Language models can make mistakes. The final Python check covers prices, percentages and decimal numbers, but not dates, whole numbers without a `$` or `%`, or the reasoning. It can also flag a correct figure that is not in the source data.
- Free API tiers have request limits, and Gemini can be overloaded at busy times, so a run can be slow or fail. Try again later or set a different `GEMINI_MODEL`.
- The sample files in `assets/` came from an earlier single-prompt version of this project, not from the five-agent workflow.

This project is for learning and is not financial advice.
