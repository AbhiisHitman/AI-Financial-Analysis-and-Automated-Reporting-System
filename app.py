"""Daily market data -> 5 CrewAI agents -> Markdown and PDF report."""

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path

# CrewAI reads these at import time.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

import markdown
import matplotlib

matplotlib.use("Agg")  # write image files without opening a window
import matplotlib.pyplot as plt
import pandas as pd
import requests
from crewai import LLM, Agent, Crew, Process, Task
from dotenv import load_dotenv
from fpdf import FPDF
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

ALPHA_VANTAGE_URL = "https://www.alphavantage.co/query"
REQUIRED_ENV = ("ALPHA_VANTAGE_KEY", "GEMINI_API_KEY", "GEMINI_MODEL")
MAX_DAYS = 100  # the free Alpha Vantage tier returns the latest 100 stock days

console = Console()

# Hide CrewAI's repeated notes about approximate token counts.
logging.getLogger("crewai.llms.base_llm").setLevel(logging.ERROR)


def load_settings():
    """Read settings from the environment (or a local .env file)."""
    load_dotenv(Path(__file__).with_name(".env"))
    settings = {name: os.getenv(name, "").strip() for name in REQUIRED_ENV}
    missing = [name for name, value in settings.items() if not value]
    if missing:
        raise RuntimeError("Missing environment variables: " + ", ".join(missing))
    return settings


def redact(text, settings):
    """Remove key values from text before it is shown."""
    for name in ("ALPHA_VANTAGE_KEY", "GEMINI_API_KEY"):
        if settings.get(name):
            text = text.replace(settings[name], "[hidden]")
    return text


def fetch_data(symbol, market_type, api_key):
    """Return up to MAX_DAYS daily closes, oldest first."""
    params = {"symbol": symbol, "apikey": api_key}
    if market_type == "crypto":
        params.update(function="DIGITAL_CURRENCY_DAILY", market="USD")
        series_name = "Time Series (Digital Currency Daily)"
    else:
        params.update(function="TIME_SERIES_DAILY", outputsize="compact")
        series_name = "Time Series (Daily)"

    response = requests.get(ALPHA_VANTAGE_URL, params=params, timeout=30)
    response.raise_for_status()
    payload = response.json()
    if series_name not in payload:
        # Errors and rate limits arrive as HTTP 200 with a message.
        reason = next(
            (payload[k] for k in ("Error Message", "Note", "Information") if k in payload),
            "unexpected response",
        )
        raise RuntimeError(f"Alpha Vantage returned no data for {symbol}: {reason}")

    closes = {
        day: float(row["4. close"])
        for day, row in payload[series_name].items()
        # Stock holidays can appear as zero-volume rows that repeat the last close.
        if market_type == "crypto" or float(row["5. volume"]) > 0
    }
    df = pd.DataFrame({"close": closes})
    df.index = pd.to_datetime(df.index)
    df = df.sort_index().tail(MAX_DAYS)
    if len(df) < 2:
        raise RuntimeError(f"Not enough daily data for {symbol}")
    return df


def build_source_data(df, symbol, market_type):
    """Calculate every figure in Python so the agents never do the maths."""
    close = df["close"]
    returns = close.pct_change().dropna() * 100
    drawdown = (close / close.cummax() - 1) * 100
    trough_day = drawdown.idxmin()
    peak_day = close.loc[:trough_day].idxmax()

    def r(value):
        # Keep more decimals for assets worth less than a dollar.
        return round(float(value), 2 if abs(value) >= 1 else 6)

    def average(days):
        return r(close.tail(days).mean()) if len(close) >= days else None

    return {
        "symbol": symbol,
        "market_type": market_type,
        "currency": "USD",
        "data_frequency": "daily close",
        "first_date": str(close.index[0].date()),
        "last_date": str(close.index[-1].date()),
        "days_of_data": len(close),
        "first_close": r(close.iloc[0]),
        "latest_close": r(close.iloc[-1]),
        "period_change_percent": round(float(close.iloc[-1] / close.iloc[0] - 1) * 100, 2),
        "highest_close": r(close.max()),
        "highest_close_date": str(close.idxmax().date()),
        "lowest_close": r(close.min()),
        "lowest_close_date": str(close.idxmin().date()),
        "average_close_last_20_days": average(20),
        "average_close_last_50_days": average(50),
        "daily_volatility_percent": round(float(returns.std()), 2) if len(returns) > 1 else None,
        "best_day_percent": round(float(returns.max()), 2),
        "worst_day_percent": round(float(returns.min()), 2),
        # The largest fall from a peak to a later low, with where it began and ended.
        "max_drawdown_percent": round(float(drawdown.min()), 2),
        "max_drawdown_peak_close": r(close[peak_day]),
        "max_drawdown_peak_date": str(peak_day.date()),
        "max_drawdown_trough_close": r(close[trough_day]),
        "max_drawdown_trough_date": str(trough_day.date()),
        "last_10_closes": {str(d.date()): r(v) for d, v in close.tail(10).items()},
    }


def save_chart(df, symbol, path="trend.png"):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(df.index, df["close"], linewidth=1.8)
    ax.set_title(f"{symbol} daily closing price")
    ax.set_ylabel("Close (USD)")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def show_progress(output):
    console.print(f"[green]Finished:[/green] {output.agent.strip()}")


def build_crew(llm, source):
    """Five agents, one task each, run in order."""
    data = "SOURCE DATA (JSON):\n" + json.dumps(source, indent=2)
    rules = (
        "Use only figures that appear in the source data. Do not calculate or invent "
        "others, and do not mention news or events. This is not financial advice."
    )

    def agent(role, goal, backstory):
        return Agent(
            role=role, goal=goal, backstory=backstory, llm=llm,
            allow_delegation=False, verbose=False,
        )

    trend_analyst = agent(
        "Trend Analyst",
        "Describe the direction and strength of the price trend",
        "You read daily closing prices and moving averages and explain them plainly.",
    )
    risk_analyst = agent(
        "Risk Analyst",
        "Describe how risky the recent price behaviour has been",
        "You focus on volatility, drawdown and large daily moves.",
    )
    insight_specialist = agent(
        "Insight Specialist",
        "Combine the trend and risk findings into useful insights",
        "You explain what findings mean together, and what they cannot show.",
    )
    report_writer = agent(
        "Report Writer",
        "Turn the findings into a clear, structured report",
        "You write short financial reports for non-specialist readers.",
    )
    quality_reviewer = agent(
        "Quality Reviewer",
        "Make sure every figure in the report matches the source data",
        "You check each number, date and claim, and correct whatever is wrong.",
    )

    trend = Task(
        name="trend",
        description=f"Analyse the price trend for {source['symbol']}. {rules}\n\n{data}",
        expected_output="3 to 5 bullet points on the trend, with figures.",
        agent=trend_analyst,
    )
    risk = Task(
        name="risk",
        description=f"Analyse the price risk for {source['symbol']}. {rules}\n\n{data}",
        expected_output="3 to 5 bullet points on risk, with figures.",
        agent=risk_analyst,
        context=[],  # independent of the trend analysis
    )
    insight = Task(
        name="insight",
        description=f"Combine the trend and risk findings into key insights. {rules}",
        expected_output="3 key insights and 1 or 2 limits of this data.",
        agent=insight_specialist,
        context=[trend, risk],
    )
    write = Task(
        name="write",
        description=(
            f"Write the report for {source['symbol']} from the findings. {rules} Use these "
            "level-2 Markdown headings: Summary, Trend Analysis, Risk Analysis, Key "
            "Insights, Limitations. Do not add a title, image or code fence."
        ),
        expected_output="A Markdown report of 300 to 500 words with the five headings.",
        agent=report_writer,
        context=[trend, risk, insight],
    )
    review = Task(
        name="review",
        description=(
            "Check every number, date and claim in the draft report against the source "
            "data below. Correct anything that does not match and remove anything the "
            "source data does not support. If a mistake appears in more than one section, "
            "fix it in all of them. Keep the five headings, then add a final "
            "level-2 heading 'Reviewer Notes' that lists what you corrected, or says that "
            f"no corrections were needed. {rules}\n\n{data}"
        ),
        expected_output="Only the final corrected Markdown report, with no code fence.",
        agent=quality_reviewer,
        context=[write],
    )

    return Crew(
        agents=[trend_analyst, risk_analyst, insight_specialist, report_writer, quality_reviewer],
        tasks=[trend, risk, insight, write, review],
        process=Process.sequential,
        verbose=False,
        task_callback=show_progress,
    )


def strip_code_fence(text):
    """Remove a code fence if the model wrapped the whole report in one."""
    match = re.fullmatch(r"```(?:markdown|md)?\s*\n(.*?)\n?```", text.strip(), re.DOTALL)
    return (match.group(1) if match else text).strip()


def find_unmatched_figures(report, source):
    """Return decimal, $ and % figures in the report that are not in the source.

    This is a plain-code second check on the Quality Reviewer. Signs are ignored
    ("fell 3.2%" matches -3.2), and figures may be rounded.
    """
    values = [v for v in source.values() if isinstance(v, (int, float))]
    values += source["last_10_closes"].values()

    # The notes may quote figures that were wrong in the draft.
    body = re.split(r"^#+\s*Reviewer Notes", report, flags=re.MULTILINE | re.IGNORECASE)[0]
    unmatched = []
    for match in re.finditer(r"(\$\s?)?(\d[\d,]*(?:\.\d+)?)(\s?%)?", body):
        dollar, number, percent = match.groups()
        number = number.rstrip(",")
        if not (dollar or percent or "." in number):
            continue  # plain integers are mostly dates and day counts
        decimals = len(number.partition(".")[2])
        figure = float(number.replace(",", ""))
        tolerance = 0.5 * 10**-decimals + 1e-9
        if not any(abs(abs(v) - figure) <= tolerance for v in values):
            unmatched.append(match.group().strip())
    return list(dict.fromkeys(unmatched))


def save_markdown(title, body, path="report.md"):
    text = f"# {title}\n\n![Daily closing price](trend.png)\n\n{body}\n"
    Path(path).write_text(text, encoding="utf-8")


def save_pdf(title, body, chart="trend.png", path="report.pdf"):
    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    # Matplotlib ships DejaVu Sans, which covers characters the built-in PDF fonts lack.
    fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for style, suffix in (("", ""), ("B", "-Bold"), ("I", "-Oblique"), ("BI", "-BoldOblique")):
        pdf.add_font("DejaVu", style, fonts / f"DejaVuSans{suffix}.ttf")
    pdf.add_page()
    pdf.set_font("DejaVu", "B", 18)
    pdf.multi_cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
    pdf.image(chart, w=pdf.epw)
    pdf.ln(4)
    pdf.set_font("DejaVu", size=10)
    pdf.write_html(markdown.markdown(body, extensions=["tables", "sane_lists"]))
    pdf.output(path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market_type", nargs="?", choices=["stock", "crypto"])
    parser.add_argument("symbol", nargs="?", help="for example AAPL or BTC")
    args = parser.parse_args()
    if not args.market_type:
        args.market_type = console.input("Market type (stock/crypto): ").strip().lower()
    if args.market_type not in ("stock", "crypto"):
        parser.error("market type must be stock or crypto")
    if not args.symbol:
        args.symbol = console.input("Symbol (e.g. AAPL, BTC): ")
    args.symbol = args.symbol.strip().upper()
    if not args.symbol:
        parser.error("symbol is required")
    return args


def run(symbol, market_type, settings):
    console.print(f"Fetching daily data for {symbol} ({market_type})...")
    df = fetch_data(symbol, market_type, settings["ALPHA_VANTAGE_KEY"])
    source = build_source_data(df, symbol, market_type)
    save_chart(df, symbol)

    console.print("Running 5 agents...")
    model = settings["GEMINI_MODEL"].removeprefix("gemini/").removeprefix("models/")
    llm = LLM(model=f"gemini/{model}", api_key=settings["GEMINI_API_KEY"])
    result = build_crew(llm, source).kickoff()
    body = strip_code_fence(result.raw)

    unmatched = find_unmatched_figures(body, source)
    if unmatched:
        warning = "Figures not found in the source data, check these: " + ", ".join(unmatched)
        console.print(f"[yellow]{escape(warning)}[/yellow]")
        body += f"\n\n**Automated check:** {warning}"
    else:
        console.print("[green]Figure check passed[/green]")

    title = f"Financial Report: {symbol}"
    save_markdown(title, body)
    save_pdf(title, body)
    console.print("[bold green]Saved report.md, report.pdf and trend.png[/bold green]")


def main():
    args = parse_args()
    console.print(Panel.fit("AI Financial Analysis and Reporting", border_style="green"))
    settings = {}
    try:
        settings = load_settings()
        run(args.symbol, args.market_type, settings)
    except Exception as error:
        # Request errors can include the full URL, which contains the API key.
        console.print(f"[bold red]Error:[/bold red] {escape(redact(str(error), settings))}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
