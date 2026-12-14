# src/mmm_pipeline/data_prep.py
from typing import Any, Dict, Optional
import os
import shutil
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import base64
from io import BytesIO

from job_framework.mmm_pipeline.base import PipelineStep, StepResult, get_logger


class DataPrepStep(PipelineStep):
    """
    Data preparation step for MMM pipeline.

    Config keys (YAML):
      - sql_path: path to the SQL file, relative to the source root (string)
      - min_calendar_year: integer, default 2022
      - perform_eda: bool - also write the HTML validation report
      - date_col, sales_col, dim_col, channels, controls
      - output_file: file name of the modelling table (default "train.parquet")
    Injected by the processing job (never in the YAML):
      - output_dir: folder SageMaker uploads after the job
      - run_tag: tag added to every file name, e.g. train_20261214_163000.parquet
      - redshift: {workgroup_name, database, unload_role_arn, secret_arn, region_name} (no credentials)
      - s3_unload_path: S3 prefix used only for the Redshift UNLOAD
    A `reader` object can be injected for tests.
    """

    def __init__(self, config: Dict[str, Any], reader: Optional[Any] = None):
        super().__init__(config)
        # allow injection of a SQL reader for easier testing
        self._reader = reader
        self.logger = get_logger(self.__class__.__name__)
        self.logger.info("Starting DataPrepStep")
        self.sql_path = self._get_config("sql_path", None)
        self.s3_unload_path = self._get_config("s3_unload_path", None)
        self.redshift = self._get_config("redshift", None)
        self.output_dir = self._get_config("output_dir")
        self.output_file = self._get_config("output_file", "train.parquet")
        self.run_tag = self._get_config("run_tag")
        self.also_save_latest = bool(self._get_config("also_save_latest", True))
        self.min_calendar_year = int(self._get_config("min_calendar_year", 2022))
        self.perform_eda = self._get_config("perform_eda", default=False)
        self.date_col = self._get_config("date_col")
        self.sales_col = self._get_config("sales_col")
        self.dim_col = self._get_config("dim_col")
        self.channels = self._get_config("channels")
        self.controls = self._get_config("controls") or []

        self.plots_b64 = {}

    @classmethod
    def from_config(cls, config: Dict[str, Any]):
        return cls(config)

    # ----- helpers (small, testable) -----
    def _get_config(self, key: str, default=None):
        return self.config.get(key, default)

    def _tagged(self, name: str) -> str:
        """'train.parquet' -> 'train_<run_tag>.parquet' (unchanged when no run tag)."""
        if not self.run_tag:
            return name
        root, ext = os.path.splitext(name)
        return f"{root}_{self.run_tag}{ext}"

    def _out_path(self, name: str) -> str:
        if not self.output_dir:
            raise ValueError("output_dir is not set - pass --output-dir in the processing job arguments")
        os.makedirs(self.output_dir, exist_ok=True)
        return os.path.join(self.output_dir, self._tagged(name))

    def _save_latest_copy(self, tagged_path: str, name: str) -> None:
        """Untagged copy (e.g. train.parquet) for the next step, which reads a fixed name."""
        if self.also_save_latest and self.run_tag:
            shutil.copy(tagged_path, os.path.join(self.output_dir, name))

    def _run_sql_reader(self):
        """
        Uses an injected reader if provided; otherwise the SQLReader (Redshift Data API, no password).
        The reader is expected to expose read() -> pd.DataFrame
        """
        if self._reader:
            self.logger.info("Using injected SQL reader")
            return self._reader.read()

        try:
            from job_framework.mmm_pipeline.readers import SQLReader
        except Exception as exc:
            raise ImportError(
                "SQLReader class not found on PYTHONPATH. "
                "Inject a reader when testing or add the SQLReader to the container. "
                "Original error: " + str(exc)
            )

        reader = SQLReader(sql_path=self.sql_path, s3_unload_path=self.s3_unload_path, redshift=self.redshift)
        return reader.read()

    def _save_plot(self, name):
        """Internal helper to capture plots for HTML embedding."""
        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', dpi=100)
        buf.seek(0)
        self.plots_b64[name] = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close()

    # --- 1. SEGMENTED HEALTH & BALANCE ---
    def run_health_audit(self) -> pd.Series:
        self.logger.info("Auditing Data Integrity & Dimension Balance...")

        audit = {
            "Total Observations": len(self.data),
            "Weeks Covered": self.data[self.date_col].nunique(),
            "Missing Values": self.data.isnull().sum().sum(),
            "Zero Spend %": (self.data[self.channels] == 0).mean().mean() * 100
        }
        return pd.Series(audit)

    # --- 2. DIMENSIONAL REVENUE TRENDS ---
    def plot_revenue_segments(self):
        self.logger.info("Visualizing Dimensional Revenue Trends...")
        plt.figure(figsize=(16, 6))
        sns.lineplot(data=self.data, x=self.date_col, y=self.sales_col, hue=self.dim_col, palette='viridis', lw=2)

        # Holiday Overlay on Top (control columns named holiday_* / hldy_*)
        holiday_cols = [c for c in self.controls if c.startswith(('holiday_', 'hldy_')) and c in self.data.columns]
        if holiday_cols:
            h_mask = self.data[holiday_cols].max(axis=1) == 1
            plt.scatter(self.data.loc[h_mask, self.date_col], self.data.loc[h_mask, self.sales_col],
                        color='red', marker='x', s=20, alpha=0.5, label='Holiday Marker')

        plt.title("Revenue Evolution:", fontsize=16)
        plt.legend(title="Brand", loc='upper left')
        self._save_plot("revenue_trend")

    # --- 4. SPEND DISTRIBUTION (BOXENPLOTS) ---
    def plot_spend_boxen(self):
        self.logger.info("Generating Spend Distribution Profiles...")
        melted = self.data.melt(id_vars=[self.dim_col], value_vars=self.channels)
        plt.figure(figsize=(12, 10))
        sns.boxenplot(data=melted, x='value', y='variable', hue=self.dim_col, palette="Set2")
        plt.xscale('log')
        plt.title("Media Spend Concentration: (Log Scale)", fontsize=16)
        plt.xlabel("Weekly Spend Volume")
        self._save_plot("spend_dist")

    # --- 6. HTML STAKEHOLDER EXPORT ---
    def export_to_html(self, filename="MMM_Validation_Report.html") -> str:
        self.logger.info("Compiling HTML Stakeholder Report...")
        sections = [
            ("revenue_trend", "1. Revenue & Dimension Performance",
             "Weekly transient revenue by dimension, overlaid with holiday weeks."),
            ("segmented_corr", "2. Segmented Media Efficiency (Correlation)",
             "How media channels correlate with sales across segments. Large gaps suggest a need for hierarchical modeling."),
            ("spend_dist", "3. Spend Distribution Detail",
             'Outliers and spend consistency. Channels with more "tail" typically provide stronger training signals for the MMM.'),
        ]
        cards = "".join(
            f"""
                <div class="card">
                    <h2>{title}</h2>
                    <p>{text}</p>
                    <img src="data:image/png;base64,{self.plots_b64[key]}">
                </div>"""
            for key, title, text in sections if key in self.plots_b64      # only the plots that were produced
        )
        html_template = f"""
        <html>
        <head>
            <style>
                body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 40px; background-color: #f9f9f9; }}
                .container {{ max-width: 1100px; margin: auto; background: white; padding: 30px; border-radius: 15px; box-shadow: 0 5px 15px rgba(0,0,0,0.05); }}
                h1 {{ color: #2c3e50; border-bottom: 4px solid #3498db; padding-bottom: 10px; }}
                h2 {{ color: #2980b9; margin-top: 30px; border-left: 5px solid #3498db; padding-left: 15px; }}
                img {{ width: 100%; border-radius: 10px; margin: 20px 0; border: 1px solid #eee; }}
                p {{ font-size: 1.1em; color: #555; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>Multi-Dimensional MMM Validation</h1>
                <p>Run: {self.run_tag or ''}</p>{cards}
            </div>
        </body>
        </html>
        """

        # written to the job's output folder; the processing job uploads it to S3
        local_path = self._out_path(filename)
        with open(local_path, "w", encoding="utf-8") as f:
            f.write(html_template)
        self.logger.info("Report generated: %s", local_path)
        return local_path

    # ----- main runner -----
    def run(self) -> StepResult:
        """
        Execute the data prep:
          - read from Redshift via SQLReader (or injected reader)
          - filter / audit
          - write the modelling table to the job's output folder (uploaded to S3 by the processing job)
        """

        if self.sql_path is None and not self._reader:
            raise ValueError("sql_path must be provided in config or a reader must be injected for testing.")

        # 1. read
        try:
            self.logger.info("Running SQL reader with sql_path=%s", self.sql_path)
            df = self._run_sql_reader()
            if not isinstance(df, pd.DataFrame):
                raise TypeError("SQL reader returned non-DataFrame type: %s" % type(df))
            self.logger.info("SQL read finished, rows=%d cols=%d", df.shape[0], df.shape[1])
        except Exception as exc:
            self.logger.exception("Failed to read SQL data: %s", exc)
            raise

        final_df = df.copy()

        final_df[self.date_col] = pd.to_datetime(final_df[self.date_col])
        self.logger.info("minimum week start: %s", final_df[self.date_col].min())

        final_df = final_df[final_df[self.date_col].dt.year >= self.min_calendar_year]

        missing_controls = [c for c in self.controls if c not in final_df.columns]
        if missing_controls:
            self.logger.warning("control columns not in the data: %s", missing_controls)
        self.logger.info("null values count:\n%s",
                         final_df[[c for c in self.controls if c in final_df.columns]].isnull().sum())

        self.data = final_df.copy()
        self.logger.info("columns: %s", list(self.data.columns))

        artifacts = {"run_tag": self.run_tag}
        try:
            if self.perform_eda:
                self.logger.info("\n%s", self.run_health_audit())
                self.plot_revenue_segments()
                self.plot_spend_boxen()
                artifacts["report_path"] = self.export_to_html()
        except Exception as exc:
            self.logger.exception("Failed writing EDA report: %s", exc)
            raise

        # 2. write the modelling table: train_<run_tag>.parquet (+ train.parquet for the next step)
        try:
            out_path = self._out_path(self.output_file)
            final_df.to_parquet(out_path, index=False)
            self._save_latest_copy(out_path, self.output_file)
            self.logger.info("Wrote output to %s", out_path)
        except Exception as exc:
            self.logger.exception("Failed writing output: %s", exc)
            raise

        artifacts["train_path"] = out_path
        self.logger.info("DataPrepStep completed successfully")
        return StepResult(success=True, artifacts=artifacts)
