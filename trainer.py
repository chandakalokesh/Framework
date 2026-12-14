# src/mmm_pipeline/train.py
"""
Trainer step adapted to the MMM framework (train.py).

This implements the logic you supplied (load_and_split, build_model, fix_dtypes, train, run)
but wrapped as a PipelineStep that reads options from a config dictionary and supports
injection of dependencies for testing (mmm class, function mappers, experiment logger).

Place this file at: src/mmm_pipeline/train.py
"""
# from __future__ import annotations

import os
import re
import gc
import json
import yaml
# import tempfile
# import logging
from typing import Any, Dict, List, Optional

# import pandas as pd
# import matplotlib.pyplot as plt
# import json

# # optional dependencies
# try:
#     import arviz as az
# except Exception:
#     az = None

from job_framework.mmm_pipeline.base import PipelineStep, StepResult, get_logger

# import yaml

# import warnings

# import arviz as az
# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd
# import seaborn as sns
# from sklearn.metrics import mean_absolute_percentage_error
# from sklearn.preprocessing import LabelEncoder

# from pymc_marketing.mmm.additive_effect import LinearTrendEffect
# from pymc_marketing.mmm.linear_trend import LinearTrend
# from pymc_marketing.mmm.multidimensional import (
#     MMM,
#     MultiDimensionalBudgetOptimizerWrapper,
# )

# from pymc_marketing.metrics import crps
# from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation, DelayedAdstock, WeibullCDFAdstock, WeibullPDFAdstock
# from pymc_marketing.mmm.transformers import geometric_adstock, logistic_saturation
# from pymc_marketing.mmm.utils import apply_sklearn_transformer_across_dim
# from pymc_marketing.prior import Prior
# from pymc_marketing.mmm.evaluation import compute_summary_metrics
# import scipy.stats as stats
# from typing import Dict, Any
# from pymc_marketing.prior import Prior

# import sagemaker
# # from sagemaker.experiments import Experiment, Run
# import boto3
# import pytensor
# pytensor.config.mode = "NUMBA"
# import time
# import pandas as pd

import pymc
import pymc_marketing
import arviz
import pytensor
import xarray
import warnings
import openpyxl
from typing import Any
import pymc as pm
import pymc.dims as pmd
from pymc_marketing.mmm.additive_effect import MuEffect

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import seaborn as sns
import matplotlib.dates as mdates

from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation, DelayedAdstock, WeibullCDFAdstock, WeibullPDFAdstock
from pymc_marketing.mmm.additive_effect import LinearTrendEffect
from pymc_marketing.mmm.linear_trend import LinearTrend
from pymc_marketing.mmm.multidimensional import (
    MMM,
    MultiDimensionalBudgetOptimizerWrapper,
)
#from pymc_marketing.paths import data_dir
from pymc_marketing.prior import Prior

warnings.filterwarnings("ignore", category=UserWarning)



# Notebook cell 8: seed = sum(map(ord, "mmm_multidimensional"))
DEFAULT_SEED: int = sum(map(ord, "mmm_multidimensional"))


def _control_effect_array(raw_values: pd.DataFrame, column: str, dates, mmm) -> np.ndarray:
    """
    Control array for an explicit set of dates: (date, dim) for a panel model, (date,) otherwise.
    Scaled by the std only (not centred), so the sign of the coefficient is the sign of the contribution.
    A dim whose column is constant (std = 0) is left unscaled instead of becoming inf/NaN.
    Dates beyond the known data (forecast / out-of-sample weeks) hold the last known value.
    """
    dates = pd.DatetimeIndex(pd.to_datetime(np.unique(np.asarray(dates))))
    dims = list(getattr(mmm, "dims", ()) or ())

    if dims:
        dim = dims[0]
        wide = raw_values.pivot_table(index="date", columns=dim, values=column, aggfunc="sum")
        std = wide.std().replace(0, np.nan)
        if std.isna().any():
            get_logger(__name__).warning("'%s' is constant (std=0) for %s; left unscaled",
                                         column, list(std[std.isna()].index))
        wide = wide / std.fillna(1.0)
        wide = wide.reindex(columns=list(mmm.model.coords[dim]))
        wide = wide.reindex(wide.index.union(dates)).sort_index().ffill().fillna(0.0)
        return wide.reindex(dates).to_numpy()

    series = raw_values.groupby("date")[column].sum()
    std = series.std()
    series = series / (std if std and np.isfinite(std) else 1.0)
    series = series.reindex(series.index.union(dates)).sort_index().ffill().fillna(0.0)
    return series.reindex(dates).to_numpy()


class PositiveControlEffect(MuEffect):
    """
    Control with a strictly POSITIVE coefficient (HalfNormal), added as a mu-effect.

    raw_values: long-format df with columns: date, <dim>, <column>
    """
    prefix: str
    column: str
    raw_values: Any
    sigma: float = 0.04

    def to_dict(self) -> dict[str, Any]:
        return {"prefix": self.prefix, "column": self.column, "sigma": self.sigma}

    def _build_array(self, mmm):
        return _control_effect_array(self.raw_values, self.column, mmm.model.coords["date"], mmm)

    def create_data(self, mmm):
        pmd.Data(f"{self.prefix}_x", self._build_array(mmm), dims=("date", *mmm.dims))

    def create_effect(self, mmm):
        x = mmm.model[f"{self.prefix}_x"]
        beta = pmd.HalfNormal(f"{self.prefix}_beta", sigma=self.sigma, dims=mmm.dims)
        return pmd.Deterministic(f"{self.prefix}_effect_contribution", x * beta)

    def set_data(self, mmm, model, X):
        # use the dates of the data being predicted (X), not the model's stored coords
        try:
            dates = X.coords["date"].values
        except AttributeError:
            dates = X[mmm.date_column].values
        pm.set_data({f"{self.prefix}_x": _control_effect_array(self.raw_values, self.column, dates, mmm)}, model=model)


class NegativeControlEffect(MuEffect):
    """
    Control with a strictly NEGATIVE coefficient (-HalfNormal), added as a mu-effect.

    raw_values: long-format df with columns: date, <dim>, <column>
    """
    prefix: str
    column: str
    raw_values: Any
    sigma: float = 0.04

    def to_dict(self) -> dict[str, Any]:
        return {"prefix": self.prefix, "column": self.column, "sigma": self.sigma}

    def _build_array(self, mmm):
        return _control_effect_array(self.raw_values, self.column, mmm.model.coords["date"], mmm)

    def create_data(self, mmm):
        pmd.Data(f"{self.prefix}_x", self._build_array(mmm), dims=("date", *mmm.dims))

    def create_effect(self, mmm):
        x = mmm.model[f"{self.prefix}_x"]
        beta_magnitude = pmd.HalfNormal(f"{self.prefix}_beta_magnitude", sigma=self.sigma, dims=mmm.dims)
        beta = pmd.Deterministic(f"{self.prefix}_beta", -beta_magnitude)
        return pmd.Deterministic(f"{self.prefix}_effect_contribution", x * beta)

    def set_data(self, mmm, model, X):
        try:
            dates = X.coords["date"].values
        except AttributeError:
            dates = X[mmm.date_column].values
        pm.set_data({f"{self.prefix}_x": _control_effect_array(self.raw_values, self.column, dates, mmm)}, model=model)


class TrainerStep(PipelineStep):
    """
    Trainer step implementing the provided notebook logic.

    Expected config keys (examples):
      - data_path: path to parquet file (optional if data_df provided)
      - date_column: name of date column (string)
      - train_test_split_date: split date (string or pd.Timestamp)
      - channel_columns: list of media exposure columns fed to the MMM (e.g. '*_Impressions').
                         If omitted they are derived from cost_columns ('_Spend' -> '_Impressions')
      - cost_columns: list of media cost column names (used for spend shares / entropy priors)
      - dim_column: panel dimension column (default 'brand')
      - control_effects: AUTO-MANAGED section. Keys:
            sign_lookup: {column: {sign: positive|negative, prefix: <model variable prefix>}} - the expected direction of
                         each control's impact (from the YAML; nothing is hard-coded in this file)
            enabled, auto_update, yaml_path, yaml_step_key, iteration, decision_basis ('contribution'|'coefficient'),
            sigma, sigma_by_column, auto_add_lookup_columns, lookup (override: {column: positive|negative|ignore}),
            positive, negative, converged, sync_targets, treat_ambiguous_as_misaligned (default true),
            auto_iterate (refit inside ONE job until aligned), max_iterations (safety cap, default 4)
            iteration 0 = BASE run: no control effect is applied. After every fit the contributions of the lookup
            columns are checked against the lookup and this section is rewritten in the YAML.
      - contribution_targets: template of contribution shares (% of the target) per group / item with
            min, max and action (adjust|report). Checked after every fit in the same loop; out-of-range
            'adjust' items get their prior moved (channel beta sigma, intercept mu, effect sigma) and the
            model is refit. Keys: enabled, max_iterations, tolerance_pp, damping, max_step, fast_loop,
            groups, items, state (written by the trainer).
      - model_config.saturation: entropy_prior_source (JSON path), entropy_prior_ref (name of the prior set),
            auto_populate_priors (default true): ref missing/empty in the JSON -> filled with historical spend shares
            finalize_priors (default true): converged job -> priors actually used are stored under `final_priors`
            spend_share_config: {lookback_window (weeks, null = whole training window), min_value (floor)}
      - positive_control_effects: LEGACY list of {prefix, column, sigma}; only used when `control_effects` is absent
                                  (default: none)
      - model_config.linear_trend: {n_changepoints, delta_b_sigma}
      - control_columns: list of control column names (optional)
      - sales_col: target column name (default 'y')
      - model_config: dict of model priors and options
      - sampler_config: dict (passed to mmm.fit)
      - function_mapper: dict mapping 'saturation' and 'adstock' names -> callables/classes
      - random_seed: int
      - load_model: bool (if True, load existing model)
      - model_input_path: path to load model when load_model True
      - output_local_dir: directory to save artifacts (the processing job's output dir, injected at runtime
                          via "{output_dir}"; SageMaker uploads it to S3)
      - run_tag: optional tag added to every file name (default: timestamp YYYYMMDD_HHMMSS in run_tag_timezone)
      - run_tag_timezone: timezone for the default run_tag (default 'Asia/Kolkata')
      - also_save_latest: also keep untagged copies of model / X / y files (default true)
      - experiment: optional experiment object with log_file and log_metric methods
    """

    def __init__(self, config: Dict[str, Any], mmm_cls: Optional[Any] = None, experiment: Optional[Any] = None):
        super().__init__(config)
        self.logger = get_logger(self.__class__.__name__)

        self.logger.info(config)

        # config-backed attributes (with defaults)
        self.data_path: Optional[str] = config.get("data_path")
        self.data_df: Optional[pd.DataFrame] = config.get("data_df")
        self.control_columns: List[str] = list(config.get("control_columns") or config.get("controls") or [])
        self.date_column: str = config.get("date_column", "date")
        self.dim_column: str = config.get("dim_column", "brand")
        split_date = config.get("train_test_split_date")
        self.train_test_split_date = pd.to_datetime(split_date) if split_date is not None else None
        self.cost_columns: List[str] = sorted(config.get("cost_columns") or config.get("costs") or [])  # notebook: cost_columns.sort()
        self.impression_suffix: str = config.get("impression_suffix", "_Impressions")
        self.spend_suffix: str = config.get("spend_suffix", "_Spend")
        channel_cols = config.get("channel_columns") or config.get("channels")
        if not channel_cols:
            channel_cols = [c.replace(self.spend_suffix, self.impression_suffix) for c in self.cost_columns]
            self.logger.warning("channel_columns not provided; derived from cost_columns: %s", channel_cols)
        self.channel_columns: List[str] = list(channel_cols)
        self.positive_control_effects: List[Dict[str, Any]] = list(config.get("positive_control_effects") or [])

        # ---- control-effect sign lookup + auto-managed section ----
        ce = config.get("control_effects")
        self.control_effects_cfg: Optional[Dict[str, Any]] = dict(ce) if isinstance(ce, dict) else None
        self.control_sign_lookup: Dict[str, Dict[str, str]] = self._build_sign_lookup(self.control_effects_cfg or {})
        self.applied_effects: List[Dict[str, Any]] = []
        self._prior_store: Optional[Dict[str, Any]] = None        # entropy-prior JSON, cached for the whole job
        self._last_prior_sigma: Optional[Dict[str, float]] = None  # sigma per channel used by the latest build
        self.model_control_columns: List[str] = list(self.control_columns)
        # ---- contribution-target template (share checks -> prior adjustment) ----
        tc = config.get("contribution_targets")
        self.contribution_targets_cfg: Optional[Dict[str, Any]] = dict(tc) if isinstance(tc, dict) else None
        _st = dict((self.contribution_targets_cfg or {}).get("state") or {})
        self._target_state: Dict[str, Any] = {
            "channel_multiplier": dict(_st.get("channel_multiplier") or {}),
            "intercept_mu": _st.get("intercept_mu"),
            "effect_sigma_multiplier": dict(_st.get("effect_sigma_multiplier") or {}),
        }
        self._target_iter: int = 0
        self.experiment_name: Optional[str] = config.get("experiment_name")
        self.trial_name: Optional[str] = config.get("trial_name")
        self.model_config: Dict[str, Any] = dict(config.get("model_config", {}) or {})
        self.sampler_config: Dict[str, Any] = dict(config.get("sampler_config", {}) or {})
        self.hdi_prob: float = float(config.get("hdi_prob", 0.94))
        self.random_seed: Optional[int] = config.get("random_seed", DEFAULT_SEED)
        self.rng: np.random.Generator = np.random.default_rng(seed=self.random_seed)
        self.sales_col: str = config.get("sales_col", "y")
        self.target_col = 'y'
        self.load_model: bool = bool(config.get("load_model", False))
        self.model_input_path: Optional[str] = config.get("model_input_path")
        self.output_local_dir: str = config.get("output_local_dir", "./temp")
        # ---- run tag: every file this job writes carries it, e.g. model_20261211_175300.nc ----
        # run_tag in the config overrides the timestamp (e.g. to share one tag across steps)
        self.run_tag: str = str(config.get("run_tag") or pd.Timestamp.now(
            tz=config.get("run_tag_timezone", "Asia/Kolkata")).strftime("%Y%m%d_%H%M%S"))
        # also keep an untagged "latest" copy of the model + X/y parquets so the downstream
        # steps that read fixed names (model_123.nc, X_train.parquet, ...) keep working
        self.also_save_latest: bool = bool(config.get("also_save_latest", True))

        # allow injection of MMM class + experiment (for tests / CI)
        self.mmm_cls = mmm_cls or MMM
        self.experiment = experiment or config.get("experiment")

        # default function mapper: allow override via config
        self.function_mapper = {'saturation': {'logistic': LogisticSaturation},
                                'adstock': {'delayed': DelayedAdstock,
                                            'geometric': GeometricAdstock,
                                            'weibullpdf': WeibullPDFAdstock,
                                            'weibullcdf': WeibullCDFAdstock}
                                }

        # runtime variables
        self.full_df: Optional[pd.DataFrame] = None
        self.train_df: Optional[pd.DataFrame] = None
        self.test_df: Optional[pd.DataFrame] = None
        self.X_train: Optional[pd.DataFrame] = None
        self.X_test: Optional[pd.DataFrame] = None
        self.y_train: Optional[pd.Series] = None
        self.y_test: Optional[pd.Series] = None
        self.spend_shares: Optional[Any] = None
        self.metrics: Dict[str, Any] = {}
        self.mmm: Optional[Any] = None
        self.idata: Optional[Any] = None


    @classmethod
    def from_config(cls, config: Dict[str, Any]):
        return cls(config)

    # ---------------------
    # Utility helpers
    # ---------------------
    @staticmethod
    def _slug(column: str) -> str:
        return re.sub(r"[^0-9A-Za-z]+", "_", column).strip("_").lower()[:40] or "ctrl"

    def _build_sign_lookup(self, ce_cfg: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
        """
        Expected sign of each control column, from control_effects.sign_lookup in the YAML:
            sign_lookup:
              ADR: {sign: negative, prefix: adr}
              rooms_available: positive          # short form; prefix derived from the column name
        control_effects.lookup ({column: positive|negative|ignore}) can still override single entries.
        """
        lookup: Dict[str, Dict[str, str]] = {}
        for col, spec in (ce_cfg.get("sign_lookup") or {}).items():
            spec = {"sign": spec} if isinstance(spec, str) else dict(spec or {})
            sign = str(spec.get("sign", "")).lower()
            if sign == "ignore":
                continue
            if sign not in ("positive", "negative"):
                raise ValueError(f"control_effects.sign_lookup['{col}']: sign must be positive, negative or ignore (got '{sign}')")
            lookup[col] = {"sign": sign, "prefix": str(spec.get("prefix") or self._slug(col))}
        for col, sign in (ce_cfg.get("lookup") or {}).items():
            if sign == "ignore":
                lookup.pop(col, None)
            elif sign in ("positive", "negative"):
                lookup.setdefault(col, {"prefix": self._slug(col)})
                lookup[col]["sign"] = sign
        prefixes = [v["prefix"] for v in lookup.values()]
        dup = sorted({p for p in prefixes if prefixes.count(p) > 1})
        if dup:
            raise ValueError(f"control_effects.sign_lookup: prefixes must be unique (duplicates: {dup})")
        if ce_cfg and ce_cfg.get("enabled", True) and not lookup:
            self.logger.warning("control_effects is enabled but sign_lookup is empty - no control sign will be checked")
        return lookup

    def _ensure_output_dir(self) -> str:
        os.makedirs(self.output_local_dir, exist_ok=True)
        return self.output_local_dir

    def _tagged(self, name: str) -> str:
        """'model.nc' -> 'model_<run_tag>.nc' (works on bare names, paths and s3 keys)."""
        root, ext = os.path.splitext(name)
        return f"{root}_{self.run_tag}{ext}"

    def _out_path(self, name: str) -> str:
        """Tagged path inside output_local_dir."""
        return os.path.join(self._ensure_output_dir(), self._tagged(name))

    # ---------------------
    # Core methods (from notebook)
    # ---------------------
    def load_and_split(self):
        """Load data from DataFrame or parquet and split to train/test based on date."""
        self.logger.info("Loading data and splitting into train/test")
        if isinstance(self.data_df, pd.DataFrame):
            df = self.data_df.copy()
        else:
            if not self.data_path:
                raise ValueError("data_path must be provided when data_df is not injected.")
            self.logger.info("Reading parquet from %s", self.data_path)
            df = pd.read_parquet(self.data_path)

        # applies to BOTH sources (was indented inside the parquet branch)
        if self.sales_col not in df.columns:
            raise ValueError(f"sales_col '{self.sales_col}' not found in data columns")
        df.rename(columns={self.sales_col: 'y'}, inplace=True)
        df.fillna(0, inplace=True)

        # Ensure date column exists and is datetime
        if self.date_column not in df.columns:
            raise ValueError(f"date_column '{self.date_column}' not found in data")
        df[self.date_column] = pd.to_datetime(df[self.date_column])

        # Full frame (train + test) is kept: mu-effects (control effects) need
        # values for the out-of-sample dates too.
        self.full_df = df.copy()

        if self.train_test_split_date is None:
            # Notebook: "Train Test Split --- Not needed at this point" -> fit on the full window
            self.logger.warning("train_test_split_date not provided; training on the full data window, test set is empty")
            self.train_df = df.reset_index(drop=True)
            self.test_df = df.iloc[0:0].reset_index(drop=True)
        else:
            mask = df[self.date_column] <= self.train_test_split_date
            self.train_df = df.loc[mask].reset_index(drop=True)
            self.test_df = df.loc[~mask].reset_index(drop=True)

        # prepare X/y
        self.X_train = self.train_df.drop(columns=[self.target_col])
        self.X_test = self.test_df.drop(columns=[self.target_col])
        self.y_train = self.train_df[self.target_col]
        self.y_test = self.test_df[self.target_col]

        # compute spend shares (notebook cell 52: reference dim only, because spend is
        # duplicated across brands; cost_columns sorted)
        if not self.cost_columns:
            self.logger.warning("cost_columns is empty; spend_shares will be an empty array.")
            self.spend_shares = []
        else:
            ref_dim = self.X_train[self.dim_column].unique()[0]
            ref = self.X_train[self.X_train[self.dim_column] == ref_dim]
            melt = (
                ref.melt(value_vars=self.cost_columns, var_name="channel", value_name="spend")
                .groupby("channel", as_index=False)
                .agg({"spend": "sum"})
                .sort_values(by="channel")
            )
            shares = melt["spend"] / melt["spend"].sum()
            self.spend_shares = shares.to_numpy()

        self.logger.info(
            "Loaded data: train rows=%d test rows=%d",
            len(self.train_df) if self.train_df is not None else 0,
            len(self.test_df) if self.test_df is not None else 0,
        )

    def _convert_dict_to_prior(self) -> Dict[str, Any]:
        """
        Parses the 'priors' section of model_config from YAML into Prior objects
        (notebook cell 72: intercept, gamma_control, likelihood).
        """
        raw_priors = self.model_config.get("priors", {}) or {}
        return {key: self._parse_prior_recursive(val) for key, val in raw_priors.items()}

    def _parse_prior_recursive(self, data: Any) -> Any:
        """
        Helper to turn dicts with 'dist' keys into Prior objects.

        Extras on top of plain parsing:
          * 'dims' given as a YAML list is converted to a tuple
          * {per_channel: {<channel_col>: value, ...}} is turned into a numpy array ordered like
            self.channel_columns (replaces the notebook's adstock_params / saturation_params dicts)
        """
        if isinstance(data, dict) and "per_channel" in data:
            per = data["per_channel"]
            missing = set(self.channel_columns) - set(per.keys())
            if missing:
                raise ValueError(f"per_channel prior is missing channels: {sorted(missing)}")
            return np.array([per[c] for c in self.channel_columns], dtype=float)

        if not isinstance(data, dict) or "dist" not in data:
            return data

        params = {}
        for k, v in data.items():
            if k == "dist":
                continue
            if k == "dims" and isinstance(v, (list, tuple)):
                params[k] = tuple(v)
            else:
                params[k] = self._parse_prior_recursive(v)
        return Prior(data["dist"], **params)

    def _spend_reference_frame(self, spend_df: pd.DataFrame, lookback_weeks=None) -> pd.DataFrame:
        """One reference dim (spend is duplicated across dims); optionally only the last `lookback_weeks` weeks."""
        ref_dim = spend_df[self.dim_column].unique()[0]
        ref = spend_df[spend_df[self.dim_column] == ref_dim].sort_values(self.date_column)
        if lookback_weeks:
            ref = ref.tail(int(lookback_weeks))
        per_dim = spend_df.groupby(self.dim_column)[self.cost_columns].sum()
        dev = (per_dim.sub(per_dim.iloc[0], axis=1).abs().max()
               / per_dim.iloc[0].replace(0, np.nan)).fillna(0)
        if (dev > 1e-6).any():
            self.logger.warning("spend differs across %s - spend shares use '%s' only; affected: %s",
                                self.dim_column, ref_dim, list(dev[dev > 1e-6].index))
        return ref

    def _build_entropy_from_spend(self, spend_df, channels, config):
        """
        Notebook cells 52-58: sigma_c = spend_share_c * multiplier_c

        spend share is taken from the reference dim only (spend is duplicated across brands) and
        normalised over all cost_columns. Impression column -> spend column via the suffixes.
        """
        multipliers = config.get("multipliers", {}) or {}
        min_sigma = config.get("min_sigma")

        ref = self._spend_reference_frame(spend_df, config.get("lookback_weeks"))
        total_spend = ref[self.cost_columns].sum(axis=0)
        share = total_spend / total_spend.sum()

        values = {}
        for ch in channels:
            cost_col = ch.replace(self.impression_suffix, self.spend_suffix)
            if cost_col not in share.index:
                raise ValueError(f"No cost column '{cost_col}' for channel '{ch}'")
            v = float(share[cost_col]) * float(multipliers.get(ch, 1.0))
            if min_sigma is not None and v < float(min_sigma):
                self.logger.info("channel '%s': spend share %.5f floored to min_value %s", ch, v, min_sigma)
                v = float(min_sigma)
            values[ch] = v
        return values

    def resolve_entropy_priors(self, prior_ref, json_store):
        """Returns a flat (n_channels,) sigma array ordered like self.channel_columns (notebook cell 60)."""
        if prior_ref not in json_store["priors"]:
            raise KeyError(f"Prior set '{prior_ref}' not found in the priors JSON (available: {list(json_store['priors'])})")
        prior_block = json_store["priors"][prior_ref]
        prior_type = prior_block.get("type", "manual")

        # ----------------------
        #  MANUAL MODE  (final sigma per channel, keyed by channel column)
        # ----------------------
        if prior_type == "manual":
            channel_dict = prior_block["channels"]

            missing = set(self.channel_columns) - set(channel_dict.keys())
            if missing:
                raise ValueError(f"Missing priors for channels: {missing}")
            extra = set(channel_dict.keys()) - set(self.channel_columns)
            if extra:
                self.logger.warning("Entropy priors defined for channels not in channel_columns (ignored): %s", extra)

            values = {ch: channel_dict[ch] for ch in self.channel_columns}

        # ----------------------
        # SPEND SHARE MODE
        # ----------------------
        elif prior_type == "spend_share":
            params = prior_block.get("params", {})
            values = self._build_entropy_from_spend(
                spend_df=self.X_train,
                channels=self.channel_columns,
                config=params
            )

        else:
            raise ValueError(f"Unknown entropy prior type: {prior_type}")

        # flat array, dims="channel" (no brand dimension)
        return np.array([values[c] for c in self.channel_columns], dtype=float)

    # -----------------------------------------------------------------------
    # Entropy-prior JSON:  empty -> base iteration fills it with historical spend shares
    #                      -> you adjust `priors` by hand and rerun
    #                      -> converged job copies the priors it used into `final_priors`
    # -----------------------------------------------------------------------
    @staticmethod
    def _normalise_prior_store(data: Any) -> Dict[str, Any]:
        data = data if isinstance(data, dict) else {}
        data.setdefault("version", "1.0")
        if not isinstance(data.get("priors"), dict):
            data["priors"] = {}
        if not isinstance(data.get("final_priors"), dict):
            data["final_priors"] = {}
        return data

    @classmethod
    def _read_prior_file(cls, path: str) -> Dict[str, Any]:
        """Missing file, empty file, '{}' and a full file are all valid."""
        data: Any = {}
        if path and os.path.exists(path) and os.path.getsize(path) > 0:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read().strip()
            data = json.loads(text) if text else {}
        return cls._normalise_prior_store(data)

    def load_entropy_priors(self, path):
        """Cached for the whole job, so every fit of the control-effect loop uses exactly the same priors."""
        if self._prior_store is None:
            self._prior_store = self._read_prior_file(path)
        return self._prior_store

    def _update_prior_file(self, path: str, mutate) -> bool:
        """
        Re-read the file, apply `mutate(store)`, write atomically. Re-reading means a manual edit of other entries
        is never overwritten. If the file cannot be written the change stays in memory and a copy is saved to the
        output dir (entropy_priors_update.json).
        """
        try:
            store = self._read_prior_file(path)
        except Exception:
            self.logger.exception("Could not read %s; using the in-memory copy", path)
            store = self._normalise_prior_store(self._prior_store)
        # entries created earlier in this job that never reached the file (e.g. it was not writable) must survive
        memory = self._normalise_prior_store(self._prior_store)
        for section in ("priors", "final_priors"):
            for ref, block in memory[section].items():
                current = store[section].get(ref)
                if not current or (current.get("type", "manual") == "manual" and not current.get("channels")):
                    store[section][ref] = block
        mutate(store)
        self._prior_store = store
        try:
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(store, f, indent=2, ensure_ascii=False)
                f.write("\n")
            os.replace(tmp, path)
            return True
        except Exception as e:
            sidecar = self._out_path("entropy_priors_update.json")
            with open(sidecar, "w", encoding="utf-8") as f:
                json.dump(store, f, indent=2, ensure_ascii=False)
            self.logger.warning("Priors JSON not written to %s (%s: %s). Copy saved to %s - paste it over the file.",
                                path, type(e).__name__, e, sidecar)
            return False

    def _ensure_base_priors(self, json_path: str, prior_ref: str, sat_cfg: Dict[str, Any]):
        """BASE iteration: if `prior_ref` is missing/empty in the JSON, fill it with the historical spend shares."""
        store = self.load_entropy_priors(json_path)
        block = store["priors"].get(prior_ref)
        is_empty = (not block) or (block.get("type", "manual") == "manual" and not block.get("channels"))
        if not is_empty:
            return
        if not sat_cfg.get("auto_populate_priors", True):
            raise KeyError(f"Prior set '{prior_ref}' is empty/missing in {json_path} and auto_populate_priors is false")

        gen = sat_cfg.get("spend_share_config") or {}
        lookback, floor = gen.get("lookback_window"), gen.get("min_value")
        values = self._build_entropy_from_spend(
            spend_df=self.X_train, channels=self.channel_columns,
            config={"lookback_weeks": lookback, "min_sigma": floor},
        )
        for ch, v in list(values.items()):
            if not np.isfinite(v) or v <= 0:          # HalfNormal sigma must be > 0
                self.logger.warning("channel '%s' has no historical spend; sigma set to 1e-6", ch)
                values[ch] = 1e-6

        ref = self._spend_reference_frame(self.X_train, lookback)
        historical = self._build_entropy_from_spend(self.X_train, self.channel_columns, {"lookback_weeks": lookback})
        entry = {
            "type": "manual",
            "channels": {ch: float(values[ch]) for ch in self.channel_columns},
            "generated": {
                "method": "historical_spend_share",
                "run_tag": self.run_tag,
                "created_at": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
                "weeks": int(ref[self.date_column].nunique()),
                "start": str(pd.to_datetime(ref[self.date_column]).min().date()),
                "end": str(pd.to_datetime(ref[self.date_column]).max().date()),
                "lookback_window": lookback, "min_value": floor,
                "historical_share": {ch: float(historical[ch]) for ch in self.channel_columns},
            },
        }

        def _mutate(s):
            if not s["priors"].get(prior_ref) or not s["priors"][prior_ref].get("channels"):
                s["priors"][prior_ref] = entry
        written = self._update_prior_file(json_path, _mutate)
        self.logger.info("BASE iteration: '%s' was empty -> filled with historical spend shares for %d channels (%s..%s)%s",
                         prior_ref, len(values), entry["generated"]["start"], entry["generated"]["end"],
                         "" if written else " [kept in memory only]")

    def finalize_priors(self, fit_info: Dict[str, Any], control_summary: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """
        When the control-effect iterations have converged, store the priors that were actually used in this
        (final) fit under `final_priors[<prior_ref>]`, with the multiplier vs the historical spend share.
        """
        sat_cfg = (self.model_config or {}).get("saturation", {}) or {}
        json_path, prior_ref = sat_cfg.get("entropy_prior_source"), sat_cfg.get("entropy_prior_ref")
        if not (json_path and prior_ref) or not sat_cfg.get("finalize_priors", True):
            return None
        if not control_summary or not control_summary.get("converged"):
            self.logger.info("priors not finalized: control-effect iterations have not converged")
            return None
        if not self._last_prior_sigma:
            return None

        sigma = dict(self._last_prior_sigma)
        used = self._prior_store["priors"].get(prior_ref, {}) if self._prior_store else {}
        base = (used.get("generated") or {}).get("historical_share")
        if not base:
            gen = sat_cfg.get("spend_share_config") or {}
            base = self._build_entropy_from_spend(self.X_train, self.channel_columns, {"lookback_weeks": gen.get("lookback_window")})
        ratios = {ch: (round(sigma[ch] / base[ch], 4) if base.get(ch) else None) for ch in sigma}
        entry = {
            "type": "manual",
            "channels": sigma,
            "finalized_at": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
            "run_tag": self.run_tag,
            "source_prior": prior_ref,
            "control_effects_iteration": control_summary.get("iteration_run"),
            "control_effects": {"positive": list(control_summary.get("positive", [])),
                                "negative": list(control_summary.get("negative", []))},
            "fit": {"diverging": fit_info.get("diverging"), "max_r_hat": fit_info.get("max_r_hat")},
            "adjusted_from_base": any(r is not None and abs(r - 1) > 1e-4 for r in ratios.values()),
            "multiplier_vs_historical_share": ratios,
        }
        def _store_final(s):
            s["final_priors"][prior_ref] = entry                                   # latest (used by tooling)
            hist = s.setdefault("final_priors_history", [])                       # every converged run, by run_tag
            if not any(isinstance(h, dict) and h.get("run_tag") == self.run_tag for h in hist):
                hist.append(dict(entry, prior_ref=prior_ref))
        written = self._update_prior_file(json_path, _store_final)
        self.logger.info("final priors stored under final_priors['%s'] (adjusted_from_base=%s)%s", prior_ref,
                         entry["adjusted_from_base"], "" if written else " [JSON not writable - see entropy_priors_update.json]")
        if self.experiment and written:
            try:
                self.experiment.log_file(json_path, name="entropy_priors")
            except Exception:
                self.logger.exception("Failed to log priors JSON")
        return {"prior_ref": prior_ref, "path": json_path, "written": written, **{k: entry[k] for k in ("adjusted_from_base", "fit")}}

    def build_model(self):
        """Build the MMM model instance and prepare it for training."""
        self.logger.info("Building MMM model")

        if self.mmm_cls is None:
            raise RuntimeError("MMM class not provided. Pass mmm_cls or install your MMM package.")

        # Work on a copy so we don't mutate the original config passed in
        model_cfg = dict(self.model_config or {})
        sampler_cfg = dict(self.sampler_config or {})

        lmax = int(model_cfg.get("lmax", 10))
        self.time_varying_intercept = bool(model_cfg.get("time_varying_intercept", False))
        self.time_varying_media = bool(model_cfg.get("time_varying_media", False))

        # ---- Adstock (notebook cell 70: Beta prior on alpha, per channel) ----
        ads_cfg = model_cfg.get("adstock", {})
        ads_type = ads_cfg.get("type", "geometric")
        ads_priors_raw = ads_cfg.get("priors", {})

        # Convert nested dicts to Prior objects
        ads_priors = {k: self._parse_prior_recursive(v) for k, v in ads_priors_raw.items()}

        adstock_class = self.function_mapper['adstock'].get(ads_type)
        adstock_obj = adstock_class(l_max=lmax, priors=ads_priors)

        # ---- Saturation (notebook cells 60-66) ----
        sat_cfg = model_cfg.get("saturation", {})
        sat_type = sat_cfg.get("type", "logistic")
        sat_priors_raw = sat_cfg.get("priors", {})

        # Process standard priors (like 'lam')
        sat_priors = {k: self._parse_prior_recursive(v) for k, v in sat_priors_raw.items()}

        # Handle the special 'beta' prior: HalfNormal with a per-channel sigma, dims="channel"
        json_path = sat_cfg.get("entropy_prior_source")
        prior_ref = sat_cfg.get("entropy_prior_ref")

        if json_path and prior_ref:
            self.load_entropy_priors(json_path)
            self._ensure_base_priors(json_path, prior_ref, sat_cfg)      # base iteration: empty JSON -> spend shares
            json_store = self._prior_store

            prior_sigma = self.resolve_entropy_priors(
                prior_ref,
                json_store
            )
            # contribution targets: per-channel sigma multipliers tuned by the loop
            _mult = (self._target_state or {}).get("channel_multiplier") or {}
            if _mult:
                prior_sigma = np.asarray(prior_sigma, dtype=float) * np.array(
                    [float(_mult.get(c, 1.0)) for c in self.channel_columns])
                self.logger.info("channel sigma multipliers applied: %s", _mult)
            self._last_prior_sigma = {c: float(v) for c, v in zip(self.channel_columns, prior_sigma)}

            sat_priors["beta"] = Prior(
                "HalfNormal",
                sigma=prior_sigma,
                dims="channel"
            )
        else:
            self.logger.warning("No entropy priors provided, skipping beta prior")

        saturation_class = self.function_mapper['saturation'].get(sat_type)
        saturation_obj = saturation_class(priors=sat_priors)

        # Transform model config into the MMM priors format (intercept / gamma_control / likelihood)
        transformed_model_config = self._convert_dict_to_prior()
        self.logger.debug("Transformed model_config keys: %s", list(transformed_model_config.keys()))

        # contribution targets: intercept prior mu tuned by the loop
        _imu = (self._target_state or {}).get("intercept_mu")
        _raw_int = (self.model_config.get("priors") or {}).get("intercept")
        if _imu is not None and isinstance(_raw_int, dict):
            transformed_model_config["intercept"] = self._parse_prior_recursive(dict(_raw_int, mu=float(_imu)))
            self.logger.info("intercept prior mu set to %.6f (contribution targets)", float(_imu))

        # decide which controls stay plain controls and which become Positive/Negative effects
        self._resolve_control_effects()

        # instantiate MMM (notebook cell 74)
        self.mmm = self.mmm_cls(
            model_config=transformed_model_config,
            sampler_config={"progressbar": sampler_cfg.pop("progressbar", True)},
            date_column=self.date_column,
            saturation=saturation_obj,
            adstock=adstock_obj,
            channel_columns=self.channel_columns,
            control_columns=self.model_control_columns,
            target_column=self.target_col,
            time_varying_media=self.time_varying_media,
            time_varying_intercept=self.time_varying_intercept,
            dims=(self.dim_column, ),
            scaling={
                "channel": {"method": "max", "dims": ()},
                "target": {"method": "max", "dims": ()},
            },
        )

        # ---- Positive / Negative control effects (decided by _resolve_control_effects) ----
        original_scale_vars = ["channel_contribution", "control_contribution", "intercept_contribution", "trend_effect_contribution"]
        for eff in self.applied_effects:
            col, prefix = eff["column"], eff["prefix"]
            raw_values = (
                self.full_df[[self.date_column, self.dim_column, col]]
                .rename(columns={self.date_column: "date"})
                .assign(date=lambda d: pd.to_datetime(d["date"]))
            )
            effect_cls = PositiveControlEffect if eff["sign"] == "positive" else NegativeControlEffect
            effect = effect_cls(prefix=prefix, column=col, raw_values=raw_values, sigma=float(eff["sigma"]))
            self.mmm.add_mu_effect(effect)
            original_scale_vars.append(f"{prefix}_effect_contribution")

        # ---- Linear trend (notebook cell 76) ----
        trend_cfg = model_cfg.get("linear_trend", {}) or {}
        linear_trend = LinearTrend(
            priors={
                "delta": Prior(
                    "Laplace",
                    mu=0,
                    b=Prior("HalfNormal", sigma=float(trend_cfg.get("delta_b_sigma", 0.2)), dims=self.dim_column),
                    dims=("changepoint", self.dim_column),
                ),
            },
            n_changepoints=int(trend_cfg.get("n_changepoints", 5)),
            include_intercept=False,
            dims=(self.dim_column),
        )

        linear_trend_effect = LinearTrendEffect(trend=linear_trend, prefix="trend")

        self.mmm.mu_effects.append(linear_trend_effect)

        # Build model structure (if API exposes build_model)
        if hasattr(self.mmm, "build_model"):
            self.mmm.build_model(X=self.X_train, y=self.y_train)

        # Add contribution variables if available (notebook cell 79)
        if hasattr(self.mmm, "add_original_scale_contribution_variable"):
            try:
                self.mmm.add_original_scale_contribution_variable(var=original_scale_vars)
            except Exception:
                self.logger.exception("add_original_scale_contribution_variable failed (continuing)")

    # -----------------------------------------------------------------------
    # Control effects: sign lookup -> audit -> auto-updated YAML section
    # -----------------------------------------------------------------------
    def _effect_prefix(self, column: str) -> str:
        spec = self.control_sign_lookup.get(column)
        if spec and spec.get("prefix"):
            return spec["prefix"]
        return self._slug(column)

    def _resolve_control_effects(self):
        """
        Decide, for THIS run, which columns get a control effect and which stay plain controls.

          * control_effects absent  -> legacy behaviour (positive_control_effects list, default none)
          * enabled: false          -> plain model, no effects
          * iteration 0 (BASE run)  -> NO effects at all; every lookup column enters as a plain control
          * iteration >= 1          -> columns in `positive` / `negative` become effects (removed from plain controls)
        """
        cfg = self.control_effects_cfg
        df_cols = set(self.full_df.columns) if self.full_df is not None else set()
        effects: List[Dict[str, Any]] = []
        model_controls = list(self.control_columns)

        if cfg is None:
            for e in self.positive_control_effects:
                effects.append({"column": e["column"], "prefix": e.get("prefix", e["column"]),
                                "sign": "positive", "sigma": float(e.get("sigma", 0.04))})
        elif cfg.get("enabled", True):
            iteration = int(cfg.get("iteration", 0) or 0)
            sigma_default = float(cfg.get("sigma", 0.04))
            sigma_by_col = cfg.get("sigma_by_column") or {}
            if iteration <= 0:
                self.logger.info("control_effects: iteration=0 -> BASE run, no control effect applied")
            else:
                seen = set()
                for sign in ("positive", "negative"):
                    for col in cfg.get(sign) or []:
                        if col in seen:
                            raise ValueError(f"control_effects: column '{col}' is listed as both positive and negative")
                        seen.add(col)
                        effects.append({"column": col, "prefix": self._effect_prefix(col), "sign": sign,
                                        "sigma": float(sigma_by_col.get(col, sigma_default))})

        # drop effects whose column is not in the data
        kept = []
        for e in effects:
            if e["column"] not in df_cols:
                self.logger.warning("control effect column '%s' not found in data; skipping", e["column"])
            else:
                kept.append(e)
        effects = kept

        # contribution targets: effect sigma multipliers tuned by the loop
        _eff_mult = (self._target_state or {}).get("effect_sigma_multiplier") or {}
        for e in effects:
            if e["column"] in _eff_mult:
                e["sigma"] = float(e["sigma"]) * float(_eff_mult[e["column"]])

        effect_cols = {e["column"] for e in effects}
        model_controls = [c for c in model_controls if c not in effect_cols]

        # lookup columns that are not effects enter the model as plain controls (so their contribution can be audited)
        if cfg is not None and cfg.get("enabled", True) and cfg.get("auto_add_lookup_columns", True):
            for col in self.control_sign_lookup:
                if col in df_cols and col not in model_controls and col not in effect_cols:
                    model_controls.append(col)
                    self.logger.info("control_effects: '%s' added as a plain control", col)

        self.applied_effects = effects
        self.model_control_columns = model_controls
        self.logger.info("control effects applied: %s", [(e["column"], e["sign"]) for e in effects])
        self.logger.info("plain controls (%d): %s", len(model_controls), model_controls)

    def _posterior_original_scale(self, var: str):
        posterior = self.mmm.idata.posterior
        if f"{var}_original_scale" in posterior:
            return posterior[f"{var}_original_scale"]
        if var in posterior:
            try:
                return posterior[var] * self.mmm.get_scales_as_xarray()["target_scale"]
            except Exception:
                return posterior[var]
        return None

    @staticmethod
    def _sign_of(x: Optional[float]) -> Optional[str]:
        if x is None or not np.isfinite(x):
            return None
        return "positive" if x > 0 else ("negative" if x < 0 else "zero")

    def evaluate_control_effects(self, commit_changes: bool = True) -> Optional[Dict[str, Any]]:
        """
        Compare the sign of every lookup column's contribution with control_effects.sign_lookup (YAML).

        Plain control, wrong sign  -> 'misaligned' : added to the positive/negative list (next iteration applies it)
        Plain control, right sign  -> 'aligned'    : stays a plain control
        Plain control, signs of contribution and coefficient disagree (decision_basis 'contribution')
                                   -> 'ambiguous'  : treated as 'misaligned' unless treat_ambiguous_as_misaligned
                                                     is false (then left unchanged and flagged)
        Column with an effect      -> 'enforced'   : sign is guaranteed by the prior; checked only as a sanity test
        Rewrites the control_effects section of the YAML (and sync_targets) when auto_update is on.
        commit_changes=False (last allowed iteration of the in-job loop): the lists written to the YAML stay equal to
        the effects actually applied in this fit, so the saved model and the YAML never disagree; the extra
        columns are only reported as pending_positive / pending_negative.
        """
        cfg = self.control_effects_cfg
        if cfg is None or not cfg.get("enabled", True):
            return None

        posterior = self.mmm.idata.posterior
        control_da = self._posterior_original_scale("control_contribution")
        gamma_da = posterior["gamma_control"] if "gamma_control" in posterior else None
        basis = cfg.get("decision_basis", "contribution")
        iteration = int(cfg.get("iteration", 0) or 0)
        applied = {e["column"]: e for e in self.applied_effects}

        rows = []
        for col, spec in self.control_sign_lookup.items():
            expected = spec["sign"]
            if col in applied:
                da = self._posterior_original_scale(f"{applied[col]['prefix']}_effect_contribution")
                source = "effect"
            elif col in self.model_control_columns and control_da is not None and "control" in control_da.dims:
                da = control_da.sel(control=col)
                source = "control"
            else:
                continue
            if da is None:
                continue

            other = [d for d in da.dims if d not in ("chain", "draw")]
            total = np.asarray(da.sum(dim=other).values).reshape(-1)       # one total per posterior draw
            contribution_mean = float(total.mean())
            prob_positive = float((total > 0).mean())
            coef_mean = None
            if source == "control" and gamma_da is not None and "control" in gamma_da.dims:
                coef_mean = float(gamma_da.sel(control=col).mean())

            sign_contrib = self._sign_of(contribution_mean)
            sign_coef = self._sign_of(coef_mean)
            observed = sign_coef if (basis == "coefficient" and sign_coef) else sign_contrib

            if source == "effect":
                status = "enforced" if observed == expected else "violated"
            elif observed == expected:
                status = "aligned"
            elif observed in (None, "zero"):
                status = "no_signal"
            elif (basis == "contribution" and sign_coef and sign_coef != sign_contrib
                  and not cfg.get("treat_ambiguous_as_misaligned", True)):
                status = "ambiguous"
            else:
                status = "misaligned"

            rows.append({
                "iteration": iteration, "column": col, "source": source, "expected": expected, "observed": observed,
                "status": status, "contribution_mean": contribution_mean, "prob_contribution_positive": prob_positive,
                "coefficient_mean": coef_mean,
            })
            lvl = self.logger.warning if status in ("misaligned", "ambiguous", "violated") else self.logger.info
            lvl("control check | %-60s expected=%s observed=%s -> %s", col, expected, observed, status)

        # start from what was applied this run (iteration 0: nothing was applied -> start empty)
        positive = [e["column"] for e in self.applied_effects if e["sign"] == "positive"]
        negative = [e["column"] for e in self.applied_effects if e["sign"] == "negative"]
        changed = False
        for r in rows:
            if r["status"] == "misaligned":
                target = positive if r["expected"] == "positive" else negative
                if r["column"] not in target:
                    target.append(r["column"])
                    changed = True
        converged = not any(r["status"] in ("misaligned", "ambiguous") for r in rows) and bool(rows)

        pending_positive, pending_negative = [], []
        if changed and not commit_changes:
            pending_positive, pending_negative = list(positive), list(negative)
            positive = [e["column"] for e in self.applied_effects if e["sign"] == "positive"]
            negative = [e["column"] for e in self.applied_effects if e["sign"] == "negative"]

        audit = pd.DataFrame(rows)
        out_dir = self._ensure_output_dir()
        audit_path = self._out_path(f"control_effects_audit_iter{iteration}.csv")
        audit.to_csv(audit_path, index=False)
        if self.experiment:
            try:
                self.experiment.log_file(audit_path, name="control_effects_audit")
            except Exception:
                self.logger.exception("Failed to log control_effects audit")

        new_cfg = dict(cfg)
        new_cfg.update({
            "iteration": iteration + 1, "positive": positive, "negative": negative, "converged": converged,
            "last_run_tag": self.run_tag,
            "last_audit": [{"column": r["column"], "expected": r["expected"], "observed": r["observed"], "status": r["status"]}
                           for r in rows],
        })
        summary = {"iteration_run": iteration, "next_iteration": iteration + 1, "positive": positive, "negative": negative,
                   "changed": changed, "converged": converged, "audit_path": audit_path, "yaml_updated": False,
                   "pending_positive": pending_positive, "pending_negative": pending_negative,
                   "statuses": {r["column"]: r["status"] for r in rows}}

        if cfg.get("auto_update", True):
            summary["yaml_updated"] = self._write_control_effects_yaml(new_cfg, out_dir)
        else:
            self.logger.info("control_effects.auto_update is false; YAML not modified")

        if converged:
            self.logger.info("control effects: every lookup column is aligned (iteration %d) -> converged", iteration)
        elif changed and commit_changes:
            self.logger.info("control effects for the NEXT iteration: positive=%s negative=%s", positive, negative)
        elif changed:
            self.logger.warning("control effects NOT yet aligned: pending positive=%s negative=%s (not applied to this model)",
                                pending_positive, pending_negative)
        return summary

    # ---- YAML round-trip (text based, so comments / layout of the rest of the file are untouched) ----
    @staticmethod
    def _yaml_indent(line: str) -> int:
        return len(line) - len(line.lstrip(" "))

    @staticmethod
    def _yaml_skip(line: str) -> bool:
        s = line.strip()
        return (not s) or s.startswith("#")

    def _yaml_block_end(self, lines: List[str], k: int, hi: int) -> int:
        n = self._yaml_indent(lines[k])
        j = k + 1
        while j < hi and (self._yaml_skip(lines[j]) or self._yaml_indent(lines[j]) > n):
            j += 1
        while j - 1 > k and self._yaml_skip(lines[j - 1]):     # trailing comments belong to what follows
            j -= 1
        return j

    def _yaml_locate(self, lines: List[str], path: List[str]):
        """(start, end, indent) of the block of the key at `path`, or None."""
        lo, hi, parent_indent, found = 0, len(lines), -1, None
        for key in path:
            child_indent = next((self._yaml_indent(lines[i]) for i in range(lo, hi) if not self._yaml_skip(lines[i])), None)
            if child_indent is None or child_indent <= parent_indent:
                return None
            pat = re.compile(r"^" + " " * child_indent + re.escape(key) + r"\s*:(\s|$)")
            k = next((i for i in range(lo, hi) if pat.match(lines[i])), None)
            if k is None:
                return None
            end = self._yaml_block_end(lines, k, hi)
            lo, hi, parent_indent, found = k + 1, end, child_indent, (k, end, child_indent)
        return found

    @staticmethod
    def _yaml_render(key: str, value: Any, indent: int) -> List[str]:
        pad = " " * indent
        if isinstance(value, (list, dict)) and value:
            dumped = yaml.safe_dump(value, default_flow_style=False, sort_keys=False, allow_unicode=True,
                                    width=10_000).rstrip("\n").split("\n")
            return [f"{pad}{key}:"] + [pad + "  " + ln for ln in dumped]
        if isinstance(value, (list, dict)):
            return [f"{pad}{key}: {'[]' if isinstance(value, list) else '{}'}"]
        scalar = yaml.safe_dump(value, allow_unicode=True, width=10_000).split("\n...")[0].strip()
        return [f"{pad}{key}: {scalar}"]

    def _yaml_set(self, lines: List[str], path: List[str], value: Any, insert_if_missing: bool = False) -> List[str]:
        found = self._yaml_locate(lines, path)
        if found is not None:
            k, end, indent = found
            return lines[:k] + self._yaml_render(path[-1], value, indent) + lines[end:]
        parent = self._yaml_locate(lines, path[:-1]) if len(path) > 1 else None
        if insert_if_missing and parent is not None:
            pk, pend, pindent = parent
            child_indent = next((self._yaml_indent(lines[i]) for i in range(pk + 1, pend) if not self._yaml_skip(lines[i])), pindent + 2)
            return lines[:pk + 1] + self._yaml_render(path[-1], value, child_indent) + lines[pk + 1:]
        raise KeyError("YAML path not found: " + ".".join(path))

    @staticmethod
    def _yaml_get(doc: Any, path: List[str]):
        for key in path:
            if not isinstance(doc, dict) or key not in doc:
                return None
            doc = doc[key]
        return doc

    def _write_control_effects_yaml(self, new_cfg: Dict[str, Any], out_dir: str) -> bool:
        """Rewrite process_training.config.control_effects (+ sync_targets) in the YAML. Returns True if written."""
        yaml_path = new_cfg.get("yaml_path")
        step_key = new_cfg.get("yaml_step_key", "process_training")
        sidecar = self._out_path("control_effects_update.yml")

        def _sidecar(reason: str) -> bool:
            with open(sidecar, "w", encoding="utf-8") as f:
                yaml.safe_dump({f"{step_key}.config.control_effects": new_cfg}, f, sort_keys=False, allow_unicode=True)
            self.logger.warning("YAML not updated (%s). Proposed section written to %s - paste it into the YAML.", reason, sidecar)
            return False

        if not yaml_path:
            return _sidecar("control_effects.yaml_path not set")
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                text = f.read()
            doc = yaml.safe_load(text)
            lines = text.split("\n")
            expected: List[Any] = []          # (path, value) pairs to verify after the edit

            main_path = [step_key, "config", "control_effects"]
            lines = self._yaml_set(lines, main_path, new_cfg, insert_if_missing=True)
            expected.append((main_path, new_cfg))

            positive, negative = new_cfg["positive"], new_cfg["negative"]
            for tgt in new_cfg.get("sync_targets") or []:
                path, kind = list(tgt["path"]), tgt.get("kind")
                try:
                    if kind == "positive_negative":
                        for name, value in (("positive", positive), ("negative", negative)):
                            lines = self._yaml_set(lines, path + [name], value)
                            expected.append((path + [name], value))
                    elif kind == "mu_effects":
                        managed = {spec["prefix"] for spec in self.control_sign_lookup.values()}
                        ours = [{"label": c, "prefix": self._effect_prefix(c)} for c in positive + negative]
                        managed |= {e["prefix"] for e in ours}
                        existing = self._yaml_get(doc, path) or []
                        merged = [e for e in existing if isinstance(e, dict) and e.get("prefix") not in managed] + ours
                        lines = self._yaml_set(lines, path, merged)
                        expected.append((path, merged))
                    else:
                        self.logger.warning("unknown sync target kind '%s' (skipped)", kind)
                except KeyError as e:
                    self.logger.warning("sync target skipped: %s", e)

            new_text = "\n".join(lines)
            new_doc = yaml.safe_load(new_text)
            for path, value in expected:
                got = self._yaml_get(new_doc, path)
                if got != value:
                    return _sidecar(f"verification failed for {'.'.join(path)}")

            tmp = yaml_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(new_text)
            os.replace(tmp, yaml_path)
            self.logger.info("Updated %s -> iteration=%s positive=%s negative=%s", yaml_path,
                             new_cfg["iteration"], positive, negative)
            return True
        except Exception as e:
            self.logger.exception("Failed to update YAML")
            return _sidecar(f"{type(e).__name__}: {e}")

    def _register_control_effect_serialization(self):
        """Needed so MMM.load() can rebuild the custom effects (their raw data is not stored in the .nc)."""
        try:
            from pymc_marketing.serialization import serialization
        except Exception:
            self.logger.warning("pymc_marketing.serialization not available; custom effects will not be registered")
            return
        df = self.full_df

        def make(cls):
            def _deserialize(data, context):
                raw = df[[self.date_column, self.dim_column, data["column"]]].rename(columns={self.date_column: "date"}).copy()
                raw["date"] = pd.to_datetime(raw["date"])
                return cls(prefix=data["prefix"], column=data["column"], raw_values=raw, sigma=float(data.get("sigma", 0.04)))
            return _deserialize

        for cls in (PositiveControlEffect, NegativeControlEffect):
            for module in {cls.__module__, "__main__"}:
                try:
                    serialization.register(f"{module}.{cls.__name__}", cls, deserializer=make(cls))
                except Exception as e:
                    self.logger.debug("could not register %s.%s (%s)", module, cls.__name__, e)

    def fix_dtypes(self):
        """Fix nullable integer dtypes"""
        self.logger.info("Fixing dtypes and dropping unwanted columns")
        def cast_nullable_int(df: pd.DataFrame) -> pd.DataFrame:
            for col in df.select_dtypes(include=["Int64", "Int32"]).columns:
                df[col] = df[col].astype("int64")
            return df

        if isinstance(self.X_train, pd.DataFrame):
            self.X_train = cast_nullable_int(self.X_train)
        if isinstance(self.X_test, pd.DataFrame):
            self.X_test = cast_nullable_int(self.X_test)
        if isinstance(self.test_df, pd.DataFrame):
            self.test_df = cast_nullable_int(self.test_df)

        if hasattr(self.y_train, "dtype") and str(getattr(self.y_train, "dtype")) in ["Int64", "Int32"]:
            self.y_train = self.y_train.astype("int64")
        if hasattr(self.y_test, "dtype") and str(getattr(self.y_test, "dtype")) in ["Int64", "Int32"]:
            self.y_test = self.y_test.astype("int64")

        # # drop week_start if present
        # for attr in ("X_train", "X_test", "test_df"):
        #     df = getattr(self, attr, None)
        #     if isinstance(df, pd.DataFrame) and "week_start" in df.columns:
        #         df.drop(columns=["week_start"], inplace=True, errors="ignore")
        #         setattr(self, attr, df)

    def _configure_sampler(self):
        # Try to set sampler backend name if nutpie is present
        try:
            import nutpie  # type: ignore
            self.sampler_config["nuts_sampler"] = "nutpie"
        except Exception:
            self.sampler_config["nuts_sampler"] = "pymc"

        # Sampler defaults taken from the notebook (cell 83); override via sampler_config
        self.sampler_config.setdefault("chains", 4)
        self.sampler_config.setdefault("draws", 2_000)
        self.sampler_config.setdefault("target_accept", 0.85)
        self.sampler_config.setdefault("progressbar", False)

    def _fit_model(self):
        """Fit only (no posterior predictive, no saving). Re-seeds so every fit is reproducible on its own."""
        if not hasattr(self.mmm, "fit"):
            raise RuntimeError("MMM instance does not provide fit(X, y)")
        self.rng = np.random.default_rng(seed=self.random_seed)
        self.idata = self.mmm.fit(X=self.X_train, y=self.y_train, random_seed=self.rng, **(self.sampler_config or {}))

    def train(self, already_fitted: bool = False) -> Dict[str, Any]:
        """Fit the MMM model, save artifacts, and optionally upload to S3.

        already_fitted=True: the model was fitted (and its control effects audited) by the in-job control-effect loop;
        only the posterior predictive, saving, plots and upload are done here.
        """
        self.logger.info("Starting model training/fitting")
        self._configure_sampler()

        temp_dir = self._ensure_output_dir()
        model_local_path = self._out_path("model.nc")                  # e.g. model_20261211_175300.nc
        latest_model_path = os.path.join(temp_dir, "model.nc")         # untagged "latest" copy
        saved_files: List[str] = []

        # Fit model if not loading
        if not self.load_model:
            if not already_fitted:
                self._fit_model()

            # In-sample posterior predictive, stored on idata (notebook cell 83)
            self.mmm.sample_posterior_predictive(
                X=self.X_train,
                extend_idata=True,
                combined=True,
                random_seed=self.rng,
            )

            # Save model to local path
            if hasattr(self.mmm, "save"):
                self.mmm.save(model_local_path)
                data_files = {
                    "X_train.parquet": self.X_train,
                    "X_test.parquet": self.X_test,
                    "y_test.parquet": self.y_test.to_frame(name=self.target_col),
                    "y_train.parquet": self.y_train.to_frame(name=self.target_col),
                }
                for name, frame in data_files.items():
                    frame.to_parquet(self._out_path(name))
                saved_files = [model_local_path] + [self._out_path(n) for n in data_files]
            else:
                # fallback: try pickle
                import pickle
                with open(model_local_path, "wb") as f:
                    pickle.dump(self.mmm, f)
                saved_files = [model_local_path]

            if self.also_save_latest:
                import shutil
                for tagged_path in saved_files:
                    untagged = tagged_path.replace(f"_{self.run_tag}", "")
                    shutil.copy(tagged_path, untagged)
                self.logger.info("untagged 'latest' copies written: %s",
                                 [os.path.basename(p.replace(f"_{self.run_tag}", "")) for p in saved_files])
        else:
            # load existing model
            self._register_control_effect_serialization()
            input_path = self.model_input_path or latest_model_path
            if hasattr(self.mmm_cls, "load"):
                self.mmm = self.mmm_cls.load(input_path)
            else:
                import pickle
                with open(input_path, "rb") as f:
                    self.mmm = pickle.load(f)
            self.idata = getattr(self.mmm, "idata", None)

        # Divergences (notebook cell 84)
        divergences = None
        try:
            divergences = int(self.mmm.idata.sample_stats.diverging.sum().item())
        except Exception:
            divergences = None

        # Parameter summary + r_hat (notebook cells 85-87)
        summary_path, max_r_hat = None, None
        try:
            summary_vars = [
                "adstock_alpha", "delta", "delta_b", "gamma_control", "intercept_contribution",
                "saturation_beta", "saturation_lam", "y_sigma",
            ]
            summary_vars = [v for v in summary_vars if v in self.mmm.idata.posterior.data_vars]
            summary = az.summary(self.mmm.idata, var_names=summary_vars)
            summary_path = self._out_path("model_summary.csv")
            summary.to_csv(summary_path)
            max_r_hat = float(summary["r_hat"].max())
        except Exception:
            self.logger.exception("Failed to compute az.summary (continuing)")

        # Control-effect audit: lookup vs contributions -> update the YAML for the next iteration
        control_effects_summary = None
        if already_fitted:
            control_effects_summary = getattr(self, "_loop_result", None)     # audited inside the loop
        elif not self.load_model:
            try:
                control_effects_summary = self.evaluate_control_effects()
            except Exception:
                self.logger.exception("Control-effect evaluation failed (the trained model is kept)")
        else:
            self.logger.info("load_model=True -> control-effect evaluation skipped")

        # Final priors: converged control-effect iterations -> store the priors used in the JSON (`final_priors`)
        final_priors_info = None
        if not self.load_model:
            try:
                final_priors_info = self.finalize_priors({"diverging": divergences, "max_r_hat": max_r_hat}, control_effects_summary)
            except Exception:
                self.logger.exception("Finalizing priors failed (the trained model is kept)")

        # Log artifacts via experiment if provided
        if self.experiment:
            try:
                if os.path.exists(model_local_path):
                    self.experiment.log_file(model_local_path, name="model")
                if divergences is not None:
                    self.experiment.log_metric("diverging", divergences)
                if max_r_hat is not None:
                    self.experiment.log_metric("max_r_hat", max_r_hat)
                if summary_path and os.path.exists(summary_path):
                    self.experiment.log_file(summary_path, name="model_summary")
            except Exception:
                self.logger.exception("Failed to log artifacts to experiment (continuing)")

        # create saturation plot if available
        try:
            if hasattr(self.mmm, "plot") and hasattr(self.mmm.plot, "saturation_curves_scatter"):
                fig, _ = self.mmm.plot.saturation_curves_scatter(width_per_col=8, height_per_row=4, original_scale=True)
                sat_path = self._out_path("saturation_curves.png")
                fig.savefig(sat_path, dpi=300, bbox_inches="tight")
                plt.close(fig)
                if self.experiment:
                    try:
                        self.experiment.log_file(sat_path, name="saturation_curves")
                    except Exception:
                        self.logger.exception("Failed to log saturation plot")
        except Exception:
            self.logger.exception("Failed to render saturation curves (continuing)")

        # arviz trace plot if available
        # try:
        #     if az is not None and hasattr(self, "idata") and self.idata is not None:
        #         az.plot_trace(data=self.idata, compact=True, backend_kwargs={"figsize": (15, 15), "layout": "constrained"})
        #         fig = plt.gcf()
        #         fig.suptitle("Model Trace", fontsize=16, fontweight="bold", y=1.03)
        #         trace_path = self._out_path("model_trace.png")
        #         fig.savefig(trace_path, dpi=300, bbox_inches="tight")
        #         plt.close(fig)
        #         if self.experiment:
        #             try:
        #                 self.experiment.log_file(trace_path, name="model_trace")
        #             except Exception:
        #                 self.logger.exception("Failed to log trace plot")
        # except Exception:
        #     self.logger.exception("Failed to create arviz trace (continuing)")

        artifacts = {"run_tag": self.run_tag, "model_local_path": model_local_path, "diverging": divergences,
                     "summary_path": summary_path, "max_r_hat": max_r_hat,
                     "control_effects": control_effects_summary,
                     "final_priors": final_priors_info}
        return artifacts

    # ---------------------------------------------------------------------
    # Contribution targets: template of % shares -> audit -> prior adjustment
    # ---------------------------------------------------------------------
    def _contribution_shares(self) -> Dict[str, Any]:
        """% of the target (sum of y over the training window, all brands) per item and per group."""
        y_total = float(np.asarray(self.y_train, dtype=float).sum())
        if not np.isfinite(y_total) or y_total == 0:
            raise ValueError("sum of y_train is zero/invalid; cannot compute contribution shares")
        n_dates = len(self.mmm.model.coords["date"])

        def pct(var, **sel):
            da = self._posterior_original_scale(var)
            if da is None:
                return None
            if sel:
                da = da.sel(**sel)
            da = da.mean(dim=[d for d in ("chain", "draw") if d in da.dims])
            total = float(da.sum())
            if "date" not in da.dims:  # e.g. a static intercept: one value per brand, every week
                total *= n_dates
            return 100.0 * total / y_total

        items: Dict[str, Optional[float]] = {}
        for ch in self.channel_columns:
            items[ch] = pct("channel_contribution", channel=ch)
        ctrl = self._posterior_original_scale("control_contribution")
        if ctrl is not None and "control" in ctrl.dims:
            for c in ctrl.coords["control"].values:
                items[str(c)] = pct("control_contribution", control=c)
        for e in self.applied_effects:
            items[e["column"]] = pct(f"{e['prefix']}_effect_contribution")
        items["intercept"] = pct("intercept_contribution")
        items["trend"] = pct("trend_effect_contribution")
        items = {k: v for k, v in items.items() if v is not None}

        marketing = sum(items.get(c, 0.0) for c in self.channel_columns)
        base = sum(v for k, v in items.items() if k not in self.channel_columns)
        return {"items": items, "groups": {"marketing": marketing, "base": base, "total": marketing + base}}

    def evaluate_contribution_targets(self, commit_changes: bool = True) -> Optional[Dict[str, Any]]:
        """
        Compare each item's / group's contribution share with the contribution_targets template.

        Out-of-range items with action 'adjust' get their prior moved for the next fit
        (proportional to target-mid / current share, damped, capped by max_step):
          * a channel                                  -> its saturation beta sigma (multiplier)
          * group 'marketing' (or 'base')              -> all channel sigmas together
          * 'intercept'                                -> intercept prior mu
          * a column modelled as Positive/NegativeControlEffect -> that effect's sigma
        Plain controls, 'trend' and action 'report' items are only checked.
        A share with the wrong sign is left to control_effects (scaling cannot flip a sign).
        commit_changes=False (last allowed fit): nothing is applied; adjustments are reported as pending.
        """
        cfg = self.contribution_targets_cfg
        if not cfg or not cfg.get("enabled", True):
            return None
        tol = float(cfg.get("tolerance_pp", 0.0))
        damping = float(cfg.get("damping", 0.7))
        max_step = max(1.0, float(cfg.get("max_step", 3.0)))
        self._target_iter += 1

        shares = self._contribution_shares()

        def clip(f):
            return float(np.clip(f, 1.0 / max_step, max_step))

        def factor(value, lo, hi):
            mid = (lo + hi) / 2.0
            if value is None:
                return None
            if abs(value) <= 1e-9:
                return max_step
            if mid * value < 0:
                return None  # wrong sign: scaling cannot fix it
            return clip((max(abs(mid), 1e-6) / abs(value)) ** damping)

        rows: List[Dict[str, Any]] = []
        for kind, specs, pool in (("group", cfg.get("groups") or {}, shares["groups"]),
                                  ("item", cfg.get("items") or {}, shares["items"])):
            for name, spec in specs.items():
                lo, hi = float(spec["min"]), float(spec["max"])
                value = pool.get(name)
                if value is None:
                    status = "missing"
                elif value < lo - tol:
                    status = "low"
                elif value > hi + tol:
                    status = "high"
                else:
                    status = "ok"
                rows.append({"iteration": self._target_iter, "kind": kind, "name": name,
                             "share_pct": value, "min": lo, "max": hi, "status": status,
                             "action": str(spec.get("action", "report")).lower(), "factor": None})

        effect_cols = {e["column"] for e in self.applied_effects}
        state = self._target_state
        ch_f: Dict[str, float] = {}
        new_mu = state.get("intercept_mu")
        new_eff = dict(state.get("effect_sigma_multiplier") or {})
        notes: List[str] = []

        for r in rows:
            if r["kind"] != "item" or r["action"] != "adjust" or r["status"] not in ("low", "high"):
                continue
            name = r["name"]
            f = factor(r["share_pct"], r["min"], r["max"])
            if f is None:
                notes.append(f"{name}: share has the wrong sign; left to control_effects")
                continue
            if name in self.channel_columns:
                if not self._last_prior_sigma:
                    notes.append(f"{name}: no entropy beta prior in use; channel not adjustable")
                    continue
                ch_f[name] = f
            elif name == "intercept":
                base_mu = new_mu
                if base_mu is None:
                    base_mu = ((self.model_config.get("priors") or {}).get("intercept") or {}).get("mu")
                if base_mu is None:
                    notes.append("intercept: no mu in model_config.priors.intercept; not adjusted")
                    continue
                new_mu = float(base_mu) * f
            elif name in effect_cols:
                new_eff[name] = float(new_eff.get(name, 1.0)) * f
            else:
                notes.append(f"{name}: plain control / trend cannot be tuned (make it an effect, or use action: report)")
                continue
            r["factor"] = f

        # group targets move ALL channels together, on top of the per-channel factors
        grp = {r["name"]: r for r in rows if r["kind"] == "group"}
        g_row, mid = None, None
        if (grp.get("marketing") or {}).get("action") == "adjust" and grp["marketing"]["status"] in ("low", "high"):
            g_row = grp["marketing"]
            mid = (g_row["min"] + g_row["max"]) / 2.0
        elif (grp.get("base") or {}).get("action") == "adjust" and grp["base"]["status"] in ("low", "high"):
            g_row = grp["base"]
            mid = shares["groups"]["marketing"] + (g_row["share_pct"] - (g_row["min"] + g_row["max"]) / 2.0)
        if g_row is not None:
            if not self._last_prior_sigma:
                notes.append(f"group {g_row['name']}: no entropy beta prior in use; channels not adjustable")
            else:
                predicted = sum(shares["items"].get(c, 0.0) * ch_f.get(c, 1.0) for c in self.channel_columns)
                g = max_step if predicted <= 1e-9 else clip((max(mid, 1e-6) / predicted) ** damping)
                for c in self.channel_columns:
                    ch_f[c] = ch_f.get(c, 1.0) * g
                g_row["factor"] = g

        new_mult = dict(state.get("channel_multiplier") or {})
        for c, f in ch_f.items():
            new_mult[c] = float(new_mult.get(c, 1.0)) * f
        new_state = {"channel_multiplier": new_mult, "intercept_mu": new_mu, "effect_sigma_multiplier": new_eff}
        changed = new_state != state
        converged = bool(rows) and all(r["status"] == "ok" for r in rows)

        for note in notes:
            self.logger.warning("contribution targets | %s", note)
        for r in rows:
            lvl = self.logger.info if r["status"] == "ok" else self.logger.warning
            lvl("target check | %-55s share=%s range=[%s, %s] -> %s%s", r["name"],
                "n/a" if r["share_pct"] is None else f"{r['share_pct']:.2f}%", r["min"], r["max"], r["status"],
                "" if r["factor"] is None else f" (x{r['factor']:.3f})")

        audit_path = self._out_path(f"contribution_targets_audit_iter{self._target_iter}.csv")
        pd.DataFrame(rows).to_csv(audit_path, index=False)
        if self.experiment:
            try:
                self.experiment.log_file(audit_path, name="contribution_targets_audit")
            except Exception:
                self.logger.exception("Failed to log contribution targets audit")

        yaml_updated = False
        if changed and commit_changes:
            self._target_state = new_state
            yaml_updated = self._write_target_state_yaml(new_state)
        return {"iteration": self._target_iter, "converged": converged, "changed": changed,
                "applied": bool(changed and commit_changes), "yaml_updated": yaml_updated,
                "shares": shares, "statuses": {r["name"]: r["status"] for r in rows},
                "state": self._target_state,
                "pending_state": new_state if (changed and not commit_changes) else None,
                "audit_path": audit_path}

    def _write_target_state_yaml(self, state: Dict[str, Any]) -> bool:
        """Persist contribution_targets.state in the YAML (text edit; the rest of the file is untouched)."""
        ce = self.control_effects_cfg or {}
        tg = self.contribution_targets_cfg or {}
        yaml_path = tg.get("yaml_path") or ce.get("yaml_path")
        step_key = tg.get("yaml_step_key") or ce.get("yaml_step_key", "process_training")
        clean = {
            "channel_multiplier": {k: round(float(v), 6) for k, v in state["channel_multiplier"].items()},
            "intercept_mu": None if state["intercept_mu"] is None else round(float(state["intercept_mu"]), 6),
            "effect_sigma_multiplier": {k: round(float(v), 6) for k, v in state["effect_sigma_multiplier"].items()},
            "run_tag": self.run_tag,
        }
        path = [step_key, "config", "contribution_targets", "state"]
        try:
            if not yaml_path:
                raise FileNotFoundError("yaml_path not set")
            with open(yaml_path, "r", encoding="utf-8") as f:
                lines = f.read().split("\n")
            lines = self._yaml_set(lines, path, clean, insert_if_missing=True)
            new_text = "\n".join(lines)
            if self._yaml_get(yaml.safe_load(new_text), path) != clean:
                raise ValueError("verification failed for " + ".".join(path))
            tmp = yaml_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(new_text)
            os.replace(tmp, yaml_path)
            self.logger.info("contribution_targets.state written to %s: %s", yaml_path, clean)
            return True
        except Exception as e:
            sidecar = self._out_path("contribution_targets_state.yml")
            with open(sidecar, "w", encoding="utf-8") as f:
                yaml.safe_dump({".".join(path): clean}, f, sort_keys=False, allow_unicode=True)
            self.logger.warning("YAML not updated (%s: %s). State written to %s - paste it into the YAML.",
                                type(e).__name__, e, sidecar)
            return False

    # ---------------------
    # PipelineStep.run
    # ---------------------
    def _run_control_effect_loop(self) -> Dict[str, Any]:
        """
        Fully automatic iterations inside ONE job:

            fit -> audit control signs (control_effects) + contribution shares (contribution_targets)
                -> adjust effects / priors, rewrite YAML -> refit ...

        Stops when every check passes ('converged'), nothing more can be changed automatically
        ('stalled'), or max_iterations is reached. With contribution_targets.fast_loop set, loop fits
        use those lighter sampler settings and the final model is refitted once with the full
        sampler_config. Only the final fit goes through train(already_fitted=True).
        """
        ce = self.control_effects_cfg
        ce_on = bool(ce and ce.get("enabled", True))
        tg = self.contribution_targets_cfg
        tg_on = bool(tg and tg.get("enabled", True))
        max_iter = max(1, int((ce if ce_on else (tg or {})).get("max_iterations", 4)))
        fast = dict((tg or {}).get("fast_loop") or {}) if tg_on else {}
        history: List[Dict[str, Any]] = []
        stop_reason = "max_iterations"
        summary: Dict[str, Any] = {}
        tsummary: Dict[str, Any] = {}

        for n in range(max_iter):
            is_last = (n == max_iter - 1)
            self.logger.info("===== loop iteration %d/%d (control_effects iteration=%s) =====",
                             n + 1, max_iter, (ce or {}).get("iteration", 0))
            self.build_model()
            self.fix_dtypes()
            self._configure_sampler()
            full_sampler = dict(self.sampler_config)
            if fast:
                self.sampler_config.update(fast)
            try:
                self._fit_model()
            finally:
                self.sampler_config = full_sampler

            summary = (self.evaluate_control_effects(commit_changes=not is_last) or {}) if ce_on else {}
            tsummary = (self.evaluate_contribution_targets(commit_changes=not is_last) or {}) if tg_on else {}
            ce_ok = bool(summary.get("converged")) if ce_on else True
            tg_ok = bool(tsummary.get("converged")) if tg_on else True
            changed = bool(summary.get("changed")) or bool(tsummary.get("changed"))

            history.append({
                "loop_step": n + 1, "iteration": summary.get("iteration_run"),
                "positive": list(summary.get("positive", [])), "negative": list(summary.get("negative", [])),
                "control_effects_converged": ce_ok, "targets_converged": tg_ok,
                "statuses": {**summary.get("statuses", {}),
                             **{f"target {k}": v for k, v in tsummary.get("statuses", {}).items()}},
            })

            if ce_ok and tg_ok:
                stop_reason = "converged"
                break
            if not changed:
                stop_reason = "stalled"
                self.logger.warning(
                    "loop stalled - nothing left to fix automatically. control effects: %s | targets: %s",
                    {c: s for c, s in summary.get("statuses", {}).items() if s not in ("aligned", "enforced")},
                    {k: s for k, s in tsummary.get("statuses", {}).items() if s != "ok"})
                break
            if is_last:
                self.logger.warning(
                    "loop hit max_iterations=%d; pending (not applied): positive=%s negative=%s targets=%s",
                    max_iter, summary.get("pending_positive"), summary.get("pending_negative"),
                    tsummary.get("pending_state"))
                break

            # carry the new state into the next fit and free the previous model
            if ce_on:
                ce["iteration"] = summary["next_iteration"]
                ce["positive"] = list(summary["positive"])
                ce["negative"] = list(summary["negative"])
            self.mmm, self.idata = None, None
            gc.collect()

        if fast:
            self.logger.info("refitting the final model with the full sampler_config")
            self.mmm, self.idata = None, None
            gc.collect()
            self.build_model()
            self.fix_dtypes()
            self._configure_sampler()
            self._fit_model()

        self.logger.info("loop finished: %s after %d fit(s)", stop_reason, len(history))
        self._loop_result = dict(summary, converged=(stop_reason == "converged"), stop_reason=stop_reason,
                                 fits_run=len(history), history=history, contribution_targets=tsummary)
        try:
            pd.DataFrame([{
                "loop_step": h["loop_step"], "iteration": h["iteration"],
                "positive": "|".join(h["positive"]), "negative": "|".join(h["negative"]),
                "control_effects_converged": h["control_effects_converged"],
                "targets_converged": h["targets_converged"],
                **{f"status: {c}": s for c, s in h["statuses"].items()},
            } for h in history]).to_csv(self._out_path("control_effects_history.csv"),
                                        index=False)
        except Exception:
            self.logger.exception("could not write control_effects_history.csv")
        return self._loop_result

    def _export_config_files(self) -> None:
        """Copy the rewritten YAML + priors JSON into output_local_dir so the job uploads them."""
        import shutil
        sat_cfg = (self.model_config or {}).get("saturation", {}) or {}
        tg = self.contribution_targets_cfg or {}
        for p in ((self.control_effects_cfg or {}).get("yaml_path") or tg.get("yaml_path"),
                  sat_cfg.get("entropy_prior_source")):
            if p and os.path.exists(p):
                dst = self._out_path(os.path.basename(p))      # e.g. apac-x_Australia_20261211_175300.yml
                shutil.copy(p, dst)
                self.logger.info("Copied %s to %s", p, dst)

    def _write_run_manifest(self, artifacts: Dict[str, Any]) -> str:
        """run_manifest_<run_tag>.json: what this run produced, to identify / compare versions."""
        out = self._ensure_output_dir()
        loop = artifacts.get("control_effects") or {}
        manifest = {
            "run_tag": self.run_tag,
            "created_at": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
            "files": sorted(f for f in os.listdir(out) if self.run_tag in f),
            "model_local_path": artifacts.get("model_local_path"),
            "diverging": artifacts.get("diverging"),
            "max_r_hat": artifacts.get("max_r_hat"),
            "loop": {k: loop.get(k) for k in ("stop_reason", "fits_run", "converged", "positive", "negative")},
            "contribution_targets": (loop.get("contribution_targets") or {}).get("statuses"),
            "target_state": self._target_state,
            "final_priors": artifacts.get("final_priors"),
        }
        path = self._out_path("run_manifest.json")
        manifest["files"] = sorted(set(manifest["files"]) | {os.path.basename(path)})
        with open(path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, default=str)
        self.logger.info("run manifest written to %s", path)
        return path

    def run(self) -> StepResult:
        try:
            # If config supplies an in-memory df, accept it
            if isinstance(self.config.get("data_df"), pd.DataFrame):
                self.data_df = self.config.get("data_df")

            # Run the pipeline sequence
            self.load_and_split()

            cfg = self.control_effects_cfg
            tg = self.contribution_targets_cfg
            ce_loop = bool(cfg and cfg.get("enabled", True) and cfg.get("auto_iterate", False))
            tg_loop = bool(tg and tg.get("enabled", True))
            if (ce_loop or tg_loop) and not self.load_model:
                # fully automatic: fit -> audit (signs + contribution targets) -> update YAML -> refit ... until aligned (or capped)
                self._run_control_effect_loop()
                artifacts = self.train(already_fitted=True)
            else:
                self.build_model()
                self.fix_dtypes()
                artifacts = self.train()

            self._export_config_files()
            artifacts["manifest_path"] = self._write_run_manifest(artifacts)
            return StepResult(success=True, artifacts=artifacts)
        except Exception as exc:
            self.logger.exception("TrainerStep failed: %s", exc)
            raise
