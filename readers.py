import logging
from typing import Any, Dict

import pandas as pd
import s3fs
import awswrangler as wr
import boto3

from core.utils import Utils

logger = logging.getLogger(__name__)


def delete_s3_prefix(bucket, prefix):
    s3 = boto3.client('s3')
    paginator = s3.get_paginator('list_objects_v2')
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        if 'Contents' in page:
            objects_to_delete = [{'Key': obj['Key']} for obj in page['Contents']]
            s3.delete_objects(Bucket=bucket, Delete={'Objects': objects_to_delete})


class SQLReader:
    """
    Runs a SQL file on Redshift Serverless and returns the result as a DataFrame.

    The query is UNLOADed to S3 as parquet through the Redshift Data API (boto3) and read back with awswrangler.
    No user name / password anywhere: the Data API call is authenticated with the processing job's IAM role
    (optionally as the database user stored in an AWS Secrets Manager secret, `redshift['secret_arn']`).

    redshift: {workgroup_name, database, unload_role_arn (optional: 'default' = the namespace's default IAM role),
               secret_arn (optional), region_name (optional)} - all passed in by the processing job.
    s3_unload_path: S3 prefix used ONLY for this unload; everything under it is deleted before each run.
    """

    def __init__(self, sql_path: str, s3_unload_path: str, redshift: Dict[str, Any], **kwargs):
        if not s3_unload_path:
            raise ValueError("s3_unload_path is required (passed by the processing job as S3_UNLOAD_PATH)")
        if not redshift:
            raise ValueError("redshift settings are required (passed by the processing job: REDSHIFT_WORKGROUP, REDSHIFT_DATABASE ...)")
        self.kwargs = kwargs
        self.sql_path = sql_path
        # Ensure prefix ends with '/'
        self.s3_unload_path = s3_unload_path if s3_unload_path.endswith("/") else s3_unload_path + "/"
        self.redshift = dict(redshift)
        Utils.mandatory_args_check_helper(["workgroup_name", "database"], self.redshift)
        self.iam_role = self.redshift.get("unload_role_arn") or "default"

        # s3fs for reading SQL file if needed
        self.fs = s3fs.S3FileSystem()

    def _read_sql_file(self) -> str:
        """Read SQL from local or S3 path."""
        path = self.sql_path
        if path.lower().startswith("s3://"):
            # Read from S3
            with self.fs.open(path, mode="r") as f:
                sql = f.read()
        else:
            # Local file
            with open(path, "r") as f:
                sql = f.read()
        return sql

    def _unload_sql(self, sql: str) -> str:
        inner = sql.strip().rstrip(";").replace("'", "''")          # quote the query for UNLOAD ('...')
        role = "default" if self.iam_role == "default" else f"'{self.iam_role}'"
        return f"UNLOAD ('{inner}') TO '{self.s3_unload_path}' IAM_ROLE {role} FORMAT AS PARQUET ALLOWOVERWRITE"

    def read(self) -> pd.DataFrame:

        sql = self._read_sql_file().strip()
        if not sql:
            raise ValueError(f"SQL file {self.sql_path} is empty")

        bucket = self.s3_unload_path.replace("s3://", "").split("/")[0]
        prefix = "/".join(self.s3_unload_path.replace("s3://", "").split("/")[1:]).rstrip("/") + "/"
        if prefix == "/":
            raise ValueError("s3_unload_path must be a prefix inside the bucket, not the bucket root")

        delete_s3_prefix(bucket, prefix)

        try:
            Utils.execute_redshift(self.redshift, self._unload_sql(sql))
            df = wr.s3.read_parquet(path=self.s3_unload_path)
        except Exception as e:
            raise RuntimeError(f"Failed to UNLOAD Redshift query to S3: {e}")

        logger.info("Unloaded %d rows x %d columns from Redshift", df.shape[0], df.shape[1])
        return df


class ExcelReader:
    def __init__(self, path, **kwargs):
        self.path = path
        self.kwargs = kwargs
        self.kwargs.pop('sql_creds', None)
        self.kwargs.pop('redshift', None)

    def read(self):
        return pd.read_excel(self.path, **self.kwargs)


class ParquetReader:
    def __init__(self, path, **kwargs):
        self.path = path
        self.kwargs = kwargs
        self.kwargs.pop('sql_creds', None)
        self.kwargs.pop('redshift', None)

    def read(self):
        return pd.read_parquet(self.path, **self.kwargs)


class CSVReader:
    def __init__(self, path, **kwargs):
        self.path = path
        self.kwargs = kwargs
        self.kwargs.pop('sql_creds', None)
        self.kwargs.pop('redshift', None)

    def read(self):
        return pd.read_csv(self.path, **self.kwargs) if isinstance(self.path, str) else pd.concat([pd.read_csv(p) for p in self.path], axis=0)


class WorkBookReader:
    def __init__(self, path, **kwargs):
        self.path = path
        self.kwargs = kwargs

    def read(self):
        return pd.ExcelFile(self.path)


class S3FilesReader:
    def __init__(self, path, **kwargs):
        self.path = path
        self.kwargs = kwargs
        self.fs = s3fs.S3FileSystem()

    def read(self):
        csv_files = self.fs.glob(self.path + "*.csv")
        df_list = []

        for fpath in csv_files:
            df = pd.read_csv(f's3://{fpath}')
            df_list.append(df)

        return df_list  # Or pd.concat(df_list) if desired


# add CsvReader, ApiReader, etc.
READER_MAP = {
    "excel": ExcelReader,
    "csv": CSVReader,
    'workbook': WorkBookReader,
    "s3files": S3FilesReader,
    "sql": SQLReader,
    "parquet": ParquetReader
}
