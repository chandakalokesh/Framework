import time
import logging
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import boto3

logger = logging.getLogger(__name__)


class Utils:

    @staticmethod
    def mandatory_args_check_helper(expected_args_keys, given_args_dict):
        # mark each arg as true/false i.e. true if None, false otherwise
        does_not_exist_args = [given_args_dict.get(arg) is None for arg in expected_args_keys]
        # raise exception if any argument is None, print out which ones not given
        if sum(does_not_exist_args) > 0:
            raise Exception(f"Missing mandatory args: \n {np.array(expected_args_keys)[does_not_exist_args]}")

    @staticmethod
    def get_class(module_class_name):
        parts = module_class_name.split('.')
        module = ".".join(parts[:-1])
        module_class = __import__(module)
        for comp in parts[1:]:
            module_class = getattr(module_class, comp)
        return module_class

    @staticmethod
    def read_json_config(filepath):
        import json
        try:
            with open(filepath) as file_open:
                return json.load(file_open)
        except Exception as e:
            logging.info(f"Skipping {filepath} because of exception:\n {e}")
            return None

    @staticmethod
    def substitute_placeholders(obj: Any, values: Dict[str, Optional[str]]) -> Any:
        """
        Replace "{input_dir}", "{output_dir}", "{run_tag}" ... inside every string of a config (dict / list / str).
        The values come from the processing job (arguments / environment), so the YAML never holds container paths.
        Only the given placeholder names are replaced; any other braces are left untouched, and so is a placeholder
        whose value this job did not provide (other steps' sections) - check the step's own section with
        unresolved_placeholders().
        """
        if isinstance(obj, dict):
            return {k: Utils.substitute_placeholders(v, values) for k, v in obj.items()}
        if isinstance(obj, list):
            return [Utils.substitute_placeholders(v, values) for v in obj]
        if isinstance(obj, str):
            out = obj
            for name, value in values.items():
                token = "{" + name + "}"
                if token in out and value is not None:
                    out = out.replace(token, str(value).rstrip("/") if name.endswith("_dir") else str(value))
            return out
        return obj

    @staticmethod
    def unresolved_placeholders(obj: Any, names, path: str = "") -> List[str]:
        """'key.path: value' for every string that still contains one of the {names} placeholders."""
        found: List[str] = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                found += Utils.unresolved_placeholders(v, names, f"{path}.{k}" if path else str(k))
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                found += Utils.unresolved_placeholders(v, names, f"{path}[{i}]")
        elif isinstance(obj, str) and any("{" + n + "}" in obj for n in names):
            found.append(f"{path}: {obj}")
        return found

    @staticmethod
    def schema_string(df):
        redshift_schema = []
        for field_name, field_type in df.dtypes.items():
            redshift_type = Utils.map_pandas_dtype_to_redshift(field_type, df[field_name])
            redshift_schema.append(f"{field_name} {redshift_type}")
        return ','.join(redshift_schema)

    @staticmethod
    def map_pandas_dtype_to_redshift(pd_dtype, col):
        redshift_type = ''
        if 'int' in str(pd_dtype):
            redshift_type = 'BIGINT'
        elif 'float' in str(pd_dtype):
            redshift_type = 'DOUBLE PRECISION'
        elif pd_dtype == 'object':
            len_max = col.str.len().max()
            redshift_type = 'TEXT' if len_max > 255 else f"VARCHAR({len_max})"
        else:
            raise Exception(f"Unsupported Pandas data type: {pd_dtype}")
        return redshift_type

    @staticmethod
    def execute_redshift(db_params: Dict[str, Any], sql_statement: str,
                         call_back: Optional[Callable[[List[Dict[str, Any]]], Any]] = None,
                         commit_after_execute: bool = False,
                         poll_seconds: float = 2.0, timeout_seconds: int = 3600):
        """
        Run one SQL statement on Redshift Serverless through the Redshift Data API (boto3).

        No user name / password: the call is authenticated with the processing job's IAM role. If the statement must
        run as a specific database user, put that user's credentials in AWS Secrets Manager and pass its ARN as
        db_params['secret_arn'] - the secret is read by AWS, never by this code.

        sql_statement: one statement (str), or a list of statements run together in one transaction
                       (the Data API runs a single statement per call - split "DROP ...; CREATE ...;" into a list)
        db_params: workgroup_name, database (required); secret_arn, region_name (optional)
        call_back: receives the list of get_statement_result pages when the statement returns rows
        commit_after_execute: kept for compatibility - the Data API commits every statement automatically
        """
        Utils.mandatory_args_check_helper(["workgroup_name", "database"], db_params)
        client = boto3.client("redshift-data", region_name=db_params.get("region_name"))
        request = {"WorkgroupName": db_params["workgroup_name"], "Database": db_params["database"]}
        if db_params.get("secret_arn"):
            request["SecretArn"] = db_params["secret_arn"]

        logger.info("Executing query on workgroup=%s database=%s", db_params["workgroup_name"], db_params["database"])
        logger.info(f"sql_statement: \n {sql_statement}")
        if isinstance(sql_statement, (list, tuple)):
            # several statements (e.g. DROP + CREATE) run in one transaction
            statement_id = client.batch_execute_statement(Sqls=list(sql_statement), **request)["Id"]
        else:
            statement_id = client.execute_statement(Sql=sql_statement, **request)["Id"]

        started = time.time()
        while True:
            desc = client.describe_statement(Id=statement_id)
            status = desc["Status"]
            if status == "FINISHED":
                break
            if status in ("FAILED", "ABORTED"):
                raise RuntimeError(f"Redshift statement {statement_id} {status}: {desc.get('Error')}")
            if time.time() - started > timeout_seconds:
                client.cancel_statement(Id=statement_id)
                raise TimeoutError(f"Redshift statement {statement_id} did not finish within {timeout_seconds}s")
            time.sleep(poll_seconds)

        return_val = None
        if call_back and desc.get("HasResultSet"):
            pages = list(client.get_paginator("get_statement_result").paginate(Id=statement_id))
            return_val = call_back(pages)
        logger.info("Query execution completed (%s rows affected)", desc.get("ResultRows"))
        return return_val if call_back else desc

    @staticmethod
    def craft_copy_sql(schema_table_name, s3_path_prefix, arn, copy_options=None):
        """
        Function to craft the Copy Command SQL
        :param schema_table_name: Schema and table name to persist data to
        :param s3_path_prefix: Path prefix where the data is located on S3
        :param arn: ARN to use for loading the data
        :param copy_options: Copy options - if not provided, the default will be used
        :return: Copy SQL String
        """

        """ The following is the standard Copy query syntax
        COPY table-name
        [ column-list ]
        FROM { 's3://objectpath' | 's3://manifest_file' }
        authorization
        [ [ FORMAT ] [ AS ] data_format ]
        [ parameter [ argument ] [, ... ] ]

        where option is
        | MANIFEST
        | ENCRYPTED
        | REGION [AS] 'aws-region'
        | optional-parameters

        """

        if copy_options is None:
            copy_options = f"GZIP delimiter '|' REMOVEQUOTES TIMEFORMAT 'auto' " \
                           f"ACCEPTANYDATE ACCEPTINVCHARS BLANKSASNULL IGNOREBLANKLINES EMPTYASNULL TRIMBLANKS " \
                           f"ESCAPE FILLRECORD IGNOREHEADER 1 "

        copy_sql = f"COPY {schema_table_name} FROM '{s3_path_prefix}' iam_role '{arn}' {copy_options};"

        return copy_sql

    @staticmethod
    def create_table_sql(schema_table_name, schema_sql, dist_style=None, dist_key=None, sort_key_spec="", user_group=None):
        # drop table statement
        drop_table_sql = f"DROP TABLE IF EXISTS {schema_table_name};"

        # create table statement
        dist_style = f"DISTSTYLE {dist_style}" if dist_style is not None else ""
        dist_key = f"DISTKEY ({dist_key})" if dist_key is not None else ""
        create_table_sql = f"CREATE TABLE IF NOT EXISTS {schema_table_name} ({schema_sql}) {dist_style} {dist_key} {sort_key_spec};"

        execute_sql = drop_table_sql + create_table_sql

        if user_group:
            grant_sel_sql = f"GRANT select on table {schema_table_name} to group {user_group};"
            execute_sql += grant_sel_sql

        return execute_sql

    @staticmethod
    def replace_sql_params(query, **kwargs):
        for key, value in kwargs.items():
            query = query.replace(f"<{key}>", value)
        return query
