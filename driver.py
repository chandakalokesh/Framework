import sys
import subprocess
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent          # .../src/code  (wherever the job mounted the source)
SRC_ROOT = CODE_DIR.parent                          # .../src       (holds config/, raw_data/, code/)


def install_requirements():
    """Install the packages listed in requirements.txt next to this file (skipped if the file is absent)."""
    req = CODE_DIR / "requirements.txt"
    if req.exists():
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", str(req)])


install_requirements()

import argparse
import yaml
import os
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

from core.utils import Utils
from job_framework.job_framework import JobContext


logging.basicConfig(format="%(asctime)s|%(process)d|%(name)s|%(filename)s|%(funcName)s|%(lineno)d|%(levelname)s|%(message)s",
                    level=logging.INFO)
logger = logging.getLogger(__name__)

# environment variables read from the processing job (env= on the Processor)
ENV_VARS = {
    "model_name": "MODEL_NAME",                       # model YAML file name in config/ (without .yml)
    "execution_id": "EXECUTION_ID",
    "environment": "ENVIRONMENT",
    "job_run_id": "JOB_RUN_ID",
    "model_id": "MODEL_ID",
    "publish_model_name": "PUBLISH_MODEL_NAME",
    "run_tag": "RUN_TAG",                             # one tag shared by every step of a pipeline run
    "s3_unload_path": "S3_UNLOAD_PATH",               # data prep: S3 prefix used only for the Redshift UNLOAD
    "redshift_workgroup": "REDSHIFT_WORKGROUP",       # data prep: Redshift Serverless workgroup
    "redshift_database": "REDSHIFT_DATABASE",         # data prep: database name
    "redshift_unload_role_arn": "REDSHIFT_UNLOAD_ROLE_ARN",  # data prep: IAM role Redshift uses to write the UNLOAD
    "redshift_secret_arn": "REDSHIFT_SECRET_ARN",     # optional: Secrets Manager secret of a DB user (no password in code)
    "aws_region": "AWS_REGION",                       # set by SageMaker
}


if __name__ == '__main__':
    logging.info('Driver started....')

    # parse command line arguments (passed by the processing job: arguments=[...])
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', type=str, help="section of the model YAML to run, e.g. process_training")
    parser.add_argument('--input-dir', dest='input_dir', default=None,
                        help="container folder where the job mounted this step's input data (ProcessingInput destination)")
    parser.add_argument('--output-dir', dest='output_dir', default=None,
                        help="container folder SageMaker uploads after the job (ProcessingOutput source)")
    parser.add_argument('--config-dir', dest='config_dir', default=str(SRC_ROOT / "config"),
                        help="folder with the model YAML (default: config/ next to the code folder)")
    args = parser.parse_args()
    parsed_args = vars(args)
    logger.info(f"Parsed Arguments: {parsed_args}")

    env_vars = {key: os.environ.get(name) for key, name in ENV_VARS.items()}
    if not env_vars["run_tag"]:
        env_vars["run_tag"] = datetime.now(ZoneInfo(os.environ.get("RUN_TAG_TIMEZONE", "Asia/Kolkata"))).strftime("%Y%m%d_%H%M%S")
    logger.info(f"Environment Variables: {env_vars}")
    # check if mandatory arguments given
    Utils.mandatory_args_check_helper(['model_name', 'execution_id', 'environment'], env_vars)

    # relative paths in the YAML (config/..., raw_data/...) are relative to the source root
    os.chdir(SRC_ROOT)
    for d in (parsed_args["output_dir"],):
        if d:
            os.makedirs(d, exist_ok=True)

    model_name = env_vars['model_name']
    operation = parsed_args['operation']
    container_type = operation.split('_')[0]
    logger.info(f"container_type: {container_type}")
    logger.info(f"environment: {env_vars['environment']}")

    # read path config (optional, legacy)
    path_config_file = Path(parsed_args["config_dir"]) / "path_config.yml"
    relevant_path_config_yaml = {}
    if path_config_file.exists():
        with open(path_config_file) as file:
            relevant_path_config_yaml = (yaml.safe_load(file) or {}).get(container_type, {})
    logger.info(f"Relevant Path Config YAML:\n {relevant_path_config_yaml}")

    # read model yaml; {input_dir} / {output_dir} / {run_tag} are filled from this job's arguments
    with open(Path(parsed_args["config_dir"]) / f"{model_name}.yml") as file:
        model_config_yaml = yaml.safe_load(file)
    model_config_yaml = Utils.substitute_placeholders(model_config_yaml, {
        "input_dir": parsed_args["input_dir"],
        "output_dir": parsed_args["output_dir"],
        "run_tag": env_vars["run_tag"],
    })
    if operation not in model_config_yaml:
        raise KeyError(f"'{operation}' not found in {model_name}.yml (available: {list(model_config_yaml)})")
    relevant_model_config_yaml = model_config_yaml[operation]
    unresolved = Utils.unresolved_placeholders(relevant_model_config_yaml, ["input_dir", "output_dir", "run_tag"])
    if unresolved:
        raise ValueError("These settings need a folder the processing job did not pass "
                         f"(add --input-dir / --output-dir to the job arguments): {unresolved}")
    logger.info(f"Relevant Model YAML:\n {relevant_model_config_yaml}")

    # create job context
    job_context = JobContext()
    job_context.parsed_args = parsed_args
    job_context.env_vars = env_vars
    job_context.model_config_yaml = relevant_model_config_yaml
    job_context.path_config_yaml = relevant_path_config_yaml
    logger.info("Job context created")

    c = Utils.get_class(job_context.model_config_yaml['module_class_name'])
    logger.info(f"Invoking class: {c}")
    obj = c(job_context)
    obj.process()

    logger.info('Driver completed....')
