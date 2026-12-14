import logging

logger = logging.getLogger(__name__)


class JobContext:
    """
    Everything a step needs from the processing job that launched it.

    parsed_args : command-line arguments of the job (operation, --input-dir, --output-dir)
    env_vars    : environment variables set on the Processor (MODEL_NAME, ENVIRONMENT, RUN_TAG, REDSHIFT_*, ...)
    model_config_yaml : the step's section of the model YAML (placeholders already resolved)
    path_config_yaml  : optional legacy path config (empty when config/path_config.yml is absent)
    Nothing here holds a password: Redshift is reached through the Data API with the job's IAM role.
    """

    def __init__(self):
        self.__parsed_args: dict = None
        self.__env_vars: dict = None
        self.__model_config_yaml: dict = None
        self.__path_config_yaml: dict = None

    @property
    def parsed_args(self):
        return self.__parsed_args

    @parsed_args.setter
    def parsed_args(self, value):
        self.__parsed_args = value

    @property
    def env_vars(self):
        return self.__env_vars

    @env_vars.setter
    def env_vars(self, value):
        self.__env_vars = value

    @property
    def model_config_yaml(self):
        return self.__model_config_yaml

    @model_config_yaml.setter
    def model_config_yaml(self, value):
        self.__model_config_yaml = value

    @property
    def path_config_yaml(self):
        return self.__path_config_yaml

    @path_config_yaml.setter
    def path_config_yaml(self, value):
        self.__path_config_yaml = value

    # ---- I/O locations of this processing job (from its arguments) ----
    @property
    def input_dir(self):
        return (self.__parsed_args or {}).get("input_dir")

    @property
    def output_dir(self):
        return (self.__parsed_args or {}).get("output_dir")

    @property
    def run_tag(self):
        return (self.__env_vars or {}).get("run_tag")

    def get_redshift_params(self) -> dict:
        """Redshift Serverless settings passed in by the processing job (no credentials)."""
        env = self.__env_vars or {}
        return {
            "workgroup_name": env.get("redshift_workgroup"),
            "database": env.get("redshift_database"),
            "unload_role_arn": env.get("redshift_unload_role_arn"),
            "secret_arn": env.get("redshift_secret_arn"),
            "region_name": env.get("aws_region"),
        }

    def get_var_path_config_yaml(self, var, with_root_path=True):
        path_var = self.__path_config_yaml[var]
        return self.__path_config_yaml['root_path'] + path_var if with_root_path else path_var


class Joblet:

    def __init__(self, job_context: JobContext):
        self.__job_context: JobContext = job_context

    @property
    def job_context(self):
        return self.__job_context

    def process(self):
        pass
