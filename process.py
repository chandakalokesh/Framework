import copy
import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from glob import glob
from multiprocessing import cpu_count

from core.utils import Utils
from job_framework.job_framework import Joblet

try:
    from job_framework.mmm_pipeline.runner import main as runner_main
except ImportError:
    from mmm_pipeline.runner import main as runner_main


logger = logging.getLogger(__name__)


class Process(Joblet):

    def __init__(self, job_context):
        super().__init__(job_context)

    def process(self):
        logger.info(f"Base Process.process(): {self.job_context.env_vars['model_name']}")

    def step_config(self) -> dict:
        """
        The step's YAML section plus what only the processing job knows: its input / output folders and the
        pipeline run tag. Nothing environment-specific comes from the YAML itself.
        """
        config = copy.deepcopy(self.job_context.model_config_yaml)
        step_cfg = config.setdefault("config", {})
        step_cfg["input_dir"] = self.job_context.input_dir
        step_cfg["output_dir"] = self.job_context.output_dir
        if step_cfg.get("run_tag") is None:
            step_cfg["run_tag"] = self.job_context.run_tag
        return config

    # read each file from input_dir, and apply the function(**kwargs) on each file
    def process_distributed(self, input_dir, function_name, **kwargs):
        logger.info("Starting process_distributed...")
        logger.info(f"input_dir: {input_dir}")
        logger.info(f"function_name: {function_name}")
        logger.info(f"kwargs: {kwargs}")

        input_files = glob(f"{input_dir}/*")
        logger.info(f"Files in {input_dir} \n {os.listdir(input_dir)}")

        num_cpu = cpu_count()
        logger.info(f"cpu_count: {num_cpu}")

        # for each file call the function
        with ProcessPoolExecutor(max_workers=num_cpu) as executor:
            futures = [executor.submit(function_name, file_path, **kwargs) for file_path in input_files]

        results = []
        for future in as_completed(futures):
            results.append(future.result())

        logger.info(f"results: {results}")


class DataPrep(Process):

    def __init__(self, job_context):
        super().__init__(job_context)

    def process(self):

        config = self.step_config()

        # Redshift Serverless via the Data API - workgroup / database / roles come from the processing job,
        # authentication is the job's IAM role (no user name or password)
        redshift = self.job_context.get_redshift_params()
        Utils.mandatory_args_check_helper(["workgroup_name", "database"], redshift)
        config['config']['redshift'] = redshift
        config['config']['s3_unload_path'] = self.job_context.env_vars.get('s3_unload_path')

        runner_main(config)


class Trainer(Process):

    def __init__(self, job_context):
        super().__init__(job_context)

    def process(self):
        runner_main(self.step_config())


class Report(Process):

    def __init__(self, job_context):
        super().__init__(job_context)

    def process(self):
        runner_main(self.step_config())


class BudgetOptimization(Process):

    def __init__(self, job_context):
        super().__init__(job_context)

    def process(self):
        runner_main(self.step_config())


class SaturationCurvesStep(Process):

    def __init__(self, job_context):
        super().__init__(job_context)

    def process(self):
        runner_main(self.step_config())


class AdstockAdjustment(Process):

    def __init__(self, job_context):
        super().__init__(job_context)

    def process(self):
        runner_main(self.step_config())
