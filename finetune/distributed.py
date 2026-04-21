import logging
from typing import Union

logger = logging.getLogger("distributed")


def get_rank() -> int:
    return 0


def get_world_size() -> int:
    return 1


def avg_aggregate(metric: Union[float, int]) -> Union[float, int]:
    return metric


def is_main_process() -> bool:
    return True
