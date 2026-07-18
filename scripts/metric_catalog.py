import re

DATASETS = [
    "web-polblogs",
    "web-google",
    "soc-wiki-Vote",
    "web-edu",
    "web-BerkStan",
    "web-webbase-2001",
    "web-spam",
    "web-indochina-2004",
    "ca-CondMat",
    "soc-epinions",
]

KHCORE_METRICS = [f"khcore_{depth}" for depth in range(1, 7)]
FCORE_METRICS = ["poly_1", "poly_5", "poly_10", "exp_2", "exp_5", "exp_10"]
COHESIVE_METRICS = ["trussness", "cliqueness"]
REAL_DATASET_METRICS = KHCORE_METRICS + FCORE_METRICS + COHESIVE_METRICS

FCORE_METRIC_RE = re.compile(r"^(poly|exp)_([0-9]+(?:\.[0-9]+)?)$")


def is_fcore_metric(metric_name: str) -> bool:
    return FCORE_METRIC_RE.match(metric_name) is not None


def is_supported_metric(metric_name: str) -> bool:
    return metric_name in KHCORE_METRICS or metric_name in COHESIVE_METRICS or is_fcore_metric(metric_name)


def metric_family(metric_name: str) -> str:
    if metric_name in KHCORE_METRICS:
        return "khcore"
    if is_fcore_metric(metric_name):
        return "fcore"
    if metric_name in COHESIVE_METRICS:
        return "cohesive"
    raise ValueError(f"Unsupported metric: {metric_name}")
