from ..manual import ManualResults


def register_class(klass, extractor):
    from ..stargazer import RESULTS_CLASSES

    RESULTS_CLASSES[klass] = extractor


register_class(ManualResults, ManualResults._extract_data)

### STATSMODELS ###
try:
    from .statsmodels import classes
except ModuleNotFoundError as error:
    if error.name != "statsmodels":
        raise

### LINEARMODELS ###
try:
    from .linearmodels import classes
except ModuleNotFoundError:
    # linearmodels not found
    pass
