"""evalx: evaluation and monitoring for LLM-powered chatbots."""

from evalx.evaluators import EvalResult, Evaluator, registry
from evalx.schemas import Interaction

__all__ = ["EvalResult", "Evaluator", "Interaction", "registry", "__version__"]
__version__ = "0.1.0"
