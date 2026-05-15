"""
XG-Temp: Explainable Graph Neural Network for Network Intrusion Detection
"""

from .model import XGCLModel, XGTemp
from .losses import XAIUncertaintyDynamicLoss, DWBLoss
from .xai import IntrinsicXAI
from .temporal import AdaptiveTemporalProcessor
from .llm import LightweightLLMExplainer
from .utils import build_graph, train_test_split_edges

__all__ = [
    'XGCLModel',
    'XGTemp',
    'XAIUncertaintyDynamicLoss',
    'DWBLoss',
    'IntrinsicXAI',
    'AdaptiveTemporalProcessor',
    'LightweightLLMExplainer',
    'build_graph',
    'train_test_split_edges',
]

__version__ = '1.0.0'