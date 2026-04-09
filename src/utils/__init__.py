"""
SAID Model Utilities Package

This package provides utility modules for the SAID (Spatial Interaction and 
Attention Discovery) model, including:

- Configuration management (args_configuration)
- Data partitioning for cross-validation (data_partition)
- Logging with colored console output (loggers)
- Training and validation loops (train_utils)
- Visualization tools (SIADVisualization, Plot_SAID_Interpretebility_png)

Usage:
    from src.utils import args_configuration, loggers, train_utils
    from src.utils.data_partition import get_k_fold
"""

from .args_configuration import (
    read_yaml_config,
    print_to_console,
    print_to_file,
    print_section,
    print_arguments,
    args_configuration
)

from .data_partition import (
    get_k_fold,
    get_k_fold_by_fold_num
)

from .loggers import __logfun

from .train_utils import (
    train_one_epoch_said,
    validate_one_epoch_said
)

# Optional imports (may have additional dependencies)
try:
    from .SIADVisualization import SIADVisualizer, visualize_egfr_results
except ImportError:
    pass

try:
    from .Plot_SAID_Interpretebility_png import create_interpretability_figure
except ImportError:
    pass

__all__ = [
    # Configuration
    'read_yaml_config',
    'print_to_console',
    'print_to_file',
    'print_section',
    'print_arguments',
    'args_configuration',
    
    # Data partitioning
    'get_k_fold',
    'get_k_fold_by_fold_num',
    
    # Logging
    '__logfun',
    
    # Training utilities
    'train_one_epoch_said',
    'validate_one_epoch_said',
    
    # Visualization (optional)
    'SIADVisualizer',
    'visualize_egfr_results',
    'create_interpretability_figure',
]
