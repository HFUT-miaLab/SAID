"""
Logging Configuration Module

This module provides a configured logger with both console and file output,
supporting colored console output and formatted file logging.

Main Components:
- __logfun(): Initialize and configure logger with console and file handlers

Features:
- Colored console output using colorlog library
- Automatic log directory creation
- Timestamp-based or custom log filenames
- Configurable log levels (DEBUG, INFO, WARNING, ERROR, CRITICAL)
"""

import logging
import os
import time
import colorlog


def __logfun(root_path=None, file_name=None, level=logging.INFO):
    """
    Initialize logging configuration with both console and file output.
    
    Creates a logger with two handlers:
    1. Console handler with colored output (using colorlog)
    2. File handler with timestamped entries
    
    Args:
        root_path: Project root path for log directory. If None, uses current working directory.
        file_name: Custom log filename. If None, uses timestamp format 'YYYYMMDDHHMM.txt'.
        level: Logging level (default: logging.INFO). 
               Options: DEBUG, INFO, WARNING, ERROR, CRITICAL
        
    Returns:
        logging.Logger: Configured logger instance ready for use
        
    Raises:
        ValueError: If invalid logging level is provided
        Exception: If log directory creation fails
        
    Example:
        >>> logger = __logfun('/path/to/project', 'training.log', logging.INFO)
        >>> logger.info('Training started')
        >>> logger.error('An error occurred')
    """
    # Define color mapping for different log levels in console output
    if root_path is None:
        project_path = os.getcwd()
    else:
        project_path = root_path
        
    log_colors_config = {
        'DEBUG': 'bold_white',
        'INFO': 'bold',
        'WARNING': 'yellow',
        'ERROR': 'red',
        'CRITICAL': 'bold_red',  # Bold makes color brighter
    }
    
    # Validate logging level
    if level not in [logging.INFO, logging.DEBUG, logging.WARNING, logging.ERROR, logging.CRITICAL]:
        raise ValueError(f"Invalid level: {level}")
        
    # Get or create logger instance
    logger = logging.getLogger()

    # Set logging level
    # Note: Using INFO level to avoid excessive DEBUG output from Python libraries
    logger.setLevel(level=level)

    # Create console log formatter
    if level != logging.INFO:
        # Detailed format with filename and line number for non-INFO levels
        console_formatter = colorlog.ColoredFormatter(
            fmt='%(log_color)s %(filename)s[line:%(lineno)d] - %(levelname)s: %(message)s',
            log_colors=log_colors_config
        )
    else:
        # Simplified format for INFO level (cleaner output)
        console_formatter = colorlog.ColoredFormatter(
            fmt='%(log_color)s%(message)s',
            log_colors=log_colors_config
        )

    # Create console handler
    console = logging.StreamHandler()  # Handler for console output

    # Set console formatter
    console.setFormatter(console_formatter)

    # Add console handler if not already present (prevents duplicate handlers)
    if not logger.hasHandlers():
        logger.addHandler(console)

    # Setup log file path and name
    time_line = time.strftime('%Y%m%d%H%M', time.localtime(time.time()))

    if root_path is None:
        # Default log directory
        log_path = os.path.join(project_path, 'log')
    else:
        log_path = project_path

    # Create log directory if it doesn't exist
    try:
        if not os.path.exists(log_path):
            os.mkdir(log_path)
    except Exception as e:
        print(f"Failed to create log directory: {e}")
        raise

    # Determine log filename
    logfile = os.path.join(log_path, f"{time_line}.txt" if file_name is None else file_name)

    # Create file handler
    filer = logging.FileHandler(logfile, mode='a')  # Handler for file output (append mode)
    
    # Set file log formatter
    if level != logging.INFO:
        # Detailed format with timestamp, filename, and line number
        file_formatter = logging.Formatter(
            fmt='%(asctime)s - %(filename)s[line:%(lineno)d] - %(levelname)s: %(message)s',
            datefmt='%Y-%m-%d  %H:%M:%S'
        )
    else:
        # Simplified format for INFO level
        file_formatter = logging.Formatter(
            fmt='%(message)s',
            datefmt='%Y-%m-%d  %H:%M:%S'
        )

    # Apply file formatter
    filer.setFormatter(file_formatter)

    # Add file handler to logger
    logger.addHandler(filer)

    # Return configured logger
    return logger


if __name__ == '__main__':
    # Demo usage
    project_path = os.getcwd()
    log = __logfun(project_path)
    log.debug('This is a debug message.')
    log.info('This is an info message.')
    log.warning('This is a warning message.')
    log.error('This is an error message.')
    log.critical('This is a critical message.')
