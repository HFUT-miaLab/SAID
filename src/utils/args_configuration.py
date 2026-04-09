"""
Configuration Management Module

This module provides utilities for loading and managing YAML configuration files,
parsing command-line arguments, and formatting program output.

Main Components:
- read_yaml_config(): Load and parse YAML configuration files
- args_configuration(): Parse CLI arguments with YAML config support
- print_arguments(): Format and display configuration parameters
"""

import yaml


def read_yaml_config(config_path):
    """
    Read and parse a YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file
        
    Returns:
        Parsed configuration dictionary. Returns empty dict if file not found 
        or contains invalid YAML format.
        
    Raises:
        FileNotFoundError: If config file does not exist
        yaml.YAMLError: If YAML format is invalid
    """
    try:
        with open(config_path, 'r', encoding='utf-8') as file:
            config = yaml.safe_load(file)
        return config
    except FileNotFoundError:
        print(f"Error: Config file '{config_path}' not found.")
        return {}
    except yaml.YAMLError as e:
        print(f"Error: Invalid YAML format in config file '{config_path}': {e}")
        return {}


def print_to_console(message):
    """Print message to console."""
    print(message)


def print_to_file(file, message):
    """
    Append message to a file.
    
    Args:
        file: File path to append to
        message: Message to write
    """
    with open(file, "a") as f:
        print(message, file=f)


def print_section(file=None, description=None, delimiter='-' * 40):
    """
    Print a formatted section with delimiters.
    
    Args:
        file: Optional file path to also write to
        description: Optional description text to include in section
        delimiter: Delimiter string (default: 40 dashes)
    """
    messages = [delimiter]
    if description:
        messages.append(description)
    messages.append(delimiter)

    if file:
        for msg in messages:
            print_to_file(file, msg)
    for msg in messages:
        print_to_console(msg)


def print_arguments(args, parser, file_full_path):
    """
    Print parsed command-line arguments and their values in formatted output.
    
    Args:
        args: Parsed command-line arguments object
        parser: argparse.ArgumentParser object containing argument definitions
        file_full_path: Full path to output file for logging. If None, prints to console only.
    """
    if not file_full_path:
        print("No file provided. Print at console!")
        return

    print_section(file=file_full_path, description=parser.description)
    for arg in vars(args):
        value = getattr(args, arg)
        if value is not None:
            formatted_arg = f'{arg.replace("_", " ").title()}: {value}'
            print_to_console(formatted_arg)
            if file_full_path:
                print_to_file(file_full_path, formatted_arg)

    print_section(file=file_full_path)


def args_configuration(parser, file: str = None):
    """
    Configure and parse command-line arguments with YAML config file support.
    
    This function first parses CLI arguments, then checks for a --config flag.
    If present, it loads the YAML file and sets those values as defaults,
    then re-parses to allow CLI arguments to override config values.
    
    Args:
        parser: argparse.ArgumentParser object with defined arguments
        file: Optional full path to log file for recording configuration
        
    Returns:
        Parsed arguments namespace object with final configuration values
        
    Example:
        >>> parser = argparse.ArgumentParser()
        >>> parser.add_argument('--lr', type=float, default=0.01)
        >>> args = args_configuration(parser, 'log.txt')
    """
    args = parser.parse_args()
    if hasattr(args, "config") and args.config is not None:
        config = read_yaml_config(args.config)
        if config:
            parser.set_defaults(**config)
            args = parser.parse_args()
            print_arguments(args, parser, file)
        else:
            print("No valid config file provided.")
            print_arguments(args, parser, file)
    else:
        print("No config file provided.")
        print_arguments(args, parser, file)

    return args
