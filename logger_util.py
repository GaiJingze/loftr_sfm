"""
Logging utility for SfM pipeline
Supports both file logging and console output with different verbosity levels
"""

import sys
from pathlib import Path
from typing import Optional
from datetime import datetime


class PipelineLogger:
    """
    Logger that writes to both file and console
    - All messages go to log file
    - Only important messages go to console (for clean terminal output)
    """
    
    def __init__(self, log_file: Path, verbose_console: bool = False):
        """
        Initialize logger
        
        Args:
            log_file: Path to log file
            verbose_console: If True, all messages also go to console
        """
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.verbose_console = verbose_console
        self.log_fp = open(self.log_file, 'w', encoding='utf-8')
        
        # Write header
        self.log_fp.write(f"LoFTR SfM Pipeline Log\n")
        self.log_fp.write(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        self.log_fp.write("=" * 80 + "\n\n")
        self.log_fp.flush()
    
    def log(self, message: str, to_console: bool = False):
        """
        Log message to file, optionally to console
        
        Args:
            message: Message to log
            to_console: If True, also print to console
        """
        # Always write to file
        self.log_fp.write(message + "\n")
        self.log_fp.flush()
        
        # Optionally write to console
        if to_console or self.verbose_console:
            print(message, flush=True)
    
    def info(self, message: str, to_console: bool = False):
        """Log info message"""
        self.log(f"[INFO] {message}", to_console)
    
    def warning(self, message: str, to_console: bool = False):
        """Log warning message"""
        self.log(f"[WARNING] {message}", to_console)
    
    def error(self, message: str, to_console: bool = True):
        """Log error message (always to console)"""
        self.log(f"[ERROR] {message}", to_console=True)
    
    def close(self):
        """Close log file"""
        if self.log_fp:
            self.log_fp.write("\n" + "=" * 80 + "\n")
            self.log_fp.write(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            self.log_fp.close()
            self.log_fp = None
    
    def __del__(self):
        """Ensure log file is closed"""
        if hasattr(self, 'log_fp') and self.log_fp:
            self.close()

