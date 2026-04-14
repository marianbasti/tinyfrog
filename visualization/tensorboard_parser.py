"""TensorBoard log parser for TinyFrog training metrics visualization."""
import os
from pathlib import Path
import pandas as pd
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib.pyplot as plt


class TensorBoardParser:
    """Parser for TensorBoard event logs to extract training metrics."""

    def __init__(self, log_dir):
        """
        Initialize parser with TensorBoard log directory.
        
        Args:
            log_dir (str): Path to TensorBoard log directory
        """
        self.log_dir = Path(log_dir)
        self.scalars = {}
        self.histograms = {}
        self.images = {}
        self.audio = {}
        self.graph = None

    def parse_logs(self):
        """Parse all TensorBoard event logs in the directory."""
        # Find all event files
        event_files = list(self.log_dir.glob("events.out.tfevents.*"))
        
        if not event_files:
            raise ValueError(f"No TensorBoard event files found in {self.log_dir}")
        
        # Use the latest event file
        latest_event_file = max(event_files, key=os.path.getctime)
        
        # Load the event accumulator
        event_acc = EventAccumulator(str(latest_event_file))
        event_acc.Reload()
        
        # Load scalars
        scalar_tags = event_acc.Tags()['scalars']
        for tag in scalar_tags:
            scalar_events = event_acc.Scalars(tag)
            self.scalars[tag] = [(s.step, s.value, s.wall_time) for s in scalar_events]
        
        # Load histograms if available
        histogram_tags = event_acc.Tags()['histograms']
        for tag in histogram_tags:
            histogram_events = event_acc.Histograms(tag)
            self.histograms[tag] = [(h.step, h.histogram_value, h.wall_time) for h in histogram_events]
        
        # Load images if available
        image_tags = event_acc.Tags()['images']
        for tag in image_tags:
            image_events = event_acc.Images(tag)
            self.images[tag] = [(i.step, i.encoded_image_string, i.wall_time) for i in image_events]
        
        print(f"Successfully parsed TensorBoard logs. Found {len(scalar_tags)} scalar tags.")

    def get_scalar_data(self, tag):
        """
        Get scalar data for a specific tag.
        
        Args:
            tag (str): Name of the scalar metric
            
        Returns:
            pandas.DataFrame: DataFrame with step, value, and wall_time columns
        """
        if tag not in self.scalars:
            available_tags = list(self.scalars.keys())
            raise ValueError(f"Tag '{tag}' not found. Available tags: {available_tags}")
        
        data = self.scalars[tag]
        df = pd.DataFrame(data, columns=['step', 'value', 'wall_time'])
        return df

    def get_all_scalars(self):
        """
        Get all scalar data.
        
        Returns:
            dict: Dictionary with tag names as keys and DataFrames as values
        """
        all_scalars = {}
        for tag in self.scalars:
            all_scalars[tag] = self.get_scalar_data(tag)
        return all_scalars

    def plot_training_metrics(self, figsize=(12, 8)):
        """
        Plot training metrics (loss, time, etc.) over epochs.
        
        Args:
            figsize (tuple): Figure size for the plot
            
        Returns:
            matplotlib.figure.Figure: The plot figure
        """
        all_scalars = self.get_all_scalars()
        
        if not all_scalars:
            print("No scalar data available to plot.")
            return None
        
        # Create subplots for each scalar
        n_metrics = len(all_scalars)
        n_cols = 2
        n_rows = (n_metrics + 1) // 2
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        if n_rows == 1 and n_cols == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = axes
        else:
            axes = axes.flatten()
        
        for idx, (tag, df) in enumerate(all_scalars.items()):
            ax = axes[idx]
            ax.plot(df['step'], df['value'], label=tag, marker='o', markersize=3)
            ax.set_title(tag)
            ax.set_xlabel('Step')
            ax.set_ylabel('Value')
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(len(all_scalars), len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        return fig

    def get_training_summary(self):
        """
        Get a summary of training metrics.
        
        Returns:
            dict: Summary statistics for each metric
        """
        all_scalars = self.get_all_scalars()
        summary = {}
        
        for tag, df in all_scalars.items():
            summary[tag] = {
                'min': df['value'].min(),
                'max': df['value'].max(),
                'mean': df['value'].mean(),
                'std': df['value'].std(),
                'final_value': df['value'].iloc[-1] if len(df) > 0 else None,
                'convergence_trend': self._analyze_trend(df['value'].values)
            }
        
        return summary

    def _analyze_trend(self, values):
        """
        Analyze the trend of values (improving, worsening, stable).
        
        Args:
            values (array-like): Array of metric values over time
            
        Returns:
            str: Trend description ('improving', 'worsening', 'stable')
        """
        if len(values) < 2:
            return 'insufficient_data'
        
        # Use the last 20% of values to determine trend
        n_points = max(2, len(values) // 5)
        recent_values = values[-n_points:]
        
        # Calculate slope using simple linear regression
        x = np.arange(len(recent_values))
        slope = np.polyfit(x, recent_values, 1)[0]
        
        # Consider it stable if slope is very small relative to the value range
        range_val = recent_values.max() - recent_values.min()
        if range_val == 0:
            return 'stable'
        
        rel_slope = abs(slope) / range_val if range_val != 0 else 0
        
        if rel_slope < 0.01:  # Very small relative slope
            return 'stable'
        elif slope < 0:
            return 'improving'  # Assuming lower is better for most metrics
        else:
            return 'worsening'

    def plot_loss_curve(self, train_tag='Train/Loss', val_tag='Validation/Loss'):
        """
        Plot training and validation loss curves.
        
        Args:
            train_tag (str): Tag for training loss
            val_tag (str): Tag for validation loss
            
        Returns:
            matplotlib.figure.Figure: The plot figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot training loss if available
        if train_tag in self.scalars:
            train_df = self.get_scalar_data(train_tag)
            ax.plot(train_df['step'], train_df['value'], 
                   label='Training Loss', marker='o', markersize=3, alpha=0.7)
        
        # Plot validation loss if available
        if val_tag in self.scalars:
            val_df = self.get_scalar_data(val_tag)
            ax.plot(val_df['step'], val_df['value'], 
                   label='Validation Loss', marker='s', markersize=3, alpha=0.7)
        
        ax.set_title('Training and Validation Loss Curves')
        ax.set_xlabel('Step')
        ax.set_ylabel('Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig


if __name__ == "__main__":
    # Example usage
    log_dir = "tinyfrog_runs"  # Default TensorBoard log directory
    parser = TensorBoardParser(log_dir)
    
    try:
        parser.parse_logs()
        print("Scalar tags found:", list(parser.scalars.keys()))
        
        # Get training and validation loss data
        if 'Train/Loss' in parser.scalars:
            train_loss = parser.get_scalar_data('Train/Loss')
            print(f"Training loss - Min: {train_loss.value.min():.4f}, "
                  f"Max: {train_loss.value.max():.4f}, "
                  f"Final: {train_loss.value.iloc[-1]:.4f}")
        
        if 'Validation/Loss' in parser.scalars:
            val_loss = parser.get_scalar_data('Validation/Loss')
            print(f"Validation loss - Min: {val_loss.value.min():.4f}, "
                  f"Max: {val_loss.value.max():.4f}, "
                  f"Final: {val_loss.value.iloc[-1]:.4f}")
        
        # Generate summary
        summary = parser.get_training_summary()
        print("\nTraining Summary:")
        for metric, stats in summary.items():
            print(f"{metric}: Final={stats['final_value']:.4f}, "
                  f"Trend={stats['convergence_trend']}")
        
        # Plot metrics
        fig = parser.plot_training_metrics()
        if fig:
            plt.show()
    
    except Exception as e:
        print(f"Error processing logs: {e}")