"""Training loggers (TensorBoard + CSV)."""
import os
import csv
from collections import defaultdict


class MetricLogger:
    """Simple metric logger supporting TensorBoard (if available) and CSV."""

    def __init__(self, output_dir, tensorboard=True, csv=True):
        self.output_dir = output_dir
        self.csv = csv
        self.tensorboard = tensorboard and self._tensorboard_available()
        self._records = defaultdict(list)
        self._csv_file = os.path.join(output_dir, 'metrics.csv')
        self._csv_header_written = False

        if self.tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=os.path.join(output_dir, 'runs'))
        else:
            self.writer = None

    @staticmethod
    def _tensorboard_available():
        try:
            from torch.utils.tensorboard import SummaryWriter  # noqa: F401
            return True
        except Exception:
            return False

    def log_scalar(self, tag, value, step):
        """Log a single scalar value."""
        if self.writer is not None:
            self.writer.add_scalar(tag, value, step)
        if self.csv:
            self._records[tag].append((step, value))

    def log_scalars(self, tag_dict, step):
        """Log multiple scalars at once."""
        for tag, value in tag_dict.items():
            self.log_scalar(tag, value, step)

    def flush_csv(self):
        """Write buffered records to CSV."""
        if not self.csv or not self._records:
            return

        # Flatten all tags into rows keyed by step.
        all_steps = set()
        for records in self._records.values():
            all_steps.update(step for step, _ in records)
        all_steps = sorted(all_steps)

        tags = sorted(self._records.keys())
        with open(self._csv_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['step'] + tags)
            writer.writeheader()
            for step in all_steps:
                row = {'step': step}
                for tag in tags:
                    # Use the latest value at or before this step.
                    values = [v for s, v in self._records[tag] if s == step]
                    row[tag] = values[-1] if values else ''
                writer.writerow(row)

    def close(self):
        if self.writer is not None:
            self.writer.close()
        self.flush_csv()
