"""Spike and Drop Detection Module.

This module provides methods for detecting sudden changes (spikes and drops)
in sequential data, commonly used in signal processing, anomaly detection,
and time series analysis.
"""

from typing import List, Tuple, Optional, Union, Callable
from dataclasses import dataclass
from enum import Enum
import statistics


class DetectionType(Enum):
    """Type of detection event."""
    SPIKE = "spike"
    DROP = "drop"
    BOTH = "both"


@dataclass
class DetectionResult:
    """Result of a spike/drop detection."""
    index: int
    value: float
    detection_type: DetectionType
    magnitude: float
    threshold_used: float


class SpikeDropDetector:
    """Detector for spikes and drops in sequential data.

    Supports multiple detection methods:
    - Threshold-based detection
    - Z-score (standard deviation) based detection
    - Percentage change detection
    - Moving average deviation detection
    """

    def __init__(self, data: List[float]):
        """Initialize detector with data.

        Args:
            data: List of numerical values to analyze

        Raises:
            ValueError: If data is empty or None
        """
        if data is None or len(data) == 0:
            raise ValueError("Data cannot be empty or None")
        self.data = list(data)
        self._mean = None
        self._std = None

    @property
    def mean(self) -> float:
        """Calculate and cache the mean of the data."""
        if self._mean is None:
            self._mean = statistics.mean(self.data)
        return self._mean

    @property
    def std(self) -> float:
        """Calculate and cache the standard deviation of the data."""
        if self._std is None:
            if len(self.data) < 2:
                self._std = 0.0
            else:
                self._std = statistics.stdev(self.data)
        return self._std

    def detect_by_threshold(
        self,
        spike_threshold: float,
        drop_threshold: Optional[float] = None,
        detection_type: DetectionType = DetectionType.BOTH
    ) -> List[DetectionResult]:
        """Detect spikes and drops using absolute threshold values.

        Args:
            spike_threshold: Values above this are considered spikes
            drop_threshold: Values below this are considered drops (defaults to negative of spike_threshold)
            detection_type: What type of events to detect

        Returns:
            List of DetectionResult objects for each detection
        """
        if drop_threshold is None:
            drop_threshold = -spike_threshold if spike_threshold > 0 else spike_threshold

        results = []

        for i, value in enumerate(self.data):
            if detection_type in (DetectionType.SPIKE, DetectionType.BOTH):
                if value >= spike_threshold:
                    results.append(DetectionResult(
                        index=i,
                        value=value,
                        detection_type=DetectionType.SPIKE,
                        magnitude=value - spike_threshold,
                        threshold_used=spike_threshold
                    ))

            if detection_type in (DetectionType.DROP, DetectionType.BOTH):
                if value <= drop_threshold:
                    results.append(DetectionResult(
                        index=i,
                        value=value,
                        detection_type=DetectionType.DROP,
                        magnitude=drop_threshold - value,
                        threshold_used=drop_threshold
                    ))

        return results

    def detect_by_zscore(
        self,
        z_threshold: float = 2.0,
        detection_type: DetectionType = DetectionType.BOTH
    ) -> List[DetectionResult]:
        """Detect spikes and drops using Z-score (standard deviations from mean).

        Args:
            z_threshold: Number of standard deviations from mean to consider anomalous
            detection_type: What type of events to detect

        Returns:
            List of DetectionResult objects for each detection

        Raises:
            ValueError: If z_threshold is negative
        """
        if z_threshold < 0:
            raise ValueError("z_threshold must be non-negative")

        if self.std == 0:
            return []  # No variation in data

        results = []

        for i, value in enumerate(self.data):
            z_score = (value - self.mean) / self.std

            if detection_type in (DetectionType.SPIKE, DetectionType.BOTH):
                if z_score >= z_threshold:
                    results.append(DetectionResult(
                        index=i,
                        value=value,
                        detection_type=DetectionType.SPIKE,
                        magnitude=z_score,
                        threshold_used=z_threshold
                    ))

            if detection_type in (DetectionType.DROP, DetectionType.BOTH):
                if z_score <= -z_threshold:
                    results.append(DetectionResult(
                        index=i,
                        value=value,
                        detection_type=DetectionType.DROP,
                        magnitude=abs(z_score),
                        threshold_used=z_threshold
                    ))

        return results

    def detect_by_percentage_change(
        self,
        percentage_threshold: float = 50.0,
        detection_type: DetectionType = DetectionType.BOTH
    ) -> List[DetectionResult]:
        """Detect spikes and drops based on percentage change from previous value.

        Args:
            percentage_threshold: Percentage change threshold (e.g., 50 for 50%)
            detection_type: What type of events to detect

        Returns:
            List of DetectionResult objects for each detection

        Raises:
            ValueError: If percentage_threshold is negative
        """
        if percentage_threshold < 0:
            raise ValueError("percentage_threshold must be non-negative")

        results = []

        for i in range(1, len(self.data)):
            prev_value = self.data[i - 1]
            curr_value = self.data[i]

            if prev_value == 0:
                # Handle division by zero - consider infinite change if value changes
                if curr_value != 0:
                    pct_change = float('inf') if curr_value > 0 else float('-inf')
                else:
                    continue
            else:
                pct_change = ((curr_value - prev_value) / abs(prev_value)) * 100

            if detection_type in (DetectionType.SPIKE, DetectionType.BOTH):
                if pct_change >= percentage_threshold:
                    results.append(DetectionResult(
                        index=i,
                        value=curr_value,
                        detection_type=DetectionType.SPIKE,
                        magnitude=pct_change,
                        threshold_used=percentage_threshold
                    ))

            if detection_type in (DetectionType.DROP, DetectionType.BOTH):
                if pct_change <= -percentage_threshold:
                    results.append(DetectionResult(
                        index=i,
                        value=curr_value,
                        detection_type=DetectionType.DROP,
                        magnitude=abs(pct_change),
                        threshold_used=percentage_threshold
                    ))

        return results

    def detect_by_moving_average(
        self,
        window_size: int = 3,
        deviation_threshold: float = 2.0,
        detection_type: DetectionType = DetectionType.BOTH
    ) -> List[DetectionResult]:
        """Detect spikes and drops based on deviation from moving average.

        Args:
            window_size: Number of previous values to include in moving average
            deviation_threshold: Multiplier for standard deviation threshold
            detection_type: What type of events to detect

        Returns:
            List of DetectionResult objects for each detection

        Raises:
            ValueError: If window_size is less than 1 or greater than data length
        """
        if window_size < 1:
            raise ValueError("window_size must be at least 1")
        if window_size > len(self.data):
            raise ValueError("window_size cannot exceed data length")

        results = []

        for i in range(window_size, len(self.data)):
            window = self.data[i - window_size:i]
            window_mean = statistics.mean(window)

            if len(window) > 1:
                window_std = statistics.stdev(window)
            else:
                window_std = 0

            curr_value = self.data[i]
            deviation = curr_value - window_mean

            # Calculate threshold based on window std
            threshold = deviation_threshold * window_std if window_std > 0 else deviation_threshold

            if detection_type in (DetectionType.SPIKE, DetectionType.BOTH):
                if deviation >= threshold and deviation > 0:
                    results.append(DetectionResult(
                        index=i,
                        value=curr_value,
                        detection_type=DetectionType.SPIKE,
                        magnitude=deviation,
                        threshold_used=threshold
                    ))

            if detection_type in (DetectionType.DROP, DetectionType.BOTH):
                if deviation <= -threshold and deviation < 0:
                    results.append(DetectionResult(
                        index=i,
                        value=curr_value,
                        detection_type=DetectionType.DROP,
                        magnitude=abs(deviation),
                        threshold_used=threshold
                    ))

        return results


def detect_spikes(
    data: List[float],
    method: str = "zscore",
    threshold: float = 2.0,
    **kwargs
) -> List[int]:
    """Convenience function to detect spike indices in data.

    Args:
        data: List of numerical values
        method: Detection method ('threshold', 'zscore', 'percentage', 'moving_average')
        threshold: Threshold value (interpretation depends on method)
        **kwargs: Additional arguments passed to the detection method

    Returns:
        List of indices where spikes were detected
    """
    detector = SpikeDropDetector(data)

    if method == "threshold":
        results = detector.detect_by_threshold(threshold, detection_type=DetectionType.SPIKE)
    elif method == "zscore":
        results = detector.detect_by_zscore(threshold, detection_type=DetectionType.SPIKE)
    elif method == "percentage":
        results = detector.detect_by_percentage_change(threshold, detection_type=DetectionType.SPIKE)
    elif method == "moving_average":
        window = kwargs.get("window_size", 3)
        results = detector.detect_by_moving_average(window, threshold, detection_type=DetectionType.SPIKE)
    else:
        raise ValueError(f"Unknown method: {method}")

    return [r.index for r in results]


def detect_drops(
    data: List[float],
    method: str = "zscore",
    threshold: float = 2.0,
    **kwargs
) -> List[int]:
    """Convenience function to detect drop indices in data.

    Args:
        data: List of numerical values
        method: Detection method ('threshold', 'zscore', 'percentage', 'moving_average')
        threshold: Threshold value (interpretation depends on method)
        **kwargs: Additional arguments passed to the detection method

    Returns:
        List of indices where drops were detected
    """
    detector = SpikeDropDetector(data)

    if method == "threshold":
        results = detector.detect_by_threshold(threshold, detection_type=DetectionType.DROP)
    elif method == "zscore":
        results = detector.detect_by_zscore(threshold, detection_type=DetectionType.DROP)
    elif method == "percentage":
        results = detector.detect_by_percentage_change(threshold, detection_type=DetectionType.DROP)
    elif method == "moving_average":
        window = kwargs.get("window_size", 3)
        results = detector.detect_by_moving_average(window, threshold, detection_type=DetectionType.DROP)
    else:
        raise ValueError(f"Unknown method: {method}")

    return [r.index for r in results]


def detect_anomalies(
    data: List[float],
    method: str = "zscore",
    threshold: float = 2.0,
    **kwargs
) -> Tuple[List[int], List[int]]:
    """Detect both spikes and drops in data.

    Args:
        data: List of numerical values
        method: Detection method ('threshold', 'zscore', 'percentage', 'moving_average')
        threshold: Threshold value (interpretation depends on method)
        **kwargs: Additional arguments passed to the detection method

    Returns:
        Tuple of (spike_indices, drop_indices)
    """
    spikes = detect_spikes(data, method, threshold, **kwargs)
    drops = detect_drops(data, method, threshold, **kwargs)
    return spikes, drops
