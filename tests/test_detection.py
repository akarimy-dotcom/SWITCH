"""Comprehensive tests for the spike and drop detection module."""

import pytest
import sys
import os
import math

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from detection import (
    SpikeDropDetector,
    DetectionType,
    DetectionResult,
    detect_spikes,
    detect_drops,
    detect_anomalies,
)


class TestDetectionType:
    """Tests for DetectionType enum."""

    def test_detection_type_values(self):
        """Test that enum has expected values."""
        assert DetectionType.SPIKE.value == "spike"
        assert DetectionType.DROP.value == "drop"
        assert DetectionType.BOTH.value == "both"

    def test_detection_type_comparison(self):
        """Test enum comparison."""
        assert DetectionType.SPIKE == DetectionType.SPIKE
        assert DetectionType.SPIKE != DetectionType.DROP


class TestDetectionResult:
    """Tests for DetectionResult dataclass."""

    def test_detection_result_creation(self):
        """Test creating a detection result."""
        result = DetectionResult(
            index=5,
            value=100.0,
            detection_type=DetectionType.SPIKE,
            magnitude=50.0,
            threshold_used=50.0
        )
        assert result.index == 5
        assert result.value == 100.0
        assert result.detection_type == DetectionType.SPIKE
        assert result.magnitude == 50.0
        assert result.threshold_used == 50.0

    def test_detection_result_equality(self):
        """Test detection result equality."""
        result1 = DetectionResult(1, 10.0, DetectionType.SPIKE, 5.0, 5.0)
        result2 = DetectionResult(1, 10.0, DetectionType.SPIKE, 5.0, 5.0)
        assert result1 == result2


class TestSpikeDropDetectorInit:
    """Tests for SpikeDropDetector initialization."""

    def test_init_with_valid_data(self):
        """Test initialization with valid data."""
        data = [1.0, 2.0, 3.0]
        detector = SpikeDropDetector(data)
        assert detector.data == data

    def test_init_with_integers(self):
        """Test initialization with integer data."""
        data = [1, 2, 3, 4, 5]
        detector = SpikeDropDetector(data)
        assert detector.data == [1, 2, 3, 4, 5]

    def test_init_with_empty_data_raises(self):
        """Test that empty data raises ValueError."""
        with pytest.raises(ValueError) as excinfo:
            SpikeDropDetector([])
        assert "empty" in str(excinfo.value).lower()

    def test_init_with_none_raises(self):
        """Test that None data raises ValueError."""
        with pytest.raises(ValueError) as excinfo:
            SpikeDropDetector(None)
        assert "empty" in str(excinfo.value).lower() or "None" in str(excinfo.value)

    def test_init_copies_data(self):
        """Test that initialization copies the data."""
        data = [1.0, 2.0, 3.0]
        detector = SpikeDropDetector(data)
        data.append(4.0)
        assert len(detector.data) == 3

    def test_init_single_element(self):
        """Test initialization with single element."""
        detector = SpikeDropDetector([42.0])
        assert detector.data == [42.0]


class TestSpikeDropDetectorProperties:
    """Tests for SpikeDropDetector properties."""

    def test_mean_calculation(self):
        """Test mean property calculation."""
        detector = SpikeDropDetector([1, 2, 3, 4, 5])
        assert detector.mean == 3.0

    def test_mean_with_floats(self):
        """Test mean with float values."""
        detector = SpikeDropDetector([1.5, 2.5, 3.5])
        assert detector.mean == 2.5

    def test_mean_caching(self):
        """Test that mean is cached."""
        detector = SpikeDropDetector([1, 2, 3])
        _ = detector.mean
        assert detector._mean is not None

    def test_std_calculation(self):
        """Test standard deviation calculation."""
        detector = SpikeDropDetector([2, 4, 4, 4, 5, 5, 7, 9])
        # Python's statistics.stdev uses sample std dev (n-1 denominator)
        assert abs(detector.std - 2.138) < 0.01

    def test_std_single_element(self):
        """Test std with single element returns 0."""
        detector = SpikeDropDetector([42.0])
        assert detector.std == 0.0

    def test_std_identical_values(self):
        """Test std with all identical values."""
        detector = SpikeDropDetector([5, 5, 5, 5, 5])
        assert detector.std == 0.0


class TestDetectByThreshold:
    """Tests for threshold-based detection."""

    def test_detect_spikes_above_threshold(self):
        """Test detecting values above spike threshold."""
        data = [1, 2, 100, 3, 4]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_threshold(50, detection_type=DetectionType.SPIKE)
        assert len(results) == 1
        assert results[0].index == 2
        assert results[0].value == 100
        assert results[0].detection_type == DetectionType.SPIKE

    def test_detect_drops_below_threshold(self):
        """Test detecting values below drop threshold."""
        data = [50, 45, -100, 48, 52]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_threshold(100, drop_threshold=-50, detection_type=DetectionType.DROP)
        assert len(results) == 1
        assert results[0].index == 2
        assert results[0].value == -100
        assert results[0].detection_type == DetectionType.DROP

    def test_detect_both_spikes_and_drops(self):
        """Test detecting both spikes and drops."""
        data = [0, 100, 0, -100, 0]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_threshold(50, drop_threshold=-50, detection_type=DetectionType.BOTH)
        assert len(results) == 2
        types = [r.detection_type for r in results]
        assert DetectionType.SPIKE in types
        assert DetectionType.DROP in types

    def test_threshold_no_detections(self):
        """Test when no values exceed threshold."""
        data = [1, 2, 3, 4, 5]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_threshold(100)
        assert len(results) == 0

    def test_threshold_all_spikes(self):
        """Test when all values are spikes."""
        data = [100, 200, 300]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_threshold(50, detection_type=DetectionType.SPIKE)
        assert len(results) == 3

    def test_threshold_default_drop_threshold(self):
        """Test that drop threshold defaults to negative of spike threshold."""
        data = [50, -50, 0]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_threshold(40, detection_type=DetectionType.BOTH)
        assert len(results) == 2

    def test_threshold_magnitude_calculation(self):
        """Test that magnitude is calculated correctly."""
        data = [0, 75]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_threshold(50, detection_type=DetectionType.SPIKE)
        assert results[0].magnitude == 25  # 75 - 50

    def test_threshold_exact_value(self):
        """Test value exactly at threshold."""
        data = [0, 50, 0]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_threshold(50, detection_type=DetectionType.SPIKE)
        assert len(results) == 1  # Exactly at threshold counts as spike


class TestDetectByZscore:
    """Tests for z-score based detection."""

    def test_zscore_detects_outliers(self):
        """Test z-score detection of outliers."""
        data = [10, 10, 10, 10, 100, 10, 10, 10]  # Clear outlier
        detector = SpikeDropDetector(data)
        results = detector.detect_by_zscore(z_threshold=2.0, detection_type=DetectionType.SPIKE)
        assert len(results) >= 1
        assert any(r.index == 4 for r in results)

    def test_zscore_negative_threshold_raises(self):
        """Test that negative z_threshold raises ValueError."""
        detector = SpikeDropDetector([1, 2, 3])
        with pytest.raises(ValueError):
            detector.detect_by_zscore(z_threshold=-1.0)

    def test_zscore_no_variation_returns_empty(self):
        """Test that constant data returns no detections."""
        data = [5, 5, 5, 5, 5]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_zscore(z_threshold=2.0)
        assert len(results) == 0

    def test_zscore_detects_drops(self):
        """Test z-score detection of drops."""
        data = [50, 50, 50, 50, -100, 50, 50]  # Clear drop
        detector = SpikeDropDetector(data)
        results = detector.detect_by_zscore(z_threshold=2.0, detection_type=DetectionType.DROP)
        assert len(results) >= 1
        assert any(r.index == 4 for r in results)

    def test_zscore_both_directions(self):
        """Test z-score detection in both directions."""
        data = [0, 0, 100, 0, 0, -100, 0, 0]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_zscore(z_threshold=1.5, detection_type=DetectionType.BOTH)
        types = [r.detection_type for r in results]
        assert DetectionType.SPIKE in types
        assert DetectionType.DROP in types

    def test_zscore_threshold_zero(self):
        """Test z-score with threshold of 0."""
        data = [1, 2, 3]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_zscore(z_threshold=0.0, detection_type=DetectionType.BOTH)
        # All non-mean values should be detected
        assert len(results) >= 2

    def test_zscore_magnitude_is_zscore(self):
        """Test that magnitude equals absolute z-score."""
        data = [0, 0, 0, 30, 0, 0, 0]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_zscore(z_threshold=0.5, detection_type=DetectionType.SPIKE)
        for r in results:
            # Magnitude should be positive z-score
            assert r.magnitude > 0


class TestDetectByPercentageChange:
    """Tests for percentage change based detection."""

    def test_percentage_spike_detection(self):
        """Test percentage change spike detection."""
        data = [100, 200]  # 100% increase
        detector = SpikeDropDetector(data)
        results = detector.detect_by_percentage_change(50, detection_type=DetectionType.SPIKE)
        assert len(results) == 1
        assert results[0].index == 1

    def test_percentage_drop_detection(self):
        """Test percentage change drop detection."""
        data = [100, 25]  # 75% decrease
        detector = SpikeDropDetector(data)
        results = detector.detect_by_percentage_change(50, detection_type=DetectionType.DROP)
        assert len(results) == 1
        assert results[0].index == 1

    def test_percentage_negative_threshold_raises(self):
        """Test that negative threshold raises ValueError."""
        detector = SpikeDropDetector([1, 2, 3])
        with pytest.raises(ValueError):
            detector.detect_by_percentage_change(-10)

    def test_percentage_zero_previous_value_spike(self):
        """Test handling of zero previous value with increase."""
        data = [0, 100]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_percentage_change(50, detection_type=DetectionType.SPIKE)
        assert len(results) == 1  # Infinite change should be detected

    def test_percentage_zero_previous_value_drop(self):
        """Test handling of zero previous value with decrease."""
        data = [0, -100]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_percentage_change(50, detection_type=DetectionType.DROP)
        assert len(results) == 1

    def test_percentage_zero_to_zero(self):
        """Test zero to zero transition."""
        data = [0, 0, 100]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_percentage_change(50, detection_type=DetectionType.BOTH)
        # Should detect spike from 0 to 100 but not 0 to 0
        spike_indices = [r.index for r in results if r.detection_type == DetectionType.SPIKE]
        assert 2 in spike_indices

    def test_percentage_single_element(self):
        """Test with single element data."""
        data = [100]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_percentage_change(50)
        assert len(results) == 0

    def test_percentage_multiple_spikes(self):
        """Test detecting multiple spikes."""
        data = [10, 100, 20, 200, 30]  # Two large increases
        detector = SpikeDropDetector(data)
        results = detector.detect_by_percentage_change(100, detection_type=DetectionType.SPIKE)
        assert len(results) >= 2

    def test_percentage_negative_values(self):
        """Test with negative values."""
        data = [-100, -200]  # 100% decrease in absolute terms, but negative
        detector = SpikeDropDetector(data)
        results = detector.detect_by_percentage_change(50, detection_type=DetectionType.DROP)
        # -100 to -200 is a 100% drop
        assert len(results) == 1

    def test_percentage_magnitude_is_percentage(self):
        """Test that magnitude is the percentage change."""
        data = [100, 200]  # 100% increase
        detector = SpikeDropDetector(data)
        results = detector.detect_by_percentage_change(50, detection_type=DetectionType.SPIKE)
        assert results[0].magnitude == 100.0


class TestDetectByMovingAverage:
    """Tests for moving average based detection."""

    def test_moving_average_spike_detection(self):
        """Test moving average spike detection."""
        data = [10, 10, 10, 100, 10, 10]  # Spike at index 3
        detector = SpikeDropDetector(data)
        results = detector.detect_by_moving_average(
            window_size=3,
            deviation_threshold=2.0,
            detection_type=DetectionType.SPIKE
        )
        assert any(r.index == 3 for r in results)

    def test_moving_average_drop_detection(self):
        """Test moving average drop detection."""
        data = [100, 100, 100, 10, 100, 100]  # Drop at index 3
        detector = SpikeDropDetector(data)
        results = detector.detect_by_moving_average(
            window_size=3,
            deviation_threshold=2.0,
            detection_type=DetectionType.DROP
        )
        assert any(r.index == 3 for r in results)

    def test_moving_average_window_size_1(self):
        """Test with window size of 1."""
        data = [10, 100, 10]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_moving_average(
            window_size=1,
            deviation_threshold=2.0,
            detection_type=DetectionType.SPIKE
        )
        # With window size 1, comparing to single previous value
        assert len(results) >= 0  # Should not raise

    def test_moving_average_window_too_small_raises(self):
        """Test that window_size < 1 raises ValueError."""
        detector = SpikeDropDetector([1, 2, 3])
        with pytest.raises(ValueError):
            detector.detect_by_moving_average(window_size=0)

    def test_moving_average_window_too_large_raises(self):
        """Test that window_size > data length raises ValueError."""
        detector = SpikeDropDetector([1, 2, 3])
        with pytest.raises(ValueError):
            detector.detect_by_moving_average(window_size=10)

    def test_moving_average_window_equals_length(self):
        """Test with window size equal to data length."""
        data = [1, 2, 3]
        detector = SpikeDropDetector(data)
        # Should not raise, but won't detect anything in-window
        results = detector.detect_by_moving_average(window_size=3)
        assert isinstance(results, list)

    def test_moving_average_constant_window(self):
        """Test with constant window values followed by spike."""
        data = [5, 5, 5, 5, 100]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_moving_average(
            window_size=4,
            deviation_threshold=1.0,
            detection_type=DetectionType.SPIKE
        )
        assert len(results) == 1
        assert results[0].index == 4

    def test_moving_average_both_types(self):
        """Test detecting both spikes and drops."""
        data = [50, 50, 50, 150, 50, 50, 50, -50]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_moving_average(
            window_size=3,
            deviation_threshold=1.5,
            detection_type=DetectionType.BOTH
        )
        types = [r.detection_type for r in results]
        assert DetectionType.SPIKE in types or DetectionType.DROP in types


class TestConvenienceFunctions:
    """Tests for convenience functions."""

    def test_detect_spikes_zscore_method(self):
        """Test detect_spikes with zscore method."""
        data = [10, 10, 10, 100, 10, 10]
        indices = detect_spikes(data, method="zscore", threshold=1.5)
        assert 3 in indices

    def test_detect_spikes_threshold_method(self):
        """Test detect_spikes with threshold method."""
        data = [10, 20, 100, 30]
        indices = detect_spikes(data, method="threshold", threshold=50)
        assert 2 in indices

    def test_detect_spikes_percentage_method(self):
        """Test detect_spikes with percentage method."""
        data = [10, 100]
        indices = detect_spikes(data, method="percentage", threshold=100)
        assert 1 in indices

    def test_detect_spikes_moving_average_method(self):
        """Test detect_spikes with moving_average method."""
        data = [10, 10, 10, 100, 10]
        indices = detect_spikes(data, method="moving_average", threshold=2.0, window_size=3)
        assert 3 in indices

    def test_detect_spikes_unknown_method_raises(self):
        """Test that unknown method raises ValueError."""
        with pytest.raises(ValueError):
            detect_spikes([1, 2, 3], method="unknown")

    def test_detect_drops_zscore_method(self):
        """Test detect_drops with zscore method."""
        data = [100, 100, 100, 10, 100, 100]
        indices = detect_drops(data, method="zscore", threshold=1.5)
        assert 3 in indices

    def test_detect_drops_threshold_method(self):
        """Test detect_drops with threshold method."""
        data = [50, 40, -100, 30]
        indices = detect_drops(data, method="threshold", threshold=50)
        assert 2 in indices

    def test_detect_drops_percentage_method(self):
        """Test detect_drops with percentage method."""
        data = [100, 10]
        indices = detect_drops(data, method="percentage", threshold=50)
        assert 1 in indices

    def test_detect_drops_moving_average_method(self):
        """Test detect_drops with moving_average method."""
        data = [100, 100, 100, 10, 100]
        indices = detect_drops(data, method="moving_average", threshold=2.0, window_size=3)
        assert 3 in indices

    def test_detect_drops_unknown_method_raises(self):
        """Test that unknown method raises ValueError."""
        with pytest.raises(ValueError):
            detect_drops([1, 2, 3], method="unknown")

    def test_detect_anomalies(self):
        """Test detect_anomalies function."""
        data = [50, 50, 200, 50, 50, -100, 50]
        spikes, drops = detect_anomalies(data, method="threshold", threshold=100)
        assert 2 in spikes  # 200 is a spike
        assert 5 in drops   # -100 is a drop

    def test_detect_anomalies_returns_tuple(self):
        """Test that detect_anomalies returns a tuple."""
        result = detect_anomalies([1, 2, 3], method="zscore", threshold=2.0)
        assert isinstance(result, tuple)
        assert len(result) == 2


class TestEdgeCases:
    """Edge case tests."""

    def test_all_same_values(self):
        """Test with all identical values."""
        data = [42, 42, 42, 42, 42]
        detector = SpikeDropDetector(data)

        # Z-score should return empty (no variation)
        results = detector.detect_by_zscore(2.0)
        assert len(results) == 0

    def test_two_elements(self):
        """Test with minimum viable data (2 elements)."""
        data = [1, 100]
        detector = SpikeDropDetector(data)

        results = detector.detect_by_percentage_change(50, detection_type=DetectionType.SPIKE)
        assert len(results) == 1

    def test_very_small_values(self):
        """Test with very small float values."""
        data = [0.001, 0.001, 0.1, 0.001]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_zscore(1.5, detection_type=DetectionType.SPIKE)
        assert any(r.index == 2 for r in results)

    def test_very_large_values(self):
        """Test with very large values."""
        data = [1e10, 1e10, 1e15, 1e10]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_zscore(1.5, detection_type=DetectionType.SPIKE)
        assert any(r.index == 2 for r in results)

    def test_mixed_positive_negative(self):
        """Test with mixed positive and negative values."""
        data = [-50, 50, -100, 100, -50, 50]
        detector = SpikeDropDetector(data)
        # Use lower threshold to catch the extreme values (-100 and 100)
        results = detector.detect_by_zscore(1.0, detection_type=DetectionType.BOTH)
        # Should detect the extreme values
        indices = [r.index for r in results]
        assert 2 in indices or 3 in indices

    def test_alternating_pattern(self):
        """Test with alternating high/low pattern."""
        data = [0, 100, 0, 100, 0, 100, 0]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_percentage_change(50, detection_type=DetectionType.BOTH)
        # All transitions should be detected
        assert len(results) >= 4


class TestRealWorldScenarios:
    """Tests simulating real-world data patterns."""

    def test_stock_price_spike(self):
        """Test detecting sudden price increase."""
        # Simulated stock prices
        prices = [100, 101, 99, 100, 102, 150, 148, 152]
        detector = SpikeDropDetector(prices)
        results = detector.detect_by_percentage_change(30, detection_type=DetectionType.SPIKE)
        assert any(r.index == 5 for r in results)  # Jump to 150

    def test_network_traffic_anomaly(self):
        """Test detecting network traffic spike."""
        # Simulated network packets per second
        traffic = [1000, 1100, 950, 1050, 1000, 10000, 1000, 1100]
        detector = SpikeDropDetector(traffic)
        # The 10000 value is a clear outlier, use appropriate threshold
        results = detector.detect_by_zscore(2.0, detection_type=DetectionType.SPIKE)
        assert any(r.index == 5 for r in results)  # 10000 is anomalous

    def test_sensor_dropout(self):
        """Test detecting sensor reading dropout."""
        # Simulated temperature readings
        temps = [72, 73, 71, 72, 0, 72, 73]  # Sensor dropout at index 4
        detector = SpikeDropDetector(temps)
        results = detector.detect_by_zscore(2.0, detection_type=DetectionType.DROP)
        assert any(r.index == 4 for r in results)

    def test_gradual_increase_then_spike(self):
        """Test spike detection after gradual increase."""
        data = [10, 12, 14, 16, 18, 100, 20, 22]
        detector = SpikeDropDetector(data)
        results = detector.detect_by_moving_average(
            window_size=4,
            deviation_threshold=2.0,
            detection_type=DetectionType.SPIKE
        )
        assert any(r.index == 5 for r in results)

    def test_periodic_data_with_anomaly(self):
        """Test anomaly detection in periodic data."""
        # Simulated daily values with weekend pattern
        data = [100, 100, 50, 50, 100, 100, 50, 500, 100, 100]  # Spike at index 7
        detector = SpikeDropDetector(data)
        results = detector.detect_by_zscore(2.0, detection_type=DetectionType.SPIKE)
        assert any(r.index == 7 for r in results)


class TestPerformance:
    """Performance-related tests."""

    def test_large_dataset(self):
        """Test with large dataset."""
        import random
        random.seed(42)

        # Generate large dataset with known spikes
        data = [random.gauss(100, 10) for _ in range(10000)]
        data[5000] = 500  # Insert known spike
        data[7500] = -100  # Insert known drop

        detector = SpikeDropDetector(data)
        results = detector.detect_by_zscore(3.0, detection_type=DetectionType.BOTH)

        indices = [r.index for r in results]
        assert 5000 in indices
        assert 7500 in indices

    def test_repeated_detection_calls(self):
        """Test that repeated calls are efficient (cached properties)."""
        data = [1, 2, 3, 4, 5, 100, 6, 7, 8]
        detector = SpikeDropDetector(data)

        # Multiple calls should use cached mean/std
        results1 = detector.detect_by_zscore(2.0)
        results2 = detector.detect_by_zscore(1.5)
        results3 = detector.detect_by_zscore(2.5)

        # Mean and std should be cached after first calculation
        assert detector._mean is not None
        assert detector._std is not None
